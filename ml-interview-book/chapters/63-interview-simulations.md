# Interview simulations

The previous chapters build knowledge; this one rehearses using it under interview conditions. It describes what technical interviews for research, engineering, applied-science, quantitative, and systems roles tend to test, lays out mock loops that combine the book's material the way a day of interviews does, and gives four simulation sets of complete problems with model solutions: research reasoning, quantitative reasoning, product and analytical reasoning, and mixed problems. The original reference labelled these sets by company ("DeepMind-style", "G-Research-style", "Bending Spoons-style"). Those labels are dropped here. The problems were always synthetic, hiring processes change and differ between teams within one company, and the useful distinction is the role, not the logo. The laboratory checks every numerical answer, by simulation where the question concerns a procedure (peeking at an A/B test, selecting the best of many signals, betting a fixed fraction) and exactly where it concerns a number.

## What technical interviews test

**A common core.** Interviews for machine-learning research and engineering roles draw on six layers of skill, which reinforce each other. *Mathematical fluency*: manipulating vectors and matrices, deriving gradients, computing expectations, recognizing when conditioning or covariance changes an answer (Chapters 1 to 6). *Statistical judgment*: estimators, uncertainty, tests, experimental design, causal pitfalls, calibration, resampling, and selection bias; "the metric improved" is not a conclusion until uncertainty and protocol are understood (Chapters 4 and 11). *Machine-learning depth*: deriving losses and updates, comparing model classes, explaining inductive biases, and predicting failure modes (Parts II to VIII). *Implementation*: writing core algorithms from primitives and idiomatic framework code, with shapes and tests (Chapter 60). *Systems*: memory accounting, parallelism, accelerator performance, data pipelines, precision, checkpointing, and serving (Chapters 38 to 47). *Research reasoning*: turning a surprising observation into competing hypotheses and the smallest decisive experiment (Chapter 62). A distributed-training failure can be statistical, numerical, or a systems bug; an ablation can be invalidated by a software bug; a probability puzzle reveals whether conditioning, which later appears in Bayesian methods, is understood. The layers are not separate subjects.

**Role archetypes.** Roles weight the layers differently, and the boundaries blur.

*Research scientist.* The weight is on formulating hypotheses, deriving objectives, identifiability and uncertainty, knowledge of the literature, critique, and falsifiable experiments. A typical prompt: "A Transformer trained with longer context has lower training loss but worse long-context retrieval." A strong answer separates optimization, positional extrapolation, the data distribution, attention dilution, and evaluation artifacts, and proposes the same data with different positional treatment, synthetic retrieval at controlled distances, train-versus-test length sweeps, and ablations that separate context length from token budget.

*Research engineer.* The same reasoning plus implementation from primitives, framework fluency, profiling, distributed correctness, and performance modelling. Prompts move from a Transformer equation to GPU communication within one conversation: "Your 400B-parameter run is 35% communication-bound" asks which parallel dimension generates the traffic, how process groups map to the topology, whether communication overlaps compute, and whether local matrix multiplications became too small. "Use a faster interconnect" is not an answer.

*Frontier-model research.* Transformer internals, scaling, data and post-training objectives, distributed training, evaluation, reasoning systems, tool use, and alignment. "A reasoning model's pass@64 improves after RL, but pass@1 barely changes" asks whether correct trajectories were already in the support with diffuse probability, and calls for comparing base and post-RL trajectory distributions, majority@$`k`$, verifier reliability, and log-probabilities of successful traces. Safety-oriented roles add preference modelling, reward hacking, scalable oversight, adversarial evaluation, and the distinction between capability and objective specification (Chapters 32, 35, and 36).

*Applied scientist.* Classical machine learning (regression, trees and boosting, SVMs, clustering, PCA, metrics, imbalance, calibration) together with experimental and causal reasoning, connected to product or operational decisions. "A fraud classifier has 99.9% accuracy" should prompt the base rate and the cost matrix immediately, then precision from prevalence, sensitivity, and false-positive rate, thresholds, delayed labels, drift, and review capacity. Statistically significant and practically important are kept apart.

*Quantitative researcher.* Probability, statistics, estimation, numerical linear algebra, optimization, and careful, efficient code, with an emphasis on selection bias, non-stationarity, and effective sample size. "You have 200 noisy signals and choose the best ten by backtest Sharpe ratio" is about multiple testing, correlation among signals, walk-forward validation, and costs, not about finance.

*Analytical product engineer.* Probability, estimation, logic puzzles, experimental analysis, and product metrics alongside coding. "A paywall variant increases revenue per install in week one but reduces trial starts" asks for the target metric and horizon, randomization checks, cohort maturity, a decomposition into price and mix effects, and uncertainty. Logic questions are approached through invariants, state reduction, symmetry, and counterexamples, and probability questions through the information protocol (Chapter 61).

*ML systems engineer.* Given model dimensions and hardware, estimate parameter, optimizer, and activation memory, FLOPs, bandwidth, and communication, then choose data, tensor, pipeline, context, or expert parallelism from the bottleneck. Distinguish training from inference, where prefill is compute-bound and decode is bandwidth-bound and KV-cache memory scales with concurrent sequences, length, layers, KV heads, head dimension, and bytes per element (Chapter 44). Practice failure paths: a rank crashing before a collective, uneven batches, timeouts, out-of-memory recovery, checkpoint restart, and reading profiles.

A useful self-test for any of these roles is to take one research idea through the whole chain: derive it, implement a small version, design an experiment, scale it, profile it, quantify the uncertainty, and explain why the result supports or rejects the hypothesis.

## What is publicly reported about specific companies

Use the job description and the recruiter's guidance to decide which rounds to prepare for. The candidate reports below describe individual experiences, and teams hiring for the same title can emphasize different skills. These exercises are original practice problems.

**Google DeepMind.** Candidate reports and guides describe a recruiter screen followed by technical rounds that include an oral quiz on machine-learning fundamentals and a mathematics round covering statistics, linear algebra, calculus, and discrete mathematics, with topics reported to include Transformers, LLM training and fine-tuning, reinforcement learning, SVMs, and the InfoNCE loss; research-scientist loops add discussion of the candidate's publications and open-ended research problems ([Interview Query guide](https://www.interviewquery.com/guides/google-ai-research-scientist); [techinterview.org overview](https://www.techinterview.org/post/3233474918/deepmind-interview-process-2026/); [Glassdoor candidate report](https://www.glassdoor.com/Interview/Google-DeepMind-Interview-E1596815-RVW92994615.htm)). The closest material is the mathematics banks of Chapters 1 to 6, the ML banks of Chapters 7 to 30, Chapter 25 (InfoNCE), and Chapter 62.

**Amazon (applied scientist).** Guides describe a screen and a loop of four or five rounds covering coding, machine-learning breadth, machine-learning depth (usually the candidate's own project), science or ML system design, and the Leadership Principles, which are also probed inside technical rounds; candidates report that the breadth expectation is the hardest part ([igotanoffer guide](https://igotanoffer.com/en/advice/amazon-applied-scientist-interview); [Interview Kickstart guide](https://interviewkickstart.com/odio/amazon-applied-scientist-interview-guide)). Breadth questions reported include loss functions, optimizers, regularization, overfitting, feature selection, and Transformers, which the banks of Chapters 4, 5, 7 to 13, 16, and 33 to 36 cover; depth requires being able to defend every choice in one's own project with the kind of reasoning in Chapters 11 and 62. System design and coding are also practised in Chapters 34, 38–47, 54, 60, and 64; a role-specific design still needs its own operational constraints.

**G-Research (quantitative researcher).** Candidate reports on Glassdoor describe an online or on-site test followed by several one-to-one interviews, with probability, statistics, and brainteasers prominent, and rate the process as difficult ([Glassdoor reports](https://www.glassdoor.com/Interview/G-Research-Interview-E297747-RVW29758170.htm)). The closest material is Chapter 61 (139 problems, including the 56 trick questions of Problems 61.84–61.139, grouped by the trap they set) and the probability and statistics questions Q1–Q44 of this chapter, the banks of Chapters 3, 4, 31, and 53, and the statistics of selection and multiple testing in Chapters 4, 11, and 61.

**Bending Spoons.** Candidate reports describe timed online tests of logical and analytical reasoning, sometimes with statistics and computer-science questions, followed by behavioural, logical, and technical interviews; several reports for ML roles say the questions were mostly logic, statistics, and CS rather than machine learning ([Glassdoor report, Turin, 2025](https://www.glassdoor.co.uk/Interview/Bending-Spoons-Interview-E1164562-RVW98050672.htm)). The closest material is Chapter 61's sections on games, invariants, and information and its trick-question bank, and the banks of Chapters 3 and 4; speed matters, so practise under a time limit.

**Meta (research scientist).** Reports describe a phone screen followed by rounds of coding, ML system design, ML fundamentals or theory, and a behavioural interview, with research presentations for some teams and team-specific processes in others; some candidates report that coding dominated and ML content was limited ([igotanoffer guide](https://igotanoffer.com/en/advice/meta-research-scientist-interview); [Interview Query guide](https://www.interviewquery.com/guides/meta-ai-research-scientist)). The ML fundamentals are covered by Chapters 7 to 18 and 33 to 37, and coding by Chapters 60 and 64, and integrated practice by the additional drills below.

**Using the banks.** For each target, work through the relevant banks without reading the answers first: state the answer aloud, then compare with the worked answer, and run the chapter's checking code to see the numbers. Each answer names the usual wrong answer and the follow-up an interviewer is likely to ask; practise the follow-up as well. Questions marked *math* are whiteboard derivations, *depth* questions probe understanding beyond definitions, *breadth* questions are quick checks, *stats* questions are probability and statistics, and *debugging* questions describe a failure to diagnose.

## Official preparation sources and how to interpret the exercises

The company notes above summarize third-party reports, not a verified list of questions. Public first-party preparation material should take precedence when it differs. [Google DeepMind's careers guidance](https://deepmind.google/careers/) describes role-specific assessment rather than one universal research interview syllabus. [G-Research's preparation guide](https://www.gresearch.com/career-guides/quantitative-researcher-interview-questions/) distinguishes quantitative and ML assessment paths; its ML interviews also involve relevant mathematics, programming, and statistics. G-Research has also published [sample quantitative questions](https://www.gresearch.com/wp-content/uploads/2019/12/Sample-Quant-Exa.pdf), which are useful examples rather than a complete current question bank. [Bending Spoons' FAQ](https://jobs.bendingspoons.com/faq) describes a selection process that varies by job. [Amazon's applied-scientist guide](https://amazon.jobs/content/en/how-we-hire/applied-scientist-interview-prep) explicitly includes knowledge depth and breadth. These links were checked for this expansion; they do not establish that a synthetic problem was asked by any company.

For research-oriented preparation associated with Google DeepMind, combine Chapter 4's inference derivations, Chapter 25's finite-sample InfoNCE proof, and the statistical reasoning questions of this chapter (Q13–Q44) on sufficiency, stopping, conditional dependence, and uncertainty. For quantitative preparation associated with G-Research, emphasize estimators, support, exact distributions, covariance, sampling protocols, and the distinction between a valid expectation and a useful finite-sample estimate. For the analytical reasoning practice requested for Bending Spoons, emphasize experimental units, ratio metrics, selection, causal filtering, and making a justified decision with incomplete information. These are training emphases, not assertions about a standardized company loop.

## Routes for frontier labs, large technology companies, and quantitative firms

A company name is not a complete specification of an interview. Use the actual role, team, seniority, and recruiter preparation to choose a route. The following mapping is an editorial study plan, not a claim that the listed employers ask the exercises below. Accessible first-party guidance was rechecked on 3 November 2026; Appendix E distinguishes this date from the course-library acquisition date and identifies the inaccessible Meta endpoint.

**OpenAI.** Its [official interview guide](https://openai.com/interview-guide/) describes assessments that vary by team, including pair coding, projects, and technical tests. It emphasizes how candidates reason, communicate, implement, optimize, and test; it also says tool permissions vary by assessment. Prepare a runnable implementation and a research discussion, and follow the specific interview instructions. For frontier-model roles, study Chapters 16–18, 24–26, 29–30, 33–47, 57, and 59–64. This chapter's integrated drills E1–E6 connect their objectives, code, evaluation, and system behaviour.

**Anthropic.** Its [official careers material](https://www.anthropic.com/careers) emphasizes empirical problem solving, reliable and understandable AI, and research and engineering contributions. The preparation route here therefore combines Chapters 35–37 (post-training and evaluation), 57 and 59 (robustness and interpretation), 60 (implementation), and 62 (decisive experiments), alongside the model and systems core. That mapping is our inference from the stated work and values, not a published fixed interview syllabus. Use the role's current recruiter instructions for format and tool permissions.

The current careers page names Colab and CodeSignal as examples of live coding tools. Its separate [candidate AI guidance](https://www.anthropic.com/candidate-ai-guidance) says take-home and live-interview AI use requires explicit permission. These first-party statements do not establish that every team has the same assessment. A manager's account or a candidate report should not be generalized into a company-wide claim that coding interviews have disappeared. Prepare both independent and explicitly permitted assisted work.

**Google DeepMind and Google.** [DeepMind's careers guidance](https://deepmind.google/careers/) says assessment steps and competencies vary by role. For a research position, reconstruct the mathematics in Chapters 1–6, derive the relevant model objectives, and defend a project and a paper using Chapter 62. For engineering, add implementation and algorithms in Chapters 60 and 64, then the parallelism and serving chapters. The [Google technical virtual-interview guide](https://services.google.com/fh/files/misc/technical_virtual_interviews_candidate_resource.pdf) is useful for interview logistics; it is not a universal ML research question list.

**Meta and Amazon.** Meta research, recommendation, vision, and infrastructure roles need different specialisms. Use Chapters 14, 25–26, 49–51, and 59 for vision/representation research; Chapters 11, 34, and 54 for retrieval and ranking; and Chapters 38–47 for infrastructure. Coding and research/project discussion remain separate practice tasks. Candidate reports in the preceding section provide context, not an official loop. [Amazon's applied-scientist preparation](https://amazon.jobs/content/en/how-we-hire/applied-scientist-interview-prep) explicitly covers coding, knowledge depth and breadth, a technical talk, and behavioural evidence. Practise the full common core and explain a real project's assumptions, experiments, implementation, and impact. Use Chapters 60 and 64 for coding and this chapter's E7, E9, and E10 for project defence. Chapter 165 treats the Amazon applied-scientist loop in full (Leadership Principles, the bar raiser and worked science-application problems) and Chapter 166 the technical talk; Chapters 161–164 cover the assessment formats reported at Anthropic, OpenAI, Meta, Google DeepMind, G-Research, quantitative firms and Bending Spoons.

**G-Research and Bending Spoons.** [G-Research's first-party guide](https://www.gresearch.com/career-guides/quantitative-researcher-interview-questions/) distinguishes quantitative and ML paths and combines mathematics with relevant statistics and programming. Start with Chapters 1, 3–5, 31, 53, and 61, then the ML route relevant to the role. [Bending Spoons' FAQ](https://jobs.bendingspoons.com/faq) describes tasks followed by interviews, with variation by job. Use timed logic, probability, analytical product, and implementation practice: Chapters 4, 11, 60–61, 63–64. Do not replace numerical accuracy with speed; first state the observation protocol and unit of analysis.

**Other FAANG and senior roles.** Apple, Netflix, and other large companies do not share one ML hiring syllabus. Choose the specialization from the actual job: recommendation, vision/audio, privacy and on-device efficiency, generative modelling, or infrastructure. The relevant routes are Chapters 50–54, 26, 45–46 and 57, 22–26 and 33–37, or 38–47 respectively. This is a curriculum mapping, not a verified statement about their interview loops. Senior candidates must also explain design trade-offs, operational ownership, collaboration, and decisions under uncertainty; another hundred probability puzzles cannot substitute for those skills.

### A preparation matrix with observable outputs

| Competency | Read and derive | Produce without the solution | Extension that tests depth |
|---|---|---|---|
| Mathematics and statistics | 1–6, 11, 61 | A proof, an estimate, and a counterexample | Change the sampling or stopping protocol |
| ML breadth and depth | 7–37, selected domain chapters | Compare two models with objective and failure assumptions | Identify data, capacity, and compute confounders |
| Coding and debugging | 18, 47, 60, 64 | Runnable code, shapes, edge cases, and complexity | Fix a deliberately broken mask or gradient |
| Research judgement | 12, 25, 36, 59, 62, 67 | A one-page falsifiable proposal and paper critique | Choose the next experiment under a smaller budget |
| Training and serving | 38–47, 66 | A memory/communication budget and failure diagnosis | Change context, network, topology, or precision |
| Domain and product judgement | 4, 11, 34, 50–58 | A dataset/split plan, operational metric, and monitoring plan | Introduce delayed labels, shift, or a subgroup failure |
| Data engineering | 4, 54, 57, 65 | Executable SQL and a point-in-time training table | Add duplicates, delayed events and corrected history |
| Service engineering | 44, 65–66 | A bounded asynchronous pipeline and effect contract | Inject a worker error, cancellation and an uncertain commit |
| Collaboration and project defence | 62–63 | A truthful account of a decision, its evidence, and its outcome | Explain disagreement, failure, or an unresolved limitation |

The outputs matter more than finishing a reading checklist. A useful practice cycle is a derivation, an implementation, an experiment, and an explanation to another person, followed by an unseen variant. The ten drills below can be used in that cycle. All are original exercises with worked solutions; their proposed time limits are training choices, not employer assessment rules.

### A short research interview from start to finish

You changed how a retrieval model selects training negatives. On 200 development queries the new model returned a relevant item in the first five results for 132 queries, up from 120 with the baseline. Explain what you would need to know before deciding that the training change helped. Start by stating the metric. Each query contributes one if any of its top five results is relevant and zero otherwise. The improvement on these queries is $(132-120)/200=0.06$, or six percentage points.

Both models answered the same queries. Suppose 18 queries improved and 6 worsened. The other 176 had the same binary result with both models. It is the 18 versus 6 comparison that determines how many outcomes changed in each direction. Ask whether several queries come from the same user or share a template. If so, plan uncertainty estimates at the corresponding group level. Then ask how often the team looked at these scores while tuning, since the development estimate can benefit from selection. Use a held-out query set for confirmation. To identify the mechanism, hold the training examples and compute budget fixed and look for the predicted changes in retrieval errors, such as a reduction in confusions between items with similar names. Overall hit rate alone cannot distinguish that explanation from a broad gain across all queries.

## Timed statistical interviews with worked follow-ups

Set aside about 25 minutes for each mock. Spend five minutes giving your initial answer, ten working through the follow-ups and ten explaining how you would check the result. Afterward, review whether you defined the quantity you wanted, stated how the data were produced, showed the calculation, handled the changed assumptions and proposed a check that could catch an error.

### Session 1: an estimator that changes under stopping

**Prompt.** A researcher observes independent Bernoulli trials with unknown probability $p$. In the first protocol, the sample size is fixed at $n$; in the second, sampling stops at the first success. Compare the observed success fractions. Then estimate $p^2$ without bias in the fixed-size protocol. Explain which of your conclusions still hold if the coin probability changes between trials.

*Worked answer.* Write $X_i=1$ for a success on trial $i$, and $X_i=0$ otherwise. On a fixed run of $n$ trials the number of successes is $S=X_1+\cdots+X_n$. Each trial has expectation $p$, so $\mathbb E[S/n]=np/n=p$. Each trial contributes variance $p(1-p)$, and independence lets us add the variances. Dividing $S$ by $n$ divides its variance by $n^2$, which gives $\mathop{\mathrm{Var}}\nolimits (S/n)=p(1-p)/n$.

When we stop at the first success, let $T$ be its trial number. The observed fraction is $1/T$. For $T=k$, the first $k-1$ trials must fail and the $k$-th must succeed. With $q=1-p$ and $0< p<1$,

```math
\mathbb E[1/T] = p\sum_{k=1}^\infty \frac{q^{k-1}}{k}
               = -\frac{p\log(1-q)}{q}
               = -\frac{p\log p}{1-p}.
```

For the middle step, integrate the geometric series $1/(1-x)=1+x+x^2+\cdots$ from $0$ to $q$ and divide by $q$. The first term of the original sum for the expectation is $p$, from the times when the first trial succeeds. Every later success adds a positive contribution, so $\mathbb E[1/T]>p$.

To estimate $p^2$ in the fixed run, take two distinct trial positions in order. Both are successes with probability $p^2$ by independence. For a realized sample with $S$ successes there are $S(S-1)$ ordered pairs of success positions, out of $n(n-1)$ ordered pairs of positions altogether. The fraction $S(S-1)/(n(n-1))$ is an unbiased estimator of $p^2$ for $n\ge2$ because it averages the indicator that both positions succeeded over all distinct pairs.

*Follow-up. Trial $`i`$ has success probability* $`p_i`$. The expected success fraction on a fixed run becomes $(p_1+\cdots+p_n)/n$. A pair of distinct positions now has success probability $p_i p_j$ under independence. With two trials, the expected pair estimator is $p_1p_2$, while the square of the mean probability is $(p_1+p_2)^2/4$. The latter exceeds the former by $(p_1-p_2)^2/4$. For stopping, replace $pq^{k-1}$ by $p_k\prod_{i=1}^{k-1}(1-p_i)$, which multiplies the probabilities of the required failures and success. Also check that a success eventually occurs with probability one before treating $T$ as always finite.

*Follow-up: how would you check the derivation?* Enumerate all binary sequences for a small fixed $n$, weighting each by its model probability; separately sum geometric probabilities to a controlled tail tolerance. Check both boundary behavior as $p$ approaches zero or one and the fair-coin value $\log2$. A simulation is useful for detecting mistakes but does not prove unbiasedness for every $p$. The strongest response shows where fixed sample size and a common probability entered each calculation.

### Session 2: a model comparison with missing joint information

**Prompt.** Model A has 850 correct predictions and B has 865 on the same 1,000 examples. A manager asks whether the improvement is significant. The examples include repeated observations of users. What can you conclude from the totals, and what additional information would you request?

*Worked answer.* The observed accuracy difference is 0.015 on this dataset. The margins do not identify its uncertainty. Request paired correctness outcomes and user identifiers. If B gains on 15 examples and loses on none, the exact discordant-pair test is very different from a case with 150 gains and 135 losses, despite identical aggregate accuracies. With repeated users, even a paired per-row test can overstate precision: use the independent user unit or a justified cluster-aware model. Distinguish inference about these two fixed trained models from inference about training algorithms over new seeds.

*Follow-up: the manager tried 50 models before selecting B.* The selected difference is optimistic if this test set helped choose the winner. A pairwise p-value that ignores the search does not describe the selection procedure. Request the tuning history and an untouched confirmation set. If one selected candidate is locked before a genuinely independent confirmation experiment, that one confirmatory test can be calibrated without mechanically applying the old search count again; repeated finalist testing or confirmation peeking changes the procedure. The original discovery score should still not be presented as unbiased evidence.

*Follow-up: B's errors are concentrated on a small language group.* Report the effect by pre-specified relevant groups, with group uncertainty and multiplicity handled according to the decision. Aggregate improvement does not justify accepting arbitrary worst-group harm. Choosing a newly discovered harmed group for follow-up is legitimate exploration; use confirmation or simultaneous inference before making a strong significance claim about that selected group. A high-quality answer separates effect size, uncertainty, selection, and deployment utility rather than reducing the whole decision to one p-value.

### Session 3: a product metric whose denominator moves

**Prompt.** A paywall increases revenue per purchaser, lowers the fraction of users purchasing, and raises the mean user click-through rate while lowering the pooled click-through rate. The experiment was randomized by user, checked every hour, and stopped at its first significant revenue result. Decide what evidence is usable and specify the next experiment.

*Worked answer.* First define the launch objective and horizon, such as revenue per assigned user over a mature observation window. Revenue per purchaser is conditioned on a post-treatment event and can improve solely because low-spending purchasers leave. User-mean and pooled CTR weight users differently; both movements can be correct. Report their numerators, denominators, and distribution across users. Use user-aware uncertainty, not independent page-view standard errors. The fixed-horizon p-value at data-dependent stopping does not keep its original nominal calibration, and selecting favorable metrics adds another selection step.

*Follow-up: adjust for number of views to reduce variance.* If treatment changes views, that is a post-treatment covariate, and adjustment can change the estimand or introduce bias. Use a justified pre-experiment covariate and an explicitly defined adjustment, not a variable chosen only for high outcome correlation. Q30 below gives a case where such adjustment removes the entire effect. Check sample-ratio mismatch and differential outcome logging before interpreting the measured change.

*Next experiment.* Lock the variant, primary intention-to-treat metric, guardrails, user eligibility, randomization unit, minimum useful effect, and observation horizon. Choose either a fixed horizon or a valid sequential procedure in advance. Account for weekly cycles and cohort maturity, and examine missingness and conversion separately. Use pilot variance at the user unit for power, reserving an independent confirmation population where carryover matters. There is no need to invent a numerical sample size when the variance and minimum effect have not been supplied. A strong answer states that missing information and derives the formula it would use, rather than manufacturing precision.

### Session 4. A dashboard drops users with unknown outcomes

**Prompt.** A new checkout page is tested with a planned 60:40 split. The assignment log has 600 users on the new page and 400 on the old page. At the end of the purchase window, the analysis table has outcomes for 540 new-page users and 390 old-page users. Of those, 54 and 39 purchased, respectively. The dashboard reports 10% conversion in both arms. What do you tell the launch team?

*Start with the two sets of counts.* The assignment log has exactly the intended split. The outcome table has lost 60 of 600 users on the new page and 10 of 400 on the old page. Those are missing rates of 10% and 2.5%. The dashboard used $`54/540=39/390=10\%`$, which measures conversion among users with an observed outcome. The launch question concerns purchase rates among all assigned users over the same window. We need to find out what happened to the users who disappeared from the outcome table.

*How much could the missing users change the result?* Give each arm a lower and upper conversion rate. For the lower rate, assume none of its missing users purchased. For the upper rate, assume every missing user purchased. Assume the recorded outcomes are correct and each assigned user can contribute at most one conversion.

| Arm | Observed purchases | Unknown outcomes | Lowest possible rate | Highest possible rate |
| --- | ---: | ---: | ---: | ---: |
| New | 54 | 60 | $`54/600=9\%`$ | $`114/600=19\%`$ |
| Old | 39 | 10 | $`39/400=9.75\%`$ | $`49/400=12.25\%`$ |

Take new minus old. The smallest possible difference uses the lowest new rate and the highest old rate, so $9-12.25=-3.25$ percentage points. The largest uses the highest new rate and the lowest old rate, so $19-9.75=9.25$ points. This range describes what unknown outcomes could do to the observed cohort difference. A confidence interval would also need to account for the randomness of the experiment.

*Follow-up. What result would you take to the launch meeting?* Rebuild the table from the assignment log, keeping every randomized user. Join to confirmed orders with a window that starts at assignment and matures for the same length of time in both arms. Inspect missing outcomes by assignment, client version and assignment date. If the order ledger is complete for the experiment and users can be linked reliably, a user with no order after the window closes can be counted as a nonbuyer. At that point we can estimate the difference for all assigned users and quantify its uncertainty. Until the join and the order coverage are verified, report the observed counts and the range they permit.

```python
from fractions import Fraction

def possible_conversion_rates(assigned, observed, purchases):
    missing = assigned - observed
    return Fraction(purchases, assigned), Fraction(purchases + missing, assigned)

new_low, new_high = possible_conversion_rates(600, 540, 54)
old_low, old_high = possible_conversion_rates(400, 390, 39)
assert Fraction(54, 540) == Fraction(39, 390)
assert new_low - old_high == Fraction(-13, 400)
assert new_high - old_low == Fraction(37, 400)
```

This is an original mock in the style of experimentation interviews where candidates have to defend a metric and explain an ambiguous result. [Candidate account of a data science interview](https://www.glassdoor.com/Interview/A-fair-bit-of-statistics-in-the-context-of-A-B-testing-variance-bootstrap-adjusting-for-covariates-heterogeneous-trea-QTN_4327337.htm)

## Probability and statistics questions with worked answers

The questions in this section extend the problems of Chapter 61 into the format of a timed interview, in which the reasoning has to be spoken aloud and defended under follow-up questions. Chapter 61 supplies the methods (protocols, size bias, martingales, stopping) and a bank of trick questions; the questions here add estimators, experiments and quantitative-finance arithmetic.

**Matching practice to the interview.** The trick-question groups of Chapter 61 map onto interview styles. Quantitative-research and trading screens lean on protocol traps (Problems 61.84–61.96), sequences and martingales (61.112–61.121) and quick estimates and fair prices (61.133–61.139), usually under time pressure and with follow-ups that change one assumption. Puzzle-heavy screens of technology companies lean on symmetry and linearity (61.103–61.111), geometric probability (61.122–61.127) and the games of Chapter 61's section on games and invariants. Research-scientist interviews use the size-bias and paradox groups (61.97–61.102, 61.128–61.132) as openings to questions about sampling and evaluation, which continue in Q13–Q44 below and in Chapter 62's statistics of evaluation scores. In every style, the habit that is graded is the same: state the observation protocol and the equally likely atoms before computing.

### Quantitative questions

These twelve questions follow the conventions of Chapter 1's question section and extend the problems of Chapter 61 with short quantitative questions in the style of quantitative-research and trading interviews and of the timed reasoning tests used in some technology companies' screening; they are not attributed to particular employers. Each is answered with the reasoning expected aloud, and the code at the end checks every number.

**Q1. "Break a stick at two uniformly random points. What is the probability that the three pieces form a triangle?"** Three lengths form a triangle exactly when each is less than half the total, since the triangle inequality $a< b+c$ with $a+b+c=1$ means $a<1/2$. With break points $U,V$ uniform on $[0,1]$, the pair lies in the unit square, and the region where no piece reaches $1/2$ consists of two triangles, each of area $1/8$ (for $U< V$: $U<1/2$, $V>1/2$, $V-U<1/2$). The probability is $1/4$. A common variant breaks the stick once, then breaks the longer piece at a uniform point; the answer changes to $2\ln2-1\approx0.386$, which shows that "random" must be specified.

**Q2. "If $\mathrm{corr}(X,Y)=0.9$ and $\mathrm{corr}(Y,Z)=0.9$, how small can $\mathrm{corr}(X,Z)$ be?"** The correlation matrix of $(X,Y,Z)$ must be positive semidefinite. With $\mathrm{corr}(X,Y)=\cos\alpha$ and $\mathrm{corr}(Y,Z)=\cos\beta$, standardized variables are unit vectors at angles $\alpha$ and $\beta$ from $Y$, so the angle between $X$ and $Z$ is at most $\alpha+\beta$, and $\mathrm{corr}(X,Z)\ge\cos(\alpha+\beta)=\cos\alpha\cos\beta-\sin\alpha\sin\beta=0.81-0.19=0.62$. Correlation is not transitive in general (with $0.5$ and $0.5$, the bound is $-0.5$), but strong correlations constrain each other. The same calculation, via the determinant of the matrix, is used to check whether a hand-specified correlation matrix for a simulation is valid.

**Q3. "What is the expected value of the $k$-th smallest of $n$ independent uniforms? And the expected distance between two uniform points on $[0,1]$?"** The $n$ points divide $[0,1]$ into $n+1$ spacings, which are exchangeable, so each has expected length $1/(n+1)$, and the $k$-th order statistic, the sum of the first $k$ spacings, has expectation $k/(n+1)$; in particular the maximum of $n$ uniforms has mean $n/(n+1)$. For two points, $\vert U-V\vert$ is the gap between the minimum and maximum of two uniforms, the middle spacing, with mean $1/3$. Order-statistic arguments like this answer many questions about auctions (the expected second-highest bid of $n$ uniform bidders is $`(n-1)/(n+1)`$) and about the uniform estimator of Chapter 4, Q11.

**Q4. "A standard Brownian motion runs for one unit of time. What is the probability that it exceeds level $a>0$ at some point?"** By the reflection principle, for each path that reaches $a$ and ends below $a$, reflecting the path after its first hitting time gives a path that ends above $a$, with equal probability. So $P(\max_{t\le1}W_t\ge a)=2P(W_1\ge a)=2(1-\Phi(a))$. For $a=1$ this is $2\times0.1587\approx0.317$. Two remarks are often asked as follow-ups: a discretely monitored random walk crosses less often than the continuous process, so simulations with coarse time steps underestimate the probability; and the same principle prices barrier options and gives the distribution of the maximum drawdown time for driftless processes.

**Q5. "You regress $y$ on $x$ and then $x$ on $y$. What is the product of the two slopes?"** The slope of $y$ on $x$ is $\mathrm{Cov}(x,y)/\mathrm{Var}(x)=\rho\sigma_y/\sigma_x$, and that of $x$ on $y$ is $\rho\sigma_x/\sigma_y$. Their product is $\rho^2$, which is at most one, so the second regression line, drawn in the same $(x,y)$ plane with slope $1/b_{xy}$, is always steeper than the first unless the correlation is perfect. Neither regression recovers "the" line through the data when both variables are noisy; that requires total least squares or an errors-in-variables model. This is also why a variable regressed on a noisy measurement of another has an attenuated slope (regression dilution), by the reliability factor $\mathrm{Var}(x_{\text{true}})/\mathrm{Var}(x_{\text{observed}})$.

**Q6. "What is the variance of the sum of $n$ assets each with variance $\sigma^2$ and pairwise correlation $\rho$? What does diversification achieve?"** $\mathrm{Var}(\sum_iX_i)=n\sigma^2+n(n-1)\rho\sigma^2$, so the variance of the equal-weighted average is $\sigma^2(\rho+(1-\rho)/n)$, which tends to $\rho\sigma^2$, not zero, as $n$ grows: diversification removes idiosyncratic risk but not the common factor. With $\rho=0.3$, even infinitely many assets leave a standard deviation of $`\sqrt{0.3}\approx55\%`$ of a single asset's. This is the same formula as the variance of a random forest's average (Chapter 9, Q1) and of an ensemble of correlated models, and it explains why decorrelating signals is often worth more than improving any single one.

**Q7. "A strategy has a daily Sharpe ratio of 0.1. What is its annualized Sharpe ratio, and how many years of data are needed to be confident it is positive?"** With independent daily returns, mean and variance both scale linearly with time, so the Sharpe ratio scales with the square root of time: $0.1\times\sqrt{252}\approx1.59$ annualized. The $t$-statistic for a positive mean return is $\mathrm{SR}\sqrt T$ with $T$ the number of periods, so $t=2$ requires $T=(2/0.1)^2=400$ days, about 1.6 years, and a strategy with an annual Sharpe of 0.5 needs $(2/0.5)^2=16$ years. If many strategies were tried, the best backtest is inflated by the winner's curse (Chapter 11, Q11), and corrections such as the deflated Sharpe ratio account for the number of trials. Serial correlation in returns makes the square-root scaling wrong, and fat tails make the normal approximation optimistic.

**Q8. "An event has not happened in $n$ independent trials. What is a 95% upper confidence bound on its probability?"** If the probability is $p$, the chance of zero events in $n$ trials is $(1-p)^n\approx e^{-np}$. The largest $p$ for which this is at least $0.05$ satisfies $np=-\ln0.05\approx3.0$, so the bound is about $3/n$, the "rule of three." With 1,000 test cases and no failures, one can claim with 95% confidence only that the failure rate is below 0.3%. This is the right answer to "our model never made this error in testing; is it safe?", and it sets the size of evaluation sets needed to support claims about rare failures: demonstrating a rate below $10^{-4}$ needs about 30,000 failure-free trials.

**Q9. "$`X`$ and $Y$ are independent standard normals. What is $\mathbb{E}[X\mid X+Y=s]$? What if $X$ has variance $\tau^2$ and $Y$ variance $\sigma^2$?"** By symmetry, $\mathbb{E}[X\mid X+Y=s]=\mathbb{E}[Y\mid X+Y=s]$ and the two sum to $s$, so each is $s/2$. With unequal variances, $(X,X+Y)$ is jointly Gaussian with $\mathrm{Cov}(X,X+Y)=\tau^2$ and $\mathrm{Var}(X+Y)=\tau^2+\sigma^2$, so $\mathbb{E}[X\mid X+Y=s]=s\tau^2/(\tau^2+\sigma^2)$. This is Bayesian shrinkage: if $X$ is a true effect with prior variance $\tau^2$ and $Y$ measurement noise, the best estimate shrinks the observation towards the prior mean by the factor $\tau^2/(\tau^2+\sigma^2)$, the formula behind empirical-Bayes estimates of many noisy quantities (batting averages, A/B tests across many segments, Chapter 4, Q9's regression to the mean).

**Q10. "What is the covariance between the counts of two categories in a multinomial sample?"** With $n$ independent draws and category probabilities $p_i$, write the count of category $i$ as a sum of indicators $N_i=\sum_kI_{ik}$. For different draws the indicators are independent; within one draw, $I_{ik}I_{jk}=0$ for $i\ne j$, so $\mathrm{Cov}(I_{ik},I_{jk})=-p_ip_j$. Summing over draws, $\mathrm{Cov}(N_i,N_j)=-np_ip_j$, negative because the counts compete for a fixed total. This is needed for the standard error of a difference between two category proportions estimated from the same sample, for example the share of users choosing option A minus the share choosing B, whose variance is $(p_A+p_B-(p_A-p_B)^2)/n$, larger than the naive sum of the two separate variances would suggest.

**Q11. "You toss a fair coin until two consecutive tosses are the same. What is the expected number of tosses?"** After the first toss, each subsequent toss matches the previous one with probability $1/2$, independently, so the number of additional tosses is geometric with mean 2, and the expected total is 3. The tempting error is to set up a complicated state machine; recognizing that only "matches the previous toss or not" matters gives the answer immediately. The variant "until you see three consecutive heads" requires states for the current run length: with $e_k$ the expected remaining tosses with a run of $k$ heads, $e_0=1+\tfrac12e_1+\tfrac12e_0$, $e_1=1+\tfrac12e_2+\tfrac12e_0$, $e_2=1+\tfrac12\cdot0+\tfrac12e_0$, which gives $e_0=14$, consistent with the pattern formula $2+4+8$ of Chapter 3, Q1.

**Q12. "Estimate $\pi$ by throwing random points into the unit square. How many points do you need for three correct decimal places?"** The fraction of points inside the quarter circle estimates $\pi/4$, so $\hat\pi=4\hat p$ with $p=\pi/4\approx0.785$. Its standard deviation is $4\sqrt{p(1-p)/n}\approx1.64/\sqrt n$. Three decimal places with 95% confidence needs a half-width of $0.0005$, so $1.96\times1.64/\sqrt n\le0.0005$, giving $n\approx4\times10^7$ points. Monte Carlo error falls like $1/\sqrt n$, so each additional digit costs a factor of 100 in samples; variance-reduction techniques (stratification, control variates, antithetic sampling) or quasi-random points, whose error falls nearly like $1/n$ in low dimensions, are how this is improved. The question tests whether a candidate can turn a precision requirement into a sample size, which is the same skill as Chapter 3, Q8.

```python
# Checks for the interview answers of this section.
import numpy as np
from scipy import stats
rng = np.random.default_rng(0); n = 2_000_000

# Q1: triangle probability for two uniform breaks, and for breaking the longer piece.
u, v = rng.random(n), rng.random(n); a, b = np.minimum(u, v), np.maximum(u, v); pieces = np.stack([a, b - a, 1 - b])
print("Q1 two breaks:", round(np.mean(pieces.max(0) < 0.5), 4), " theory 0.25")
first = rng.random(n); longer = np.maximum(first, 1 - first); shorter = 1 - longer; cut = rng.random(n) * longer
p2 = np.stack([shorter, cut, longer - cut]); print("Q1 break the longer piece:", round(np.mean(p2.max(0) < 0.5), 4), " theory", round(2 * np.log(2) - 1, 4))

# Q2: minimum correlation and positive semidefiniteness.
lo = np.cos(2 * np.arccos(0.9)); print("Q2 bound:", round(lo, 4))
for c in (lo - 0.01, lo + 0.01):
    M = np.array([[1, 0.9, c], [0.9, 1, 0.9], [c, 0.9, 1]]); print(f"Q2 corr(X,Z)={c:.3f}: min eigenvalue {np.linalg.eigvalsh(M).min():+.4f}")

# Q3: order statistics and mean distance.
U = np.sort(rng.random((400_000, 5)), 1); print("Q3 E[k-th of 5]:", np.round(U.mean(0), 4), " k/(n+1):", np.round(np.arange(1, 6) / 6, 4))
print("Q3 E|U-V|:", round(np.abs(u - v).mean(), 4))

# Q4: reflection principle, with fine and coarse discretization.
for steps in (1000, 20):
    W = np.cumsum(rng.standard_normal((100_000, steps)) / np.sqrt(steps), 1)
    print(f"Q4 {steps} steps: P(max >= 1) = {np.mean(W.max(1) >= 1):.4f}, continuous theory {2 * (1 - stats.norm.cdf(1)):.4f}")

# Q5: product of the two regression slopes equals rho^2.
x = rng.standard_normal(n); y = 0.6 * x + 0.8 * rng.standard_normal(n)
bxy = np.cov(x, y)[0, 1] / x.var(); byx = np.cov(x, y)[0, 1] / y.var(); print("Q5 product of slopes:", round(bxy * byx, 4), " rho^2:", round(np.corrcoef(x, y)[0, 1] ** 2, 4))

# Q6: variance of an average of correlated assets.
for m in (1, 10, 1000):
    print(f"Q6 n={m}: variance of the average {0.3 + 0.7 / m:.4f} (sigma = 1, rho = 0.3)")

# Q7: Sharpe scaling and required sample size.
print("Q7 annualized:", round(0.1 * np.sqrt(252), 3), " days for t=2:", round((2 / 0.1) ** 2), " years for annual SR 0.5:", round((2 / 0.5) ** 2))

# Q8: rule of three.
print("Q8 exact bound for n=1000:", round(1 - 0.05 ** (1 / 1000), 5), " 3/n:", 3 / 1000)

# Q9: conditional expectation given the sum (shrinkage).
tau, sig = 2.0, 1.0; X = rng.normal(0, tau, n); Y = rng.normal(0, sig, n); S = X + Y; m = np.abs(S - 3.0) < 0.02
print("Q9 E[X | X+Y=3]:", round(X[m].mean(), 3), " formula:", round(3 * tau ** 2 / (tau ** 2 + sig ** 2), 3))

# Q10: multinomial covariance.
p = np.array([0.2, 0.3, 0.5]); counts = rng.multinomial(100, p, size=400_000)
print("Q10 Cov(N1, N2):", round(np.cov(counts[:, 0], counts[:, 1])[0, 1], 3), " -n p1 p2:", -100 * 0.2 * 0.3)

# Q11: tosses until two consecutive are equal; until three heads in a row.
flips = rng.integers(0, 2, (100_000, 300)); same = flips[:, 1:] == flips[:, :-1]
print("Q11 until two equal:", round((same.argmax(1) + 2).mean(), 3))
hhh = (flips[:, :-2] == 1) & (flips[:, 1:-1] == 1) & (flips[:, 2:] == 1); ok = hhh.any(1)
print("Q11 until HHH:", round((hhh.argmax(1) + 3)[ok].mean(), 2), " (theory 14; sequences without HHH in 300 tosses:", round(1 - ok.mean(), 4), ")")

# Q12: Monte Carlo pi sample size.
pp = np.pi / 4; sd1 = 4 * np.sqrt(pp * (1 - pp)); print("Q12 sd per point:", round(sd1, 3), " n needed:", f"{(1.96 * sd1 / 0.0005) ** 2:.2e}")
```

### Statistical reasoning interviews

These are original exercises, not claims about questions asked by a particular employer. They develop three kinds of reasoning relevant to demanding research, quantitative, and analytical interviews: reconstructing a probability model, defending an inference procedure, and identifying what a product experiment actually estimates. They complement the role discussions earlier in this chapter. Read only the question first. State the sampling protocol and estimand before computing; after solving it, answer the follow-up without assuming that the original conclusion survives.

![Selection changes the distribution being analyzed. Standard normal estimates have mean zero before selection; retaining only positive estimates gives a truncated distribution with positive mean.](../diagrams/statistical-selection.pdf)

#### Sampling, conditioning, and estimation

**Q13. "You flip a coin until its first head and estimate its head probability by one divided by the number of flips. Is the estimate unbiased?"** Let $T\sim\mathrm{Geom}(p)$ on the positive integers. Although $\mathbb{E}[T]=1/p$, taking a reciprocal does not commute with expectation. For $0< p<1$,

```math
\mathbb{E}\left[\frac1T\right]
=\sum_{t=1}^\infty\frac{p(1-p)^{t-1}}t
=-\frac{p\log p}{1-p}>p.
```

The series uses $\sum_{t\ge1}z^t/t=-\log(1-z)$. For a fair coin, the expectation is $\log2$, rather than $1/2$. The estimate is also the likelihood maximizer for this stopped experiment: its likelihood is $p(1-p)^{T-1}$. Being an MLE does not make it unbiased. *Tempting wrong answer:* the observed proportion is always unbiased. Fixed-sample unbiasedness does not survive every data-dependent sample size. *Follow-up:* observe $r$ heads and stop. Then $r/T$ is consistent as $r$ grows, while for $r>1$, $(r-1)/(T-1)$ is exactly unbiased. To verify the latter, multiply the negative-binomial probability $\binom{t-1}{r-1}p^r(1-p)^{t-r}$ by $(r-1)/(t-1)$ and use the negative-binomial series after replacing the binomial coefficient by $\binom{t-2}{r-2}$.

**Q14. "From a fixed number of Bernoulli observations, construct an unbiased estimator of the reciprocal probability."** In general this is impossible for $1/p$ over $0< p<1$. For any real-valued statistic on a fixed binary sample of size $n$, its expectation is a finite sum of terms $p^s(1-p)^{n-s}$, and therefore a polynomial in $p$ of degree at most $n$. No such polynomial equals $1/p$ on an interval. Independent auxiliary randomization with finite conditional means does not change this polynomial argument. *Tempting wrong answer:* invert the unbiased sample proportion, ignoring both its zero event and nonlinear bias. *Follow-up:* allow a random sample size and stop at the first success. Now $T$ is unbiased for $1/p$, and the support of the data is infinite. The impossibility depended on the experiment, not merely on the function being nonlinear. Compare $p^2$, which does have the unbiased distinct-pair estimator of Chapter 4.

**Q15. "The sample variance is unbiased. Is the sample standard deviation also unbiased?"** No. The square root is concave, so Jensen's inequality gives $\mathbb{E}[s]\le\sqrt{\mathbb{E}[s^2]}=\sigma$, strictly unless $s^2$ is constant. For two Gaussian observations, $s=|X_1-X_2|/\sqrt2$. Since $(X_1-X_2)/(\sqrt2\sigma)$ is standard normal, $\mathbb{E}[s]=\sigma\sqrt{2/\pi}$. More generally, with $\nu=n-1$,

```math
\mathbb{E}[s]=\sigma\sqrt{\frac2\nu}
\frac{\Gamma((\nu+1)/2)}{\Gamma(\nu/2)}.
```

This follows by integrating $\sqrt{V/\nu}$ for $V\sim\chi^2_\nu$. *Tempting wrong answer:* Bessel's correction fixes every function of the variance estimate. *Follow-up:* should one always remove this bias? No. Compare the mean squared error and intended decision; unbiasedness is one criterion, and an exact Gaussian correction is not distribution-free.

**Q16. "All observations are below a threshold. Can a confidence interval rule out a larger population maximum?"** For $X_i\sim\mathrm{Uniform}(0,\theta)$ and maximum $M$, $P_\theta(M/\theta\le u)=u^n$. Therefore

```math
P_\theta\left(M\le\theta\le\frac{M}{\alpha^{1/n}}\right)=1-\alpha.
```

An exact one-sided upper bound is possible even though no observation can exceed $M$: the probability of missing the top part of the support is known under the model. With $n=10$ and $\alpha=0.05$, the upper bound is about $1.349M$. *Tempting wrong answer:* append a normal standard error to $M$, even though the endpoint estimator has a different convergence rate and asymmetric sampling distribution. *Follow-up:* what if the distribution is only known to be bounded, with an unknown shape? The uniform pivot disappears. A tiny probability arbitrarily far above all observed data can make an unknown endpoint arbitrarily large, so this confidence statement is not distribution-free.

**Q17. "Why can the ordinary bootstrap fail for that maximum, even with a large sample?"** Every resampled value is at most $M$, so a bootstrap maximum $M^\ast$ cannot represent the unseen region above the observed maximum. Conditional on distinct continuous observations,

```math
P(M^\ast=M\mid X)=1-(1-1/n)^n\longrightarrow1-e^{-1}.
```

Thus $n(M^\ast-M)$ has a nonvanishing atom at zero. By contrast, $n(M-\theta)$ under the uniform model has a continuous nondegenerate limiting distribution. The usual bootstrap distribution does not approximate the relevant endpoint error. *Tempting wrong answer:* more bootstrap replicates fix the problem. They estimate the wrong conditional approximation more accurately. *Follow-up:* name a repair. Use the parametric endpoint pivot if the uniform model is justified, or carefully calibrated subsampling or an m-out-of-n bootstrap for the nonregular statistic; a generic percentile interval is not a repair by itself.

**Q18. "A dataset contains a million Bernoulli observations. Is a normal confidence interval automatically reliable?"** No. Let the event probability be $10^{-6}$. The expected number of successes is one, and $P(S=0)=(1-10^{-6})^{10^6}\approx e^{-1}$. On that common event, the Wald interval uses estimated variance zero and collapses to zero, excluding the true positive probability. The relevant effective information is the expected successes and failures, not the number of rows alone. *Tempting wrong answer:* the central limit theorem starts working after a universal sample size such as 30. A sequence with $np$ bounded has a Poisson limit instead of the usual Gaussian regime. *Follow-up:* after zero successes, an exact one-sided level-$`1-\alpha`$ upper bound solves $(1-p)^n=\alpha$, giving $1-\alpha^{1/n}$, approximately $-\log\alpha/n$. This yields the familiar approximate rule of three at 95% confidence; it is an upper bound, not an estimate that three events occurred.

**Q19. "Two hundred observations have a Cauchy distribution. How much more accurate is their average than one observation?"** It is not more concentrated: for independent standard Cauchy variables, the average is again standard Cauchy. The characteristic function is $e^{-|t|}$, so the average's characteristic function is $(e^{-|t|/n})^n=e^{-|t|}$. The population mean and variance do not exist. A plot from a finite sample can still look reassuring by chance. *Tempting wrong answer:* standard error always falls as $1/\sqrt n$. That conclusion needs moment and dependence assumptions. *Follow-up:* can the location be estimated consistently? Yes. The sample median estimates the population median, and its asymptotic variance is $1/(4nf(0)^2)=\pi^2/(4n)$ because the Cauchy density at zero is $1/\pi$. A location parameter need not be a population expectation.

**Q20. "A coin's unknown probability has a uniform prior. Are two future tosses independent?"** They are conditionally independent given $p$, but not independent after integrating it out. Both have marginal head probability $1/2$, while

```math
P(H_1,H_2)=\mathbb{E}[p^2]=\frac13,\qquad
\mathrm{Cov}(I_1,I_2)=\frac13-\frac14=\frac1{12}.
```

Their correlation is $1/3$. Shared parameter uncertainty induces dependence. After $s$ heads and $f$ tails, the predictive correlation between two new tosses under the Beta posterior is $1/(s+f+3)$. *Tempting wrong answer:* the physical tosses are independent, so their predictive probabilities multiply after marginalization. *Follow-up:* does observing a head change the coin? No; it changes the posterior about the shared coin. This same distinction explains dependence among future observations in hierarchical models and why averaging many predictions from one fitted model does not erase uncertainty about that model.

**Q21. "At a random time you inspect a renewal process. Is the interval you land in an ordinary interval?"** It is length-biased. Under a stationary renewal process with positive iid intervals $L$ and finite mean, a random time lands in intervals of length $\ell$ in proportion to $\ell$. Thus the mean containing interval is $\mathbb{E}[L^2]/\mathbb{E}[L]$, if the second moment exists. Conditional on that interval, the inspection location is uniform, so the expected forward wait is

```math
\mathbb{E}[W]=\frac{\mathbb{E}[L^2]}{2\mathbb{E}[L]}.
```

If intervals are 1 or 3 with equal probability, their ordinary mean is 2, but the mean forward wait is $5/4$, not 1. *Tempting wrong answer:* half the mean interval. That ignores selection into the interval being inspected. *Follow-up:* exponential intervals have mean wait equal to their original mean, by memorylessness; constant intervals have mean wait half their length. A finite observation window needs boundary handling and does not automatically produce the stationary distribution.

**Q22. "Independent Gaussian measurements become negatively correlated after subtracting their sample mean. Why?"** Let $R_i=X_i-\bar X$ for independent measurements of variance $\sigma^2$. Then

```math
\mathrm{Var}(R_i)=\sigma^2(1-1/n),\qquad
\mathrm{Cov}(R_i,R_j)=-\sigma^2/n\quad(i\ne j).
```

Expand the covariance using $\mathrm{Cov}(X_i,\bar X)=\sigma^2/n$ and $\mathrm{Var}(\bar X)=\sigma^2/n$. The residuals must sum to zero: if one rises, the others must compensate. In the Gaussian case the residual vector is also independent of $\bar X$ because the two projections are orthogonal. *Tempting wrong answer:* centering is deterministic preprocessing, so it preserves independence. Each centered value uses every observation. *Follow-up:* residuals from regression have covariance $\sigma^2(I-H)$, with unequal diagonal variances and correlated off-diagonal entries; treating them as a fresh independent sample can invalidate a test.

**Q23. "A model predicts only a class base rate. Can it be perfectly calibrated and still useless for ranking?"** Yes. If prevalence is $p$, predicting $p$ for every example is calibrated: among examples assigned $p$, the positive fraction is $p$. Its AUC is $1/2$ with the usual half-credit for ties, and its Brier score is $p(1-p)$. Calibration alone does not measure resolution. If prevalence changes to $q$, the same fixed predictions become miscalibrated even though the model code has not changed. *Tempting wrong answer:* a calibrated model must discriminate well. *Follow-up:* can a highly discriminative score be poorly calibrated? Apply a strictly increasing distortion to a good probability score. Rankings and AUC stay the same, but expected costs at a probability threshold can change substantially. State whether a proposed fix changes ranking, probabilities, or the decision rule.

**Q24. "Two independent normal estimates are unbiased. Is the ratio of the estimates an unbiased estimate of the ratio?"** Generally no, and its expectation may not exist. A normal denominator with nonzero density near zero creates a reciprocal singularity; a denominator whose mean is many standard errors from zero can make the problem rare without making the literal expectation finite. The delta method is a local approximation, not an existence theorem for moments. For sample means $\bar A,\bar B$ with $\mu_B\ne0$, finite joint covariance, and suitable asymptotics, the first-order variance is

```math
\mathrm{Var}(\bar A/\bar B)\approx\frac1n\left(
\frac{\sigma_A^2}{\mu_B^2}
+\frac{\mu_A^2\sigma_B^2}{\mu_B^4}
-\frac{2\mu_A\sigma_{AB}}{\mu_B^3}\right).
```

*Tempting wrong answer:* divide expectations, then combine independent standard errors even when numerator and denominator share observations. *Follow-up:* near a zero denominator, Fieller-type confidence sets for a ratio may be unbounded. An unbounded set can accurately report weak identification rather than a failed algorithm.

**Q25. "You observe one unbiased noisy estimate of a parameter, then choose whether to report it based on its sign. Is the reported estimate unbiased?"** No. If $Z\sim\mathcal{N}(\theta,\sigma^2)$ and only positive results are reported, then

```math
\mathbb{E}[Z\mid Z>0]
=\theta+\sigma\frac{\varphi(\theta/\sigma)}{\Phi(\theta/\sigma)}.
```

At $\theta=0$, it is $\sigma\sqrt{2/\pi}$. Derive it by standardizing the truncated normal and integrating $u\varphi(u)=-\varphi'(u)$. *Tempting wrong answer:* each underlying estimator is unbiased, so the published collection is unbiased. Conditioning on selection changes the distribution. *Follow-up:* independent replication estimates the selected parameter without reusing the original selection noise, but reporting only positive replications repeats the problem. A selection-adjusted interval must account for the selection event, while a hierarchical model adds assumptions about the distribution of effects.

**Q26. "Can adding an unbiased independent measurement make an estimate worse?"** Yes, if it is given a poor weight. Let $X,Y$ estimate the same mean with independent variances 1 and 9. Their equal-weight average has variance $(1+9)/4=2.5$, worse than using $X$ alone. For $wX+(1-w)Y$, minimizing $w^2+9(1-w)^2$ gives $w=9/10$ and variance $9/10$. With covariance $c$, the minimizing unconstrained weight becomes $(9-c)/(10-2c)$, which need not lie in $[0,1]$. *Tempting wrong answer:* averaging always reduces noise. It reduces variance relative to an individual observation only under appropriate variance and covariance conditions. *Follow-up:* if weights are estimated from the same small sample, their estimation error can offset the theoretical improvement; regularize them or evaluate them on independent data.

**Q27. "A 95% confidence interval was computed after inspecting the data and choosing the most interesting subgroup. Does it still have 95% coverage?"** The original guarantee concerns a fixed procedure and target. Choosing the subgroup because its estimate is extreme makes the selected error atypical. If $m$ independent null estimates each use a 95% interval, the probability that all contain zero is $0.95^m$, and selecting an interval that excludes zero can make the reported coverage much worse. Dependence changes the exact calculation. *Tempting wrong answer:* every interval is individually labelled 95%, so selection is harmless. *Follow-up:* pre-specify subgroups, use a fresh confirmation set, construct simultaneous intervals, or use an explicitly selection-aware procedure. Replacing p-values with confidence intervals does not remove multiplicity when the same data select what is reported.

**Q28. "A bootstrap confidence interval is extremely narrow. Does that establish the model will work at a new hospital?"** No. Resampling approximates variability under the empirical sampling distribution. It does not create patients from a different population, repair mislabeled outcomes, or represent an unseen hospital's data-collection policy. A precise estimate of the wrong target remains wrong. Specify whether the estimand is performance on the sampled hospitals or on a population of hospitals, and resample the relevant independent units. *Tempting wrong answer:* thousands of bootstrap replicates stand in for thousands of new datasets from anywhere. *Follow-up:* leave-one-hospital-out evaluation can reveal transport problems but still relies on how representative the observed hospitals are. Separate sampling uncertainty, training uncertainty, and uncertainty about the deployment distribution.

#### Laboratory for sampling and estimation traps

The checks enumerate finite cases or evaluate the derived distributions. They deliberately include a nonregular example; a passing numerical identity does not make a method regular.

```python
def statistical_trap_checks_a():
    import numpy as np
    from scipy import stats, special
    p = 0.5
    t = np.arange(1, 1000)
    assert np.isclose(np.sum(p * (1-p) ** (t-1) / t), np.log(2))
    r = 4
    mass = stats.nbinom.pmf(t-r, r, p)
    valid = t >= r
    assert np.isclose(np.sum(mass[valid] * (r-1)/(t[valid]-1)), p)
    assert np.isclose(np.sqrt(2) * special.gamma(1) / special.gamma(0.5),
                      np.sqrt(2/np.pi))
    assert np.isclose(0.05 ** (-1/10), 1.3492828477)
    assert np.isclose((1-1e-6) ** 1000000, np.exp(-1), rtol=1e-5)
    assert np.isclose(1-0.05 ** (1/1000000), -np.log(0.05)/1000000, rtol=1e-5)
    assert np.isclose(stats.beta.moment(2, 1, 1) - 0.25, 1/12)
    assert np.isclose((1+9)/2 / (2 * ((1+3)/2)), 5/4)
    n = 5
    residual_cov = np.eye(n) - np.ones((n, n))/n
    assert np.allclose(residual_cov.sum(0), 0)
    assert np.isclose(stats.norm.pdf(0)/stats.norm.cdf(0), np.sqrt(2/np.pi))
    assert np.isclose(0.9 ** 2 + 9 * 0.1 ** 2, 0.9)
    print("statistics traps A: stopped sampling, endpoint, dependence, selection passed")
statistical_trap_checks_a()
```

#### Experiments, selection, and decisions

**Q29. "Variant A has a higher average user click-through rate, while variant B has a higher overall click-through rate. Can both be correct?"** Yes; they estimate different quantities. In A, one user clicks once in one view and another clicks zero times in 99 views. The mean of user rates is $1/2$, but the ratio of total clicks to total views is $1/100$. In B, each of two users clicks twice in ten views, giving both summaries $1/5$. A wins on the first estimand and B on the second. More generally, the pooled rate weights users in proportion to their views. *Tempting wrong answer:* one calculation must be an implementation bug. *Follow-up:* which should a randomized experiment use? Decide from the product objective, then align uncertainty with user randomization. If treatment changes the number of views, it changes those weights too. A pooled-rate lift can reflect exposure composition rather than a uniform improvement in users' propensity to click. Report numerator, denominator, and an appropriate user-level analysis.

**Q30. "Can CUPED remove the entire real treatment effect?"** Yes, if it uses a post-treatment covariate that carries that effect. Consider randomized $T$, outcome $Y=aT+\epsilon$, and adjustment variable $X=T$, with independent mean-zero $\epsilon$. The fitted coefficient $\mathrm{Cov}(X,Y)/\mathrm{Var}(X)$ is $a$, so $Y-a(X-\mathbb{E}X)=\epsilon+a\mathbb{E}T$ has zero treatment contrast. This is adjustment for treatment itself, disguised as variance reduction. *Tempting wrong answer:* a covariate highly correlated with the outcome must improve the experiment. The adjustment needs to preserve the estimand. *Follow-up:* may a pre-treatment covariate coefficient be learned on experiment outcomes? Often yes with appropriate regression adjustment and inference, but finite-sample fitting, many covariates, and flexible learners require care. Pre-specification, treatment interactions where appropriate, sample splitting or cross-fitting, and valid standard errors matter. Avoid presenting a population variance identity as a guarantee for every estimated adjustment.

**Q31. "Two models have accuracies 85% and 86.5% on 1,000 common examples. Are their margins enough to compute a paired p-value?"** No. Let $b$ be examples only B gets right and $c$ examples only A gets right. The margins tell us only $b-c=15$, while McNemar's uncertainty depends on $b+c$. If $(b,c)=(15,0)$, an exact two-sided binomial p-value is $2/2^{15}$. If $(b,c)=(150,135)$, the approximate chi-squared statistic is only $15^2/285$, giving much weaker evidence. Both pairs fit those accuracy margins. *Tempting wrong answer:* run a two-independent-proportions test without checking whether outputs are paired. *Follow-up:* request the joint correctness table or per-example predictions, and account for shared users or duplicated source problems as well. A paired design removes shared difficulty variation only to the extent that the outcomes covary; the amount cannot be recovered from the two aggregate accuracies.

**Q32. "One treatment effect is significant and another is not. Are the effects significantly different?"** Not necessarily. Suppose independent Gaussian effect estimates are 2 and 1.9, both with standard error 1. Their two-sided p-values lie on opposite sides of 0.05, but their difference has z-score $0.1/\sqrt2$. Conversely, estimates 1.8 and $-1.8$ with the same standard errors are each nonsignificant at 0.05, while their difference has z-score $3.6/\sqrt2>1.96$. *Tempting wrong answer:* significance is a property one can subtract. Test the contrast itself. *Follow-up:* if the estimates share a control group, include their covariance in $\mathrm{Var}(\hat\tau_1-\hat\tau_2)$. For subgroup effects, fit and test the relevant treatment-by-subgroup interaction instead of comparing two thresholded labels.

**Q33. "Twenty valid tests each have a 5% false-positive rate. What is the chance of at least one false positive?"** The familiar $1-0.95^{20}$ requires independence. If every test uses the same p-value, the chance is 0.05. If their rejection events are disjoint, the chance can be 1. With exactly 0.05 marginal rejection probabilities, the union lies between 0.05 and $\min(1,20\times0.05)$. Bonferroni works without independence because the union bound does not need it. *Tempting wrong answer:* automatically insert the number of tests into the independent formula. *Follow-up:* correlated metrics do not make multiplicity disappear, and estimating an "effective number" of tests needs justification. For Benjamini–Hochberg, state the dependence conditions; arbitrary dependence is not covered by the basic independence argument.

**Q34. "A test has 80% power and a 5% false-positive rate. If it is significant, how likely is a real effect?"** The question needs the prevalence of real effects, or an explicit prior over hypotheses. If 1% of tested hypotheses have effects at the alternative used to define that power, Bayes' rule gives

```math
P(\text{effect}\mid\text{reject})
=\frac{0.01\times0.8}{0.01\times0.8+0.99\times0.05}
\approx0.139.
```

Thus a significant result can still be unlikely to correspond to a real effect in a low-base-rate search. *Tempting wrong answer:* 95%, obtained by reading the Type I error backward. *Follow-up:* real effects have a distribution of sizes, so a single advertised power must be replaced by power averaged over that distribution. Publication selection, adaptive testing, and miscalibrated p-values change the calculation again. This is a model-based positive predictive value, not the posterior probability associated with every observed p-value.

**Q35. "Under the null, is every valid p-value uniform?"** No. Validity requires $P_0(P\le u)\le u$, with equality under suitable continuous exact constructions. With one fair-coin observation, a one-sided test for a high head probability has p-value $1/2$ after heads and 1 after tails. It is valid but has only two possible values. An asymptotic p-value is only approximately calibrated, and a composite-null p-value may be conservative. *Tempting wrong answer:* a histogram with spikes proves the test is broken. *Follow-up:* randomization within the atoms can produce exact uniformity for a fully specified discrete null, but randomizing reported evidence is a deliberate procedural choice. A set of p-values selected for significance is also far from uniform even when the original tests were valid.

**Q36. "Can a permutation test of equal means be invalid when the population means really are equal?"** Yes. An unstudentized permutation test is exactly calibrated under exchangeability, which usually means the two samples have the same distribution under the null. Equal means alone allow unequal variances or shapes. With unequal sample sizes and variances, permuting labels can give the wrong reference variance for the difference of means. *Tempting wrong answer:* permutation tests have no assumptions. *Follow-up:* a suitably studentized statistic can yield asymptotically valid permutation inference for weaker nulls under additional conditions. Distinguish that result from finite-sample exactness. For paired data, the allowed transformations must respect the design; swapping signs of paired differences also requires the relevant symmetry or randomization justification.

**Q37. "Why do ten thousand events sometimes contain information comparable to only a few hundred independent observations?"** If $K$ independent users each contribute $m$ events with common event variance $\sigma^2$ and within-user correlation $\rho$, then

```math
\mathrm{Var}(\bar Y)=\frac{\sigma^2}{Km}[1+(m-1)\rho].
```

Count $Km$ diagonal covariance terms and $Km(m-1)$ within-user off-diagonal terms. With $m=100$ and $\rho=0.05$, the design effect is 5.95, so the standard error is about 2.44 times the independent-event calculation. *Tempting wrong answer:* randomizing users makes every event independent. *Follow-up:* unequal cluster sizes require a more careful variance calculation, especially when cluster size relates to outcomes. A large event count cannot rescue an experiment with very few randomized clusters; cluster-robust asymptotics need enough independent clusters.

**Q38. "The treatment increases revenue per purchaser but decreases revenue per assigned user. Is the experiment contradictory?"** No. Revenue per assigned user factors into purchase probability times mean revenue conditional on purchase, when zero revenue is assigned to nonpurchasers. A treatment can deter lower-spending purchasers, increasing the conditional mean while lowering total revenue. Conditioning on purchase also conditions on a post-treatment event, so purchasers in the two arms need not be comparable populations. *Tempting wrong answer:* the higher purchaser metric proves the treatment helps those who buy. *Follow-up:* use an intention-to-treat metric for the launch decision, report conversion and basket size as a decomposition, and distinguish that descriptive decomposition from a causal effect among a fixed set of purchasers. Identifying effects within latent "would purchase under either treatment" groups needs additional assumptions.

**Q39. "A randomized experiment has no confounding. Can analyzing only observed outcomes introduce confounding?"** Yes. Let treatment affect whether a user responds to a survey, and let satisfaction also affect response. The response indicator is a collider on treatment $\to$ response $\leftarrow$ satisfaction. Restricting to responders can associate randomized treatment with latent satisfaction. Randomization protects the assigned population, not every selected subset of it. *Tempting wrong answer:* post-randomization filtering cannot hurt a randomized design. *Follow-up:* report missingness by arm; use an observation model or weighting only under defensible assumptions; examine sensitivity or bounds for nonignorable missingness. Filling every missing response with the overall mean neither recovers the missing counterfactuals nor supplies valid uncertainty.

**Q40. "You stop a Bayesian experiment when the posterior probability exceeds 95%. Has Bayes' rule become invalid?"** Not merely because of stopping. If the stopping rule is known, parameter-free conditional on the observed history, and all relevant observations are retained, its contribution to the likelihood does not depend on the parameter. The posterior for that history uses the same likelihood factors as at a fixed horizon. However, the frequentist probability of ever crossing that posterior threshold is a different operating characteristic and need not be 5%. *Tempting wrong answer:* either Bayesian updating is always invalid under peeking or Bayesian stopping automatically controls frequentist Type I error. *Follow-up:* study the decision rule's repeated-sampling error, expected sample size, prior sensitivity, and costs. A reported stopping event without the underlying observations is a different dataset and needs its own likelihood.

**Q41. "Three random seeds favor a new method. Is adding more test examples the best way to establish the result?"** Only if test-sampling uncertainty is the bottleneck. More evaluation examples reduce uncertainty about each trained model's performance, but cannot reveal how the method behaves over new initializations and training orders. If seed-level performance has substantial variation, run additional independent training replicates, ideally with a justified pairing scheme and a matched tuning budget. *Tempting wrong answer:* a million test examples make three training runs a million independent repetitions of the learning algorithm. *Follow-up:* formulate a crossed analysis of seeds and evaluation items. Both methods seeing the same items enables pairing; the same integer seed does not by itself guarantee a favorable or even meaningful covariance between different training procedures. State the population over which the reported confidence interval averages.

**Q42. "A 95% prediction set has 95% coverage. May it fail on every example from a small subgroup?"** Yes. Marginal coverage averages over the deployment distribution. If a subgroup has probability at most 0.05, a procedure could fail on every member of that subgroup while covering everyone else and still satisfy the aggregate guarantee. Split conformal coverage is marginal under exchangeability; it is not a promise of 95% conditional coverage at every feature vector. *Tempting wrong answer:* distribution-free means equally valid for every subgroup and under any distribution shift. *Follow-up:* use group-conditional calibration for pre-specified sufficiently populated groups where justified, report subgroup coverage and set size, and account for small-group uncertainty. Arbitrarily fine finite-sample conditional coverage without assumptions generally forces uninformative sets.

**Q43. "A company tests many alternatives, selects a winner, then runs a fresh confirmatory experiment. Must its confirmation still correct for every alternative originally tried?"** For a single pre-specified confirmatory test on genuinely independent new data, selection on the old data does not invalidate that test's conditional null calibration. Given the selected candidate, the new null p-value is valid under its own assumptions. The discovery estimate remains optimistic, and testing many finalists or repeatedly rerunning confirmation reintroduces multiplicity. *Tempting wrong answer:* selection can never be repaired, or a nominal confirmation erases every earlier bias. *Follow-up:* lock the candidate, primary metric, population, duration, and stopping rule before collecting confirmation data. Reusing exposed users or labels can create dependence and carryover, so a nominally new calendar period is not automatically an independent experiment.

**Q44. "A bandit shows arm A a higher observed average reward than arm B. Can an ordinary fixed-sample confidence interval decide which arm is better?"** Adaptive allocation makes each arm's sample count depend on its previous rewards. Conditioning on those counts, or stopping when an arm looks best, changes the sampling distribution; naive fixed-count normal intervals need not retain their nominal coverage. This does not mean that every adaptively collected mean is unusable. It means that the inference procedure must match the adaptive design. *Tempting wrong answer:* actions were randomized, so ordinary independent-arm testing is automatically valid. *Follow-up:* use a reserved randomized evaluation stream, design-based inverse-propensity estimates with logged assignment probabilities and adequate overlap, or appropriate martingale confidence sequences. An efficient reward-maximizing policy and an efficient effect-estimation experiment optimize different objectives.

#### Laboratory for experimental traps

```python
def statistical_trap_checks_b():
    import numpy as np
    from scipy import stats
    assert np.isclose(np.mean([1/1, 0/99]), 0.5)
    assert np.isclose((1+0)/(1+99), 0.01)
    assert np.isclose((2+2)/(10+10), 0.2)
    p_sparse = stats.binomtest(15, 15, 0.5).pvalue
    assert np.isclose(p_sparse, 2/2**15)
    p_discordant = stats.binomtest(150, 285, 0.5).pvalue
    assert p_discordant > 0.3
    assert 2*stats.norm.sf(2) < 0.05 < 2*stats.norm.sf(1.9)
    assert 2*stats.norm.sf(0.1/np.sqrt(2)) > 0.9
    assert 2*stats.norm.sf(3.6/np.sqrt(2)) < 0.05
    assert np.isclose(0.008/(0.008+0.0495), 0.1391304348)
    assert np.isclose(1+99*0.05, 5.95)
    assert np.isclose(np.sqrt(5.95), 2.4392621835)
    for u in np.linspace(0, 1, 101):
        null_cdf = 0.5 * (0.5 <= u) + 0.5 * (1.0 <= u)
        assert null_cdf <= u + 1e-12
    # Randomization does not survive outcome-dependent selection unchanged.
    # Independent binary treatment and satisfaction; respond if either is one.
    records = [(tr, sat) for tr in (0, 1) for sat in (0, 1) if tr or sat]
    means = [np.mean([sat for tr, sat in records if tr == arm]) for arm in (0, 1)]
    assert means == [1.0, 0.5]
    print("statistics traps B: estimands, pairing, multiplicity, clustering, selection passed")
statistical_trap_checks_b()
```

## Mock loops

Each mock loop below takes about 45 to 60 minutes and connects techniques the way an interview does. Run them with a partner who can change the problem's assumptions in mid-answer, since surviving the change is what is being tested.

**Loop 1: mathematics and statistics.** A conditional-probability problem with an ambiguous observation protocol (clarify it before computing; Problem 61.3); the expectation of a random count by indicator variables (Problem 61.25); a projection or least-squares derivation with the numerical argument for QR over the normal equations (Chapter 1 and Section B of Chapter 60); and an A/B test whose stopping rule violates the fixed-horizon assumption (Set D below). The point is to connect technique to judgment.

**Loop 2: machine-learning fundamentals.** Derive logistic cross-entropy from the Bernoulli likelihood; explain regularization as MAP estimation; compare bagging and boosting; derive PCA from reconstruction error; contrast forward and reverse KL; implement a stable softmax; and diagnose a model with high training accuracy and poor calibration (Chapters 7 to 11).

**Loop 3: deep learning and generative models.** Attention shapes and the $\sqrt{d_k}$ scaling; pre-norm against post-norm; MHA, MQA, and GQA; the VAE ELBO; GAN mode collapse; the change-of-variables formula for flows; score matching and flow matching; and finally, which model family fits a latency-constrained multimodal control problem, a question about trade-offs, not taxonomy (Chapters 16 to 26).

**Loop 4: reinforcement learning and post-training.** Bellman expectation and optimality equations; Monte Carlo against TD; the policy gradient with a baseline; GAE, PPO clipping, off-policy correction, SAC's entropy term, and distribution shift in offline RL; then RLHF, DPO, verifier-based RL, and GRPO. A strong answer notes where the data distribution comes from at every stage (Chapters 27 to 36).

**Loop 5: coding.** Linear regression, k-means, an MLP backward pass, attention, AdamW, breadth-first search, a heap problem, and a dynamic program, with tests, complexity, extreme values for numerical code, and shapes stated before writing tensor code (Chapters 60 and 64).

**Loop 6: distributed systems.** A model that does not fit: derive a memory budget, choose an initial sharding, explain all-reduce, reduce-scatter, and all-gather, read a trace in which communication fragments compute, diagnose a hang caused by one crashed rank, design a restartable checkpoint, and then redo the answer for inference serving (Chapters 40 to 44).

**Loop 7: research discussion.** Take a recent method and ask what its central hypothesis is, which baseline is decisive, which ablation could falsify the mechanism, whether compute and data are matched, whether the metric matches the claim, and what negative result would change your belief; then propose a follow-up with a fixed compute budget (Chapter 62). Judgment shows in what one chooses not to run.

**A mixed loop in six stages.** Probability with an ambiguous protocol; a linear-algebra derivation with its numerical caveat; a statistical experiment with optional stopping, many metrics, or selection; an ML derivation with shapes and assumptions (the ELBO, the policy gradient, attention scaling, forward against reverse KL); a coding stage implementing one primitive with an edge-case test and a numerical extreme; a systems stage that gives model size, sequence length, GPU count, and memory budget and asks for state and activation memory, the first bottleneck, a parallelism plan, and the communication it induces; and a research stage with a surprising result and a request for the next decisive measurement.

**A scoring rubric.** Score each answer on five dimensions. *Correctness*: are the mathematics and code right? *Assumption awareness*: does the candidate notice the information protocol, independence assumptions, causal structure, and hardware assumptions? *Depth*: can formulas be derived rather than recalled? *Judgment*: does the proposed experiment or system change actually discriminate between hypotheses? *Communication*: is the structure of the reasoning visible without burying the interviewer in detail? A weak answer is often not wrong in its final number; it is brittle, working only for the wording that was memorized. A strong answer reconstructs the problem from invariants and assumptions and survives changes to the story.

## Simulation set A: research reasoning

**A1. A representation improves linear probing but hurts fine-tuning.** A self-supervised encoder raises frozen linear-probe accuracy by 4 points but, after end-to-end fine-tuning, is 1 point worse than the baseline. Give mechanisms and a minimal experiment that separates them.

*Solution.* The representation may be more linearly separable but less adaptable, because information useful for adaptation was discarded; fine-tuning hyperparameters tuned for the baseline may be wrong for the new encoder, whose optimization geometry may need a different learning rate or layer-wise decay; or the probe gain may sit in features that end-to-end training replaces anyway. Fine-tune both encoders under a small controlled sweep of learning rate, weight decay, and the number of unfrozen layers, measuring how far the representation drifts. If retuning recovers the new encoder, the cause is optimization; if performance falls as deeper layers are unfrozen, fine-tuning destroys a useful geometry (where LP-FT helps; Chapter 58); if every well-tuned fine-tune remains worse while probes stay better across tasks, adaptation-relevant information is missing.

**A2. A multimodal model ignores one modality.** Removing the image at test time barely changes accuracy. Is the image encoder useless, does the dataset allow shortcuts, or is the fusion defective?

*Solution.* Compare paired predictions before interpreting the aggregate score. Labels $(1,1,0,0)$ and predictions $(1,0,0,1)$ give 50% accuracy, as do the shuffled predictions $(0,1,1,0)$, even though every prediction changes. A prediction change shows sensitivity to the intervention and can also arise from implausible image–text pairs. Compare text-only and image-only baselines, then use a held-out slice where the text alone is insufficient. Change the decisive image fact while keeping the question fixed and check whether the answer changes in the expected direction. Use an irrelevant visual change as a control. If the model succeeds on controlled image-dependent cases but gains little on the original benchmark, the benchmark may offer text shortcuts. If it fails on the controlled cases, evaluate the image encoder and fusion path separately before assigning the cause.

**A3. A larger model has worse validation loss at fixed steps.** A 10B model has lower training loss but worse validation loss than a 1B model after 100,000 steps. Does this contradict scaling laws?

*Solution.* No. Fixed steps need not mean fixed tokens, compute, or position in the learning-rate schedule, and a larger model may need different hyperparameters or more data. Compare at equal tokens, equal compute, and compute-optimal allocations, and use the train–validation gap to separate undertraining from overfitting. Scaling laws describe empirical regimes under specified allocations (Chapter 12), not a theorem that a larger model wins after the same number of updates.

**A4. Memorization or abstraction?** A model solves compositional puzzles from families seen in training. Design a test of whether it memorized templates or learned the rule.

*Solution.* Hold out new combinations of familiar primitives in structures absent from training; vary surface features (names, order, symbols) while keeping the rule; add counterfactual items where template cues point to the wrong answer; and measure accuracy as a function of compositional distance from training. Robustness to surface changes and to recombination, with failures only when the rule itself changes, supports abstraction; collapse under renaming supports templates. An IID test split cannot tell them apart.

**A5. Reward rises while task success falls.** During RL post-training, the learned reward model's score rises steadily while an exact task verifier's success rate falls.

*Solution.* The policy is exploiting the learned reward: reward hacking, the reward model's distribution shift on new policy outputs, or a scale or normalization problem. Pause training and inspect high-reward, verifier-failing outputs; compare the reward model's confidence on current outputs with its training distribution; test for length and style shortcuts. Where an exact verifier exists, use it as the primary reward; a smooth proxy is not preferable to a trustworthy exact signal (Chapter 35).

**A6. A verifier reward rises while human-judged quality falls.** A reasoning policy trained against an automated verifier scores much higher on it, but humans find more invalid reasoning.

*Solution.* The policy optimizes the implemented verifier, not the intended property: incomplete tests, exploitable parsers, and unchecked edge cases. Build adversarial and hidden tests independent of the training reward; separate the validity of outcomes from the validity of the process, and do not infer unverified properties from a verified one. If a learned judge contributes to the reward, check its calibration, shift, position and length biases, and susceptibility to adversarial text. Compare pass@large-$`N`$ of the base model with the trained policy to see whether RL concentrated existing strategies or produced new ones that generalize under changed verifiers.

**A7. Probability of a spurious win.** Twenty model variants have identical true performance, and each validation estimate has independent Gaussian noise with standard deviation 0.5 points. You report the best. Is the reported improvement expected to be positive?

*Solution.* Yes. The expected maximum of 20 standard normals is about 1.87, so the reported gain is about $0.5\times1.87=0.93$ points with no real difference (the laboratory measures 0.935). Select on validation data and evaluate the chosen model once on untouched test data, or confirm with new seeds; a test set that feeds back into design becomes another validation set (Problem 61.21).

**A8. A representation objective gains 1.2 linear-probe points, with a different augmentation pipeline and a larger effective batch.** Did the objective cause the gain?

*Solution.* Augmentation, schedule, effective batch size, number of updates, examples seen, and compute are all confounded with the objective; "same epochs" is not the same optimization budget, and "same wall-clock" not the same compute. Build a baseline that matches every non-objective choice, matching the number of negatives or batch structure if the objective needs it, and report seed variance, since 1.2 points may be within it. Then test the claimed mechanism: covariance spectra and effective rank if it claims to prevent dimensional collapse, controlled transformations if it claims invariance, gradient norms and curves if it claims stability. The claim weakens if the gain disappears under matched augmentation and compute, and the mechanism claim weakens if its diagnostic does not move, even if accuracy stays higher.

**A9. A medical classifier is well ranked but badly calibrated at a second hospital.** AUROC is 0.95 at the first hospital and 0.92 at the second, but clinicians find its confidence unreliable.

*Solution.* AUROC measures ranking, not calibration. Check reliability diagrams and proper scores (log loss, Brier score), stratified by subgroup and prevalence. If only the prevalence changed and the class-conditional distributions did not (label shift), Bayes' rule corrects the probabilities: $`p'(y\mid x)\propto p(y\mid x)\thinspace \pi'_y/\pi_y`$, with the prevalence at the new site estimated, for example, by black-box shift estimation (Chapter 57). The laboratory moves a calibrated score from prevalence 0.30 to 0.05: calibration error rises to 0.16, the correction brings it to 0.001, and AUROC is unchanged throughout, because the correction is monotone. If the features or the conditional relation changed (new scanners, protocols, populations), a prior correction is not enough. Fit any calibration map on a separate calibration split, not the test set, and remember that temperature scaling fixes a global logit scale, not class-conditional misspecification.

**A10. A 70B run loses scaling efficiency from 32 to 256 GPUs, with memory not full.**

*Solution.* Decompose step time into forward, backward, optimizer, input pipeline, exposed collectives, pipeline bubbles, and synchronization, using a timeline rather than aggregate utilization. Strong scaling shrinks the work per device, exposing kernel-launch and Python overhead that large matrix multiplications used to hide, and makes collectives larger relative to compute; cross-node topology changes bandwidth and latency; one straggler delays every synchronous collective; 256 workers consume data eight times faster. Check FSDP all-gather and reduce-scatter overlap and prefetch, tensor-parallel collectives, the pipeline bubble fraction of the microbatch schedule, and recomputation from activation checkpointing. Only then choose a remedy: larger microbatches, better overlap or bucket sizes, topology-aware process groups, compilation and fusion, a faster input pipeline, or a different decomposition (Chapters 41 to 43).

## Simulation set B: quantitative reasoning

**B1. A fair game with two stopping boundaries.** Wealth moves by $\pm1$ on fair coin tosses from 0, and you stop at $+10$ or $-5$. What is the probability of stopping at $+10$?

*Solution.* Shift by 5: the walk starts at 5 with absorbing boundaries 0 and 15, and for a fair walk the probability of hitting the upper one first is linear, $5/15=\frac13$ (Problem 61.37). The expected terminal wealth is $\frac13\times10+\frac23\times(-5)=0$, as optional stopping requires for this bounded martingale with a stopping time of finite expectation. The laboratory simulates 0.335.

**B2. Local maxima in a random permutation.** What is the expected number of interior positions whose value exceeds both neighbours?

*Solution.* In any interior triple, each position is equally likely to hold the largest of the three values, so the centre is a local maximum with probability $\frac13$; by linearity, the expectation is $(n-2)/3$, despite the dependence between neighbouring events.

**B3. Two envelopes.** Envelopes hold $X$ and $2X$, and you get one at random. The argument "the other holds $2a$ or $a/2$ with equal probability, so its expectation is $1.25a$ and I should switch" seems to justify switching forever. What is wrong?

*Solution.* The conditional probabilities given the observed amount $a$ need not be $\frac12$; they depend on a prior for $X$, which the argument never specifies. With a proper prior of finite mean, switching cannot gain on average: before opening, the situation is symmetric. The laboratory makes both cases concrete. With $X$ uniform on $\lbrace1,2,4,\dots,1024\rbrace$, switching gains for most observed amounts (for example $+256$ after seeing 1024) but loses 1024 after seeing 2048, which can only be the larger amount, and the expected gain over all observations is exactly zero. With the prior $P(X=2^k)=\frac13(\frac23)^k$, switching gains $a/10$ in expectation for $a=2,4,8,\ldots$. At $a=1$, the envelope must hold the smaller amount and switching gains 1. This favorable conditional gain everywhere is possible because the prior has $\mathbb{E}[X]=\sum_k2^k\frac13(\frac23)^k=\frac13\sum_k(\frac43)^k=\infty$, so the unconditional expectations that the symmetry argument compares do not exist. With finite expected amounts, a strictly positive conditional gain for every possible observation would contradict the zero unconditional gain.

### Condition on the amount in an opened envelope

Suppose $X=10$ with probability $3/4$ and $X=20$ with probability $1/4$. You choose an envelope with equal probability before opening it. If you see 20, that amount can be the larger envelope when $X=10$, with joint probability $(3/4)(1/2)=3/8$. It can also be the smaller envelope when $X=20$, with joint probability $(1/4)(1/2)=1/8$. The total probability of seeing 20 is $4/8$, so the posterior probabilities of those two interpretations are $3/4$ and $1/4$.

Switching in the first case loses 10. Switching in the second gains 20. The expected gain given 20 is $(3/4)(-10)+(1/4)(20)=-2.5$. Seeing 10 identifies the smaller envelope and gives a gain of 10. Seeing 40 identifies the larger envelope and gives a loss of 20. Average over what you might see: $(3/8)(10)+(1/2)(-2.5)+(1/8)(-20)=0$. Symmetry applies before opening the envelope. After opening it, the prior and the observation determine the decision.

```python
from collections import defaultdict
from fractions import Fraction

mass, gain = defaultdict(Fraction), defaultdict(Fraction)
for small, prior in ((10, Fraction(3, 4)), (20, Fraction(1, 4))):
    for opened, other in ((small, 2 * small), (2 * small, small)):
        mass[opened] += prior / 2
        gain[opened] += prior * (other - opened) / 2
assert gain[20] / mass[20] == Fraction(-5, 2)
assert sum(gain.values()) == 0
```

**B4. Correlated assets.** Two assets with variance $\sigma^2$ and correlation $\rho$ are held in equal weights. What is the portfolio variance?

*Solution.* $\mathrm{Var}\big(\frac{R_1+R_2}2\big)=\frac14(2\sigma^2+2\rho\sigma^2)=\frac{\sigma^2}2(1+\rho)$, which tends to 0 as $\rho\to-1$ and equals $\sigma^2$ at $\rho=1$. Diversification comes from covariance (Problem 61.69).

**B5. A coin with a uniform prior.** With prior $\mathrm{Beta}(1,1)$ and 7 heads in 10 tosses, give the posterior, its mean, and the predictive probability of heads.

*Solution.* $\mathrm{Beta}(8,4)$, with mean and predictive probability $8/12=\frac23$, shrunk from the maximum-likelihood estimate 0.7 toward $\frac12$.

**B6. Betting with logarithmic utility.** A bet at even odds wins with probability $p>\frac12$. Which fraction $f$ of wealth maximizes expected log growth?

*Solution.* Wealth is multiplied by $1+f$ or $1-f$, so maximize $g(f)=p\log(1+f)+(1-p)\log(1-f)$. Setting $g'(f)=\frac p{1+f}-\frac{1-p}{1-f}=0$ gives $p(1-f)=(1-p)(1+f)$, so $f^\ast=2p-1$, the Kelly fraction. For $p=0.6$, $f^\ast=0.2$ with growth 0.0201 per bet. Betting too much is worse than betting too little: at $f=0.4$, twice Kelly, the growth rate is already negative ($-0.0024$), although every bet has positive expected value. In the laboratory, after 500 bets the median wealth multiple was 23,600 at $f=0.2$ and $4\times10^{-8}$ at $f=0.5$. Maximizing one-step expected wealth would bet everything and be ruined with probability one; the answer depends on the objective.

**B7. The best ten of 500 signals.** You backtest 500 signals and select the ten with the highest Sharpe ratios; their average looks excellent. Why be sceptical, even if every calculation is correct?

*Solution.* Each estimate is true performance plus noise, and selecting the largest picks positive noise. In the laboratory, 500 signals with zero true mean, each backtested on one year of daily returns, gave a top-ten average annualized Sharpe ratio of 2.4. Correlation among signals reduces the effective number of tests but does not remove the selection effect. Use a held-out period untouched by the search, walk-forward or nested procedures with feature selection inside each fold, realistic costs and turnover, and serially correlated uncertainty (block bootstrap). A small positive expected return may also be useless after costs, capacity, and risk limits.

**B8. Conditional dice.** Two dice; at least one shows a six. What is the probability that the sum is at least 10?

*Solution.* If the information is the event "at least one six", there are 11 equally likely ordered outcomes, and the sum is at least 10 for $(6,4),(6,5),(6,6),(4,6),(5,6)$: $\frac5{11}$. If instead a randomly chosen die was shown to be a six, the other die is uniform and the answer is $\frac36=\frac12$ (the other die must be 4, 5, or 6). Model how the information was generated (Problem 61.13).

**B9. Collisions and occupancy.** With $n$ balls in $m$ bins, what are the expected number of colliding pairs and of occupied bins?

*Solution.* $\binom n2\frac1m$ and $m[1-(1-\frac1m)^n]$, each by one indicator per pair or per bin (Problem 61.29). Choosing the right indicator is the whole problem.

## Simulation set C: product and analytical reasoning

**C1. Interference in a notification experiment.** Users are randomized to receive more notifications, and untreated users who interact with treated friends change their behaviour too. What assumption fails?

*Solution.* The stable unit treatment value assumption: one user's treatment affects another's outcome, so user-level potential outcomes are not isolated. More users do not remove the bias. Randomize clusters (friend groups, regions), model network spillovers, or estimate direct and indirect effects separately (Chapter 4).

**C2. Storage for a photo feature.** Twenty million monthly users; 10% upload 3 photos per day of 1.5 MB on average. Estimate monthly storage growth before replication and deletion.

*Solution.* $20\text{M}\times0.1=2\text{M}$ uploaders, 6M photos a day, 9 TB a day, about 270 TB a month in decimal units. The follow-up questions are whether the 10% are daily uploaders, how many transcoded representations are stored, how long originals are kept, and the replication factor.

**C3. Conversion up, crashes up.** A checkout flow raises conversion from 5.0% to 5.2% and crashes from 0.1% to 0.3%. Ship?

*Solution.* The two numbers do not decide it. Quantify incremental conversions, crash harm, retention, value per conversion, and intervals, and check whether crashes concentrate on a platform. A guardrail turns the decision into a constrained one (ship only if conversion improves and crashes stay below an agreed threshold), and a platform-specific crash may call for a targeted rollout or a fix rather than all or nothing.

**C4. Cache or recompute?** An object takes 50 ms to compute, is requested 100 times a second, changes once a minute, and costs 10 MB cached.

*Solution.* Recomputing costs $100\times0.05=5$ CPU-seconds per second, about five busy cores; caching costs one computation a minute and 10 MB. Cache, unless there are many keys (10 MB per key times cardinality), staleness is unacceptable, or invalidation is unreliable.

**C5. A clickbait-resistant ranking objective.** A feed trained on click-through promotes sensational items that users abandon quickly.

*Solution.* Clicks are a manipulable proxy for the latent objective. Add dwell time, explicit negative feedback, satisfaction, and retention through multi-objective or constrained optimization, evaluate with randomized or counterfactual exposure because logged clicks depend on the previous ranker, and track calibration and subgroup harms (Chapter 54).

**C6. A tail-latency regression.** Median app start-up time is unchanged, but the 99th percentile doubled.

*Solution.* Tails are invisible to medians. Segment by device, OS version, cold or warm start, network, region, account state, and code path; compare traces of the slowest percentile; look for a new blocking I/O, cache miss, migration, lock, or retry loop. Report distributions, not only central values.

**C7. Revenue up, trial starts down.** A paywall variant raises day-1 revenue per install by 8% and lowers trial starts by 12%. The team wants to ship.

*Solution.* Define the objective first: if it is long-term contribution, day-1 revenue is a proxy, and fewer trial starts may mean fewer renewals later, along with refunds, churn, ratings, and support load. Check randomization, sample-ratio mismatch, exposure logging, and cohort maturity; revenue is heavy-tailed and delayed, so use robust summaries and bootstrap intervals that still estimate the business quantity. Decompose revenue per install as $P(\text{purchase})\times\mathbb{E}[\text{revenue}\mid\text{purchase}]$, since a price or mix change can raise the second factor while lowering the first. Pre-specify primary and guardrail metrics rather than telling a story around whichever of many secondary metrics is significant, and when long-term outcomes are immature, wait, use a sequential design, or rely on an intermediate metric only if its link to the long-term target has been validated.

**C8. Offline NDCG up, online satisfaction down.**

*Solution.* Offline labels come from logs generated by the old ranker: exposure is selective and engagement is position-biased. NDCG can improve on logged candidates while diversity or candidate generation worsens, or while a short-term engagement proxy is exploited. Check feature and preprocessing parity between offline and online first, then stratify the online effect by surface, cohort, content type, and traffic source, compare score distributions and calibration, and measure concentration and repetition. Use counterfactual evaluation with known propensities and adequate overlap (importance weights can have high variance), or randomized logging (Chapter 54).

**C9. Forecasting demand under stockouts.** Why is supervised learning on units sold biased when stockouts are common?

*Solution.* Sales are censored, $Y=\min(D,S)$ for demand $D$ and stock $S$, so a model of sales learns that chronically stock-limited products have low demand, the opposite of the truth. Use availability information and a censored-likelihood model: uncensored periods give exact observations and stockout periods give lower bounds. In the laboratory, with Poisson demand of mean 20 and stock 18, 71% of days were censored, the mean of sales was 17.1, and the censored maximum-likelihood estimate was 20.1. Substitution to other products complicates the model, temporal splits are needed to avoid leakage, and the loss should reflect asymmetric costs (lost sales against holding inventory), as in quantile forecasting (Chapter 53).

**C10. Ninety-nine point nine percent accuracy for fraud with prevalence 0.05%.**

*Solution.* Predicting "not fraud" always scores 99.95% and beats the classifier. Evaluate precision, recall, PR-AUC, cost-weighted utility, calibration at the operating threshold, drift, and adversarial adaptation, starting from the base rate (Chapter 11).

## Simulation set D: mixed problems

**D1. A twofold speedup from a component that took 20% of the time.** A new data loader doubles training speed although profiling attributed only 20% of step time to data loading. Explain without assuming the profiler was wrong.

*Solution.* By Amdahl's law, removing 20% of serial time can give at most a 1.25-fold speedup, so the old loader must have cost more than the profile attributed to it. When the input queue is empty, GPU kernels simply do not run; the stall can appear as idle time or be charged to other operations, not as "data loader time". The old loader may also have blocked overlap between compute and communication, used unpinned memory, or produced different batch shapes. Reprofile the end-to-end timeline with GPU utilization; Amdahl's law applies only when the decomposition captures the exposed serial time.

**D2. Redundant requests.** Server A succeeds with probability 0.9 and B with 0.8. Sending to both and taking the first success costs twice the compute. What is the success probability with independent failures, and with a shared dependency?

*Solution.* Independent: $1-0.1\times0.2=0.98$. Suppose instead a shared dependency is down 5% of the time, failing both, and the marginal success rates stay 0.9 and 0.8, so that when the dependency is up the servers succeed with $0.9/0.95$ and $0.8/0.95$. Then duplication succeeds with probability $0.95\times(1-0.053\times0.158)=0.942$, much closer to A alone (0.9) than the independence answer suggests. With every failure caused by the shared outage, duplication would add nothing. Reliability needs a model of failure domains.

**D3. Adjacent coin flips.** A move flips two adjacent coins in a row of $n$. Which configurations can reach which?

*Solution.* Over $`\mathbb{F}_2`$, a move adds $e_i+e_{i+1}$, which changes the number of heads by $-2$, 0, or $+2$, so parity is invariant. It is also sufficient: the $n-1$ vectors $e_i+e_{i+1}$ are linearly independent and lie in the $(n-1)$-dimensional even-weight subspace, so they span it, and any even-parity difference is reachable. Two configurations communicate exactly when their head counts have the same parity; the laboratory finds that all 32 even-parity configurations of six coins, and no others, are reachable from all tails.

**D4. Stopping when significant.** An A/B test planned for two weeks was checked hourly and stopped on day four when $p<0.05$. Is the p-value valid?

*Solution.* No. Under the null, repeated looks give many chances to cross the threshold. In the laboratory, an A/A test checked at 96 equally spaced times and stopped at the first $p<0.05$ declared a difference in 37% of simulated experiments, not 5%. Fewer samples do not make the test conservative when stopping depends on the statistic. Use a fixed horizon, a group-sequential design with alpha spending, always-valid confidence sequences or e-processes, or a Bayesian decision rule with an explicit prior and utility. Design the sample size around the minimum practically meaningful effect; a significant tiny effect at enormous $n$ can be irrelevant, and an underpowered null does not show equivalence.

**D5. An association vanishes after conditioning.** Feature $X$ correlates with outcome $Y$, but not after conditioning on $Z$. Was $Z$ a confounder?

*Solution.* Not necessarily. If $Z$ is a common cause, conditioning removes confounding; if $Z$ is a mediator on $X\to Z\to Y$, conditioning removes part of the causal effect and estimates a direct effect; if $Z$ is a collider, conditioning creates association rather than removing it. State the estimand, draw the graph, and choose the adjustment set from it (Chapter 4).

## Integrated technical interviews with complete solutions

Use 35–45 minutes for one technical drill, including the changed assumption. A correct answer should make the objective explicit, derive the relevant operation, implement or specify it precisely, and show a check that could fail. These drills complement the 557 numbered hard questions, the earlier simulation sets, and the chapter exercises. They are not an additional set of purported employer questions.

### E1. Implement a response-only language-model loss

**Prompt.** Logits have shape $(B,T,V)$, tokens have shape $(B,T)$, and a Boolean mask marks response target positions. Implement the mean response-token negative log-likelihood. Padding and prompt positions must contribute no loss. Explain what changes under unequal microbatch and rank token counts.

*Worked solution.* In a causal decoder, the logits at position $t$ predict token $t+1$. Pair `logits[:, :-1]` with `tokens[:, 1:]`, and use `response_mask[:, 1:]` because the mask labels targets, not predictor positions. Compute stable log-softmax over vocabulary, gather the shifted target's log probability, multiply by the shifted mask, and return both the negative sum and the valid count. Accumulate sums and counts before dividing. Keep EOS if it is a supervised response token; omitting it changes the learned stopping distribution. The prompt is still a differentiable conditioning input even though its tokens have no direct prediction loss.

A batch with no valid targets has no defined mean loss. Handle it explicitly rather than dividing by zero or silently applying an optimizer step with momentum. Across $d$ DDP ranks, if the global valid count is $N$, each rank backpropagates $d$ times its local summed loss divided by $N$; DDP's gradient average then gives the global token mean. Averaging local means weights short responses too much. The code below supplies a reference implementation and checks the shifted-mask convention against cross-entropy and autograd. A separate finite-difference or independent reference should verify any hand-written backward.

*Changed assumption.* Examples are packed into one row. Masking losses does not isolate attention. Use document-aware attention boundaries and matching position conventions, or accept cross-example context as part of the defined objective. A unit test should modify the preceding packed document and require the following document's logits to remain unchanged when isolation is intended. Prompt masking alone cannot satisfy that test. Related derivations are in Chapters 18, 35, 40, and 43.

### E2. Diagnose an apparently successful contrastive run

**Prompt.** Four ranks compute a mean InfoNCE loss for their local anchors, gathering candidate embeddings from all ranks. Forward loss matches a single-process run, but downstream quality worsens. An engineer replaces the gather with a detached collective to save memory. Is the change correct?

*Worked solution.* The scalar loss can match while the encoder gradient differs. For candidate $v_j$, its derivative contains contributions from every anchor: a sum of $(p_{ij}-\mathbf1[i=j])u_i$ over all $i$, scaled by global batch and temperature. A local-anchor loss with detached remote candidates still has their logits in the softmax, so remote negatives affect the anchor derivative. What disappears is the candidate encoder's derivative from anchors on other ranks. Symmetric losses elsewhere do not restore that omitted path. Use differentiable gathering with a backward reduction into the candidate owner, and account for DDP's averaging once.

The decisive check compares parameter gradients with a single-process global-batch reference on the same tensors and loss normalization, first in double precision with dropout disabled. Then compare one optimizer update. A forward-loss comparison alone is too weak. If memory is the concern, compute the score softmax in blocks with stable log-sum-exp and recomputation, or shard candidates with the corresponding distributed reductions. A detached tensor is not merely a different memory schedule.

*Changed assumption.* Negatives are filtered to exclude likely same-class examples. This can help the representation, but changes the negative-sampling law used by the standard InfoNCE mutual-information bound. Semantic false negatives from independent marginal draws do not themselves invalidate that bound; filtering based on the anchor does require a new argument. Derive and test the actual training loss rather than claiming both an unchanged objective and a sampling improvement. Chapter 25 provides the full proof and gradient experiment.

### E3. A preference loss improves while generated answers deteriorate

**Prompt.** DPO pair accuracy reaches 100%, chosen sequence likelihood decreases, and held-out generation quality regresses. Would replacing DPO by IPO prove that the policy stays close to the reference?

*Worked solution.* DPO optimizes a difference of log probability ratios. Increasing that difference can lower both chosen and rejected likelihoods, lowering the rejected more, while moving mass outside the observed pair. With shared parameters, even the first-order chosen-likelihood change depends on the inner product between chosen and rejected score gradients; it is not constrained to be positive. Inspect chosen and rejected likelihoods separately, generation on untouched prompts, response length, reference support, and whether truncation or templates created an artificial preference.

IPO has a finite optimum for an observed pair's margin, which addresses the divergent-margin behaviour of separable logistic fitting. It is not a full-distribution KL bound. Hold the ratio within two compared responses fixed and shift almost all probability to a third, rarely supported response: the observed margin is unchanged while KL can grow very large. Chapter 36 constructs this counterexample numerically. Possible interventions include better/on-policy pairs, early stopping on independent evaluations, an explicitly justified regularizer, or a chosen-response likelihood term. Each changes the experiment; compare them at a stated data and compute budget.

*Changed assumption.* Adding a per-step process reward improves training reward. A sum of positive step scores encourages longer answers. Potential differences telescope, but invariant shaping in an episodic task also needs the terminal potential condition. Otherwise a response-dependent terminal potential changes the final objective. Test both successful short and verbose solutions and an adversarial trajectory; do not use the optimized reward as the sole quality metric. Chapters 35–36 derive the relevant estimators and boundary conditions.

### E4. What does a zero-failure safety evaluation establish?

**Prompt.** A model has zero failures in 500 independent Bernoulli trials from a fixed evaluation distribution. A colleague says the failure probability is zero. Derive a one-sided 95% upper confidence bound and explain what an adaptive red-team search changes.

*Worked solution.* If the failure probability is $p$, the probability of zero failures in $n$ trials is $(1-p)^n$. Inverting the event at level $\alpha$ gives $p_U=1-\alpha^{1/n}$. For $n=500$ and $\alpha=0.05$, $p_U=0.005974$, about 0.60%. The approximation $-\log(0.05)/n\approx3/n$ explains the rule of three. Zero observed failures is compatible with nonzero risk. The interval describes the specified distribution and independence model, not all possible inputs or all future deployments.

If prompts are repeated variations of one template, 500 is not necessarily the number of independent units. If a researcher adaptively chooses prompts, a successful exploit is evidence of a failure mode, but its frequency in that search is not an unbiased production failure rate. Maintain distinct discovery and fixed confirmation sets, specify the deployment population, and test known failure classes as stress tests rather than hiding them in an average. Use a cluster-aware design when prompts share sources or tasks.

*Changed assumption.* Every tested attack fails because the model refuses every input. Safety evidence alone is incomplete: evaluate helpfulness on benign matched tasks and report false refusals. If a patch blocks the known exploit, test paraphrases, unrelated safe tasks, and the actual mechanism of the intervention. For tool-using systems, evaluate authorization boundaries and tool outcomes, not only harmless-looking text. Chapters 37, 57, 59, and 62 supply the evaluation and causal reasoning; no specific employer's evaluation policy is assumed here.

### E5. Design a rollout and training pipeline without hiding lag

**Prompt.** Rollout workers produce 100,000 tokens/s. One learner update consumes 200,000 tokens and takes four seconds. An engineer proposes a larger queue so the workers never wait. What is the steady-state problem, and what must each trajectory record?

*Worked solution.* The learner consumes 50,000 tokens/s, half the rollout rate. An unbounded queue grows by 50,000 tokens/s, reaching three million tokens after one minute from empty, before other constraints. A queue can absorb bursts; it cannot repair a permanent rate mismatch. Either reduce rollout production, add learner capacity, change the update cost, or discard/select data under an explicitly stated distribution. Backpressure also limits the policy age of the queue.

A trajectory should record prompt and response tokens, masks and termination/truncation, policy/version and sampling settings, behaviour log probabilities under the distribution actually sampled, reward components and verifier version, and any value/bootstrap information required by the estimator. Recomputing a behaviour denominator after weights change destroys its meaning. A likelihood ratio only corrects the distributions it actually compares; clipping, finite samples, selection, and missing support remain limitations. Discarding old data may change prompt mixture and length distribution and should be monitored.

*Changed assumption.* Some rollouts use top-$`p`$ truncation. If the target policy assigns mass to actions that the behaviour distribution never samples, finite importance weighting cannot recover expectations over that missing support. Removing the truncation in numerator calculations does not fix the zero probability in the denominator. Either define a compatible surrogate on the sampled support or change the rollout protocol; check the initial ratios before any update. Chapters 29–30 and 35–36 develop the statistics; Chapters 43–44 provide the capacity and versioning contracts.

### E6. Fit a long-context inference service on paper

**Prompt.** A model's KV cache uses 327,680 bytes per token. A serving group has 40 GiB left for KV state. Requests use 8,192 tokens including generated context. How many independent sequences fit before block/metadata overhead, and what changes if the prompt doubles but output stays fixed?

*Worked solution.* Divide bytes by bytes per token: $40\cdot2^{30}/327680=131072$ cached tokens, hence sixteen sequences of length 8,192. This is a physical-memory ceiling under the stated format, not a throughput prediction. Reserve workspace, scales and block tables, account for KV replication across parallel ranks, and track per-request growth. With prompt length $P$ and retained response length $R$, concurrency is bounded by $M_{\mathrm{KV}}/[c(P+R)]$. Doubling only $P$ changes the denominator to $2P+R$, so concurrency does not necessarily halve.

With prefix sharing, physical token blocks can be shared until divergence, but response blocks remain per sequence. With longer histories, each decode also reads more KV bytes; adding concurrency can raise iteration time and violate TPOT. Use the cache-aware roofline of Chapter 44 and benchmark the actual length mix under offered load. Chunked prefill must use an offset causal mask with keys allowed through absolute query position; an ordinary triangular mask is wrong when history already exists.

*Changed assumption.* The service passes a median-latency target but fails p99. Segment queueing, prompt length, cache misses, preemption, handoff, and decoding. A closed-loop client that waits for each completion suppresses offered load during stalls; it can conceal overload. Use open-loop arrival traces and report goodput plus rejection and timeout rates. Increasing batch capacity may raise tokens/s while harming individual latency; the objective must state both.

### E7. Choose a classifier threshold from costs and a capacity limit

**Prompt.** A fraud score is calibrated on the deployment population. A missed fraud costs 100 units and investigating an alert costs 1 unit even when it finds fraud. Derive the threshold. Then impose capacity for only 100 investigations per day and explain what distribution shift breaks.

*Worked solution.* At posterior fraud probability $p$, not investigating has expected cost $100p$. Investigating costs 1 under the assumption it resolves the case with no remaining missed-fraud loss. Investigate when $p>0.01$, with indifference at equality. If investigating fraud also has a residual loss, or false accusations have a separate cost, derive the two action costs again; a memorized ratio is unsafe. Calibration and the action-outcome model are required, not just ranking accuracy.

A capacity limit turns this into a constrained allocation: investigate the highest positive expected benefits, $100p-1$, up to capacity; do not fill slots with negative-benefit alerts just because capacity exists. With heterogeneous costs or review effort, rank by the appropriate constrained optimization rather than score alone. Under label-prior shift with class-conditional features unchanged, update posterior odds by the new-to-old prior-odds ratio. If class-conditionals or labels shift, that correction is not justified.

For old prevalence 0.10, new prevalence 0.01, and old posterior 0.5, the new odds are $1\times(0.01/0.99)/(0.10/0.90)=1/11$, giving posterior $1/12=0.0833$. The sample remains high risk under the cost rule, but an old posterior of 0.05 becomes about 0.00476 and falls below threshold. Check delayed labels, investigator selection, and group errors before trusting measured calibration. Chapters 4, 7, 11, and 57 supply the estimators and validation design.

### E8. Combine correlated signals and separate tuning from confirmation

**Prompt.** Average $m$ zero-mean signals with equal variance $\sigma^2$ and pairwise correlation $\rho$. Derive the variance and an effective independent count. What happens when signals were selected by the same backtest?

*Worked solution.* Expand the variance of $m^{-1}\sum_iX_i$: the diagonal contributes $m\sigma^2$ and the off-diagonal $m(m-1)\rho\sigma^2$, divided by $m^2$. Thus variance is $\sigma^2[1+(m-1)\rho]/m$. Equating it to $\sigma^2/m_{\mathrm{eff}}$ gives $m_{\mathrm{eff}}=m/[1+(m-1)\rho]$. With $m=20$ and $\rho=0.2$, that is about 4.17, not 20. Equicorrelation is possible only when $-1/(m-1)\le\rho\le1$; a negative variance signals an invalid covariance model.

The formula is for a specified collection of signals with the stated covariance, not for the best collection found after many noisy searches. Selecting signals on the same returns biases their estimated means upward and can distort estimated covariance. Use temporally valid discovery, tuning, and untouched confirmation; purge overlapping labels when horizons overlap, include transaction/turnover costs where applicable, and distinguish algorithm instability from sampling uncertainty. Walk-forward evaluation is only as honest as its tuning and feature-construction boundaries.

*Changed assumption.* Correlation increases after deployment. Diversification benefit falls precisely when needed. Stress the covariance and common-factor exposure rather than extrapolating one in-sample average correlation; shrink unstable covariance estimates and assess sensitivity to the shrinkage strength. This is quantitative/statistical practice, not investment advice. Chapters 1, 4, 31, 53, 55, and 61 provide the relevant mathematics.

### E9. Defend a research result under a fixed budget

**Prompt.** A new attention block improves accuracy by one point, uses 20% more parameters, and was tuned with ten times the baseline's search budget. You can afford six further runs. Give a decisive plan and explain what conclusion remains possible if it loses.

*Worked solution.* First state whether the claim is higher attainable accuracy, better sample efficiency, or lower cost. For a mechanism claim, preserve data and evaluation and define what the block should change beyond capacity. Use a parameter- or compute-matched baseline and a fair tuning allocation; one pair of controlled pilot runs can identify gross implementation or optimization mismatches. Use remaining runs for preselected paired replications of the most discriminating comparison rather than six opportunistic variants. Six runs cannot support a broad assertion over every dataset and scale, so report the uncertainty and scope.

A reasonable plan is two pilot/control runs and two paired comparisons of baseline versus new block on fresh seeds, with the control recipe fixed before those comparisons. This is an illustrative allocation, not a universal optimum. If a large known seed variance makes that design underpowered, narrow the claim, reuse reliable prior variance information, or save the budget for a more informative scale. Do not interpret a nonsignificant difference as equivalence. Report held-out performance, compute and tuning cost, and the preselected mechanism diagnostic together.

If the block loses to a matched baseline, the result can still identify when extra capacity helps, expose an optimization instability, or rule out a claimed mechanism. State what changed your belief. A scientific contribution can be a boundary or failure analysis; renaming an uncontrolled gain is not one. Chapter 62 contains sixty additional critique cases and full proposal examples.

### E10. Explain a technical failure and disagreement truthfully

**Prompt.** A collaborator wanted to launch a large run after one promising seed. You argued for a small controlled check, which revealed a data leak. Give a project-discussion answer and answer the follow-up: what if your check delayed a launch that would have succeeded?

*Worked solution.* This is a fictional example structure, not an experience to claim as your own. A complete answer identifies the goal and constraint, the specific evidence available at the time, your actual contribution, how disagreement was handled, the test and its cost, and the observed result. For example: the proposed mechanism predicted improvement on unseen entities; a split by entity with preprocessing fitted only on training data was the cheapest discriminating test. The leak hypothesis predicted collapse of the gain under that split, while a robust representation gain predicted persistence. Explain how you agreed on that decision rule and recorded the result, then how you repaired the pipeline and communicated the scope of the earlier evidence.

Do not invent savings, take sole credit for a team discovery, or say the check proved every future experiment correct. In your own answer, use only results you can explain and distinguish measured impact from a counterfactual estimate. If the check delayed a successful launch, compare its ex-ante information value and cost with the decision stakes. A decision can be reasonable under uncertainty and still have an unlucky realized outcome; hindsight alone is not the evaluation criterion.

*Changed assumption.* You were responsible for the leak. Describe the detection, containment, correction, independent verification, and process change with the same precision. Explain which conclusion was withdrawn and which evidence remains usable. The practice goal is clear technical ownership and collaboration under uncertainty, not a polished story that erases failure.

### Executable checks for the integrated drills

```python
# Checks for E1 and numerical components of E4-E8; qualitative answers need reasoning.
import numpy as np
import torch
import torch.nn.functional as F

def response_loss_sum(logits, tokens, target_mask):
    # The caller aggregates returned sums/counts before defining a global mean.
    selected_logp = F.log_softmax(logits[:, :-1], -1).gather(
        -1, tokens[:, 1:, None]).squeeze(-1)
    valid = target_mask[:, 1:]
    return -(selected_logp * valid).sum(), valid.sum()

torch.manual_seed(630)
logits_e = torch.randn(2, 6, 9, dtype=torch.float64, requires_grad=True)
tokens_e = torch.randint(9, (2, 6))
mask_e = torch.tensor([[False, False, True, True, True, False],
                       [False, False, False, False, True, False]])
sum_e, count_e = response_loss_sum(logits_e, tokens_e, mask_e)
labels_e = tokens_e[:, 1:].clone(); labels_e[~mask_e[:, 1:]] = -100
reference_e = F.cross_entropy(logits_e[:, :-1].reshape(-1, 9), labels_e.reshape(-1), reduction='sum')
assert count_e.item() == 4 and torch.allclose(sum_e, reference_e)
g_e, = torch.autograd.grad(sum_e/count_e, logits_e)
gref_e, = torch.autograd.grad(reference_e/4, logits_e)
assert torch.allclose(g_e, gref_e)
assert torch.equal(g_e[:, -1], torch.zeros_like(g_e[:, -1]))
assert response_loss_sum(logits_e, tokens_e, torch.zeros_like(mask_e))[1].item() == 0
print('E1: target shift, masks, count, and gradients agree')
upper_e = 1 - 0.05**(1/500)
assert abs((1-upper_e)**500-0.05) < 1e-12
print(f'E4: zero of 500, one-sided 95% upper bound {upper_e:.6f}')
production_e, consumption_e = 100000, 200000/4
assert (production_e-consumption_e)*60 == 3000000
print('E5: excess queued tokens after 60 s:', int((production_e-consumption_e)*60))
assert (40*2**30)//327680//8192 == 16
print('E6: ideal 8192-token cache capacity: 16 sequences')
def prior_shift_e(posterior, old_prior, new_prior):
    odds = posterior/(1-posterior) * (new_prior/(1-new_prior))/(old_prior/(1-old_prior))
    return odds/(1+odds)
assert np.isclose(prior_shift_e(.5,.1,.01),1/12)
print('E7: shifted posteriors:', prior_shift_e(.5,.1,.01), prior_shift_e(.05,.1,.01))
m_e, rho_e = 20, .2
cov_e = np.full((m_e,m_e), rho_e); np.fill_diagonal(cov_e,1.)
variance_e = np.ones(m_e) @ cov_e @ np.ones(m_e) / m_e**2
assert np.isclose(variance_e,(1+(m_e-1)*rho_e)/m_e)
assert np.linalg.eigvalsh(cov_e).min() > 0
print(f'E8: variance {variance_e:.3f}, effective count {1/variance_e:.3f}')
```

### A practical readiness check

Have another person choose unfamiliar variants and withhold the solutions. For every target role, complete a derivation, a runnable coding/debugging task, a model or system design, and a project/research defence. Mark whether you stated assumptions, finished the central result, checked an edge case, handled a changed assumption, and explained the trade-off. A useful personal target is to repeat that performance across several unseen sessions without hints; it is a study criterion, not a validated hiring cutoff.

If you recognize a solution but cannot reconstruct it, return to its main-text derivation. If code works only on one example, extend the adversarial and boundary cases. If a research answer lists ten ablations without identifying their different predictions, work Chapter 62 again. If a design has no memory, bandwidth, statistical, or operational budget, work Chapters 41–44 and the relevant domain chapter. For specialized roles, add a recent team-relevant paper or system and take it through the same chain. The book supplies a broad curriculum and substantial solved practice; successful performance still depends on demonstrated skill and the specific role.

## Additional engineering and research rounds

Use the following as 45-minute practice rounds with a partner. Spend the first five minutes specifying contracts, twenty on the central solution, ten on a changed assumption and ten on tests or an experimental decision. These timings are editorial practice choices.

**Data round: a recommendation model improves after joining purchase history.** Require one row per impression with only information available then, a mature seven-day label and a split by deployment time. A worked solution first checks impression-key uniqueness, preaggregates purchases, joins feature occurrence and availability cutoffs, and excludes immature negatives. It compares the original and repaired table on exactly the same frozen test impressions. Add a purchase correction arriving tomorrow: Chapter 65's revision rule must exclude it from yesterday's prediction. Add randomized exposure: aggregate outcomes at the assignment unit and retain non-exposed assigned users in an intention-to-treat analysis. Tests include duplicate transactions with equal values, missing history and a boundary timestamp. A higher metric on an altered denominator is not a successful solution.

**Service round: a retrieval endpoint exhausts memory during a dependency outage.** The worked design bounds admission, queue capacity, worker concurrency and upstream connections; propagates the end-to-end deadline; and uses a shared retry budget with backoff and overload shedding. It traces queue wait separately from retrieval and GPU time. A semaphore around the network call alone does not bound a million already-created tasks. Add an uncertain write to the dependency: preserve one idempotency key and return the original committed result, with the database boundary made explicit. Add caller cancellation while the queue is full: cancel and await every child task, and account separately for remote work that cancellation cannot undo. Chapter 66 implements and tests the local worker lifecycle; Chapter 65 tests the effect record.

**Research round: an oversight monitor reports a large improvement after threshold tuning.** The worked solution separates development from confirmation, measures defect prevalence by a random audit stream as well as targeted review, and compares risk and usefulness at matched review cost. Use positive known audit probabilities and the appropriate weighted estimator, with uncertainty matching the sampling unit. Add a monitor blind spot: never-audited cases cannot be certified by flagged-only labels. Add five agent attempts instead of one: count the policy's entire compute budget and cluster repeated runs by task. Finish with a falsifiable next experiment rather than a claim of universal safety. Chapter 67 derives and checks the noisy-label, audit, paired-test and causal-probe examples needed for these follow-ups.

## How to practise

Do not memorize these solutions. Re-solve each problem after changing one assumption: the base rate in a Bayes problem, the move set in a game, the bottleneck in a systems estimate, the protocol of an observation, the stopping rule of an experiment. For a research diagnosis, invent a new hypothesis and ask which measurement separates it from the old ones. Surviving such perturbations is a better measure of readiness than recognizing a problem's surface. The book is broader than any single interview: build the first-principles core in mathematics, probability, statistics, classical machine learning, optimization, and neural networks; then specialize toward the role while keeping weekly mixed drills in coding and reasoning. The final standard is reconstruction: if a formula is forgotten, derive it; if an API changes, recover the underlying operation; if the story around a puzzle changes, rebuild the sample space; if an experiment surprises you, design the next measurement.

## Laboratory

The laboratory recomputes every numerical answer of the four sets, simulating procedures and enumerating exact answers. It runs in about two seconds.

```python
import numpy as np, math, itertools
from fractions import Fraction as Fr
from scipy import stats
rng = np.random.default_rng(0)

# 1. Stopping at +10 or -5 in a fair coin game.
hits = []
for _ in range(20000):
    w = 0
    while -5 < w < 10: w += 1 if rng.random() < 0.5 else -1
    hits.append(w == 10)
print(f"fair walk, stop at +10 or -5: P(+10) simulated {np.mean(hits):.4f}, exact 1/3; mean terminal wealth {10 * np.mean(hits) - 5 * (1 - np.mean(hits)):+.3f}")

# 2. Interior local maxima of a random permutation.
n = 12; P = np.array([rng.permutation(n) for _ in range(100000)])
lm = ((P[:, 1:-1] > P[:, :-2]) & (P[:, 1:-1] > P[:, 2:])).sum(1)
print(f"interior local maxima, n = {n}: simulated {lm.mean():.4f}, (n - 2)/3 = {(n - 2) / 3:.4f}")

# 3. Two envelopes. (a) Prior P(X = 2^k) = (1/3)(2/3)^k: switching looks favourable for every observed amount, but E[X] is infinite.
def switch_gain(prior, a):                                    # expected gain from switching after seeing amount a (amounts 2^k)
    k = int(round(math.log2(a))); p_small = prior(k) * 0.5; p_large = prior(k - 1) * 0.5 if k >= 1 else 0.0
    return (p_small * a - p_large * a / 2) / (p_small + p_large)   # if a is the small amount the other is 2a: gain +a; if large: gain -a/2
geo = lambda k: (1 / 3) * (2 / 3) ** k if k >= 0 else 0.0
print("geometric prior, gain from switching after seeing 1, 2, 4, 64:", [round(switch_gain(geo, a), 3) for a in (1, 2, 4, 64)],
      f"| partial sums of E[X]: {[round(sum(2 ** k * geo(k) for k in range(K)), 1) for K in (10, 20, 40)]}")
unif = lambda k: 1 / 11 if 0 <= k <= 10 else 0.0               # (b) a proper prior with finite mean: X uniform on 1, 2, ..., 1024
gains = {a: switch_gain(unif, a) for a in [2 ** k for k in range(12)]}
p_obs = {a: 0.5 * unif(int(math.log2(a))) + 0.5 * unif(int(math.log2(a)) - 1) for a in gains}
print("uniform prior on {1,...,1024}: gain at a = 1, 2, 1024, 2048:", [round(gains[a], 3) for a in (1, 2, 1024, 2048)],
      f"| expected gain over all observations {sum(p_obs[a] * gains[a] for a in gains):+.2e}")

# 4. Beta-Bernoulli and Kelly.
print(f"Beta(1,1) after 7 heads, 3 tails: posterior Beta(8, 4), mean and predictive {Fr(8, 12)}")
p = 0.6; fs = np.linspace(0, 0.6, 61); g = p * np.log1p(fs) + (1 - p) * np.log1p(-fs)
print(f"Kelly, p = 0.6: best fraction on a grid {fs[g.argmax()]:.2f} (2p - 1 = {2 * p - 1:.2f}), growth {g.max():.4f} per bet; at f = 0.4 growth {g[40]:.4f}, at 0.6 {g[60]:.4f}")
paths = np.exp(np.cumsum(np.where(rng.random((2000, 500)) < p, np.log1p(0.2), np.log1p(-0.2)), 1))[:, -1]
paths_hi = np.exp(np.cumsum(np.where(rng.random((2000, 500)) < p, np.log1p(0.5), np.log1p(-0.5)), 1))[:, -1]
print(f"500 bets: median wealth multiple at f = 0.2 {np.median(paths):.3g}, at f = 0.5 {np.median(paths_hi):.3g}")

# 5. Estimates and reliability.
print(f"photo storage: {20e6 * 0.1 * 3 * 1.5e6 * 30 / 1e12:.0f} TB per month; recompute load {100 * 0.050:.0f} CPU-seconds per second")
print(f"fraud prevalence 0.05%: all-negative classifier accuracy {1 - 0.0005:.4f}")
q_shared = 0.05                                               # a shared dependency is down 5% of the time, failing both; otherwise independent
pA, pB = 0.9, 0.8; pA_c, pB_c = pA / (1 - q_shared), pB / (1 - q_shared)   # success rates when the dependency is up, same marginals
indep = 1 - (1 - pA) * (1 - pB); shared = (1 - q_shared) * (1 - (1 - pA_c) * (1 - pB_c))
print(f"duplicated request: independent failures {indep:.3f}; with a shared dependency down 5% of the time {shared:.3f} (A alone {pA})")

# 6. Conditional dice: sum >= 10 given at least one six.
dice = list(itertools.product(range(1, 7), repeat=2)); cond = [d for d in dice if 6 in d]
print("P(sum >= 10 | at least one six) =", Fr(sum(sum(d) >= 10 for d in cond), len(cond)))

# 7. Adjacent-pair coin flips: reachable configurations from all tails, n = 6.
n = 6; start = (0,) * n; seen = {start}; frontier = [start]
while frontier:
    s = frontier.pop()
    for i in range(n - 1):
        t = list(s); t[i] ^= 1; t[i + 1] ^= 1; t = tuple(t)
        if t not in seen: seen.add(t); frontier.append(t)
print(f"adjacent flips, n = 6: {len(seen)} of {2 ** n} configurations reachable from all tails, all with even parity: {all(sum(c) % 2 == 0 for c in seen)}")

# 8. Winner's curse among 20 equal variants, and the best 10 of 500 null signals.
emax = np.mean(np.max(rng.normal(0, 0.5, (100000, 20)), 1))
print(f"best of 20 equal variants with noise sd 0.5: expected reported gain {emax:.3f} points")
T = 252; sharpe = []
for _ in range(200):
    r = rng.normal(0, 0.01, (500, T)); s = r.mean(1) / r.std(1) * math.sqrt(252); sharpe.append(np.sort(s)[-10:].mean())
print(f"500 null signals, one year of daily returns: mean annualized Sharpe of the top 10 by backtest {np.mean(sharpe):.2f} (true 0)")

# 9. Peeking: an A/A test checked 96 times, stopping at the first p < 0.05.
fp = 0; n_sims = 2000; looks = np.linspace(100, 9600, 96).astype(int)
for _ in range(n_sims):
    a = rng.normal(size=9600); b = rng.normal(size=9600); ca, cb = np.cumsum(a), np.cumsum(b)
    z = (ca[looks - 1] - cb[looks - 1]) / np.sqrt(2 * looks)
    fp += np.any(2 * stats.norm.sf(np.abs(z)) < 0.05)
print(f"A/A test with 96 looks: false-positive rate {fp / n_sims:.3f} (nominal 0.05)")

# 10. Prior shift: a calibrated classifier moved to a hospital with a different prevalence, corrected by Bayes' rule.
def sample(prev, N):
    yv = rng.random(N) < prev; xv = rng.normal(np.where(yv, 1.5, 0.0), 1.0); return xv, yv
def posterior(xv, prev): l1, l0 = stats.norm.pdf(xv, 1.5), stats.norm.pdf(xv, 0); return prev * l1 / (prev * l1 + (1 - prev) * l0)
xt, yt = sample(0.05, 200000); s_old = posterior(xt, 0.30)        # score built for prevalence 0.30, applied where it is 0.05
s_new = s_old * 0.05 / 0.30 / (s_old * 0.05 / 0.30 + (1 - s_old) * 0.95 / 0.70)   # p' proportional to p * pi'/pi
def ece(s, yv, bins=10):
    b = np.minimum((s * bins).astype(int), bins - 1); return sum(abs(s[b == k].mean() - yv[b == k].mean()) * (b == k).mean() for k in range(bins) if (b == k).any())
print(f"prior shift 0.30 -> 0.05: calibration error before correction {ece(s_old, yt):.4f}, after {ece(s_new, yt):.4f}; AUROC unchanged: "
      f"{stats.mannwhitneyu(s_old[yt], s_old[~yt]).statistic / (yt.sum() * (~yt).sum()):.4f} vs {stats.mannwhitneyu(s_new[yt], s_new[~yt]).statistic / (yt.sum() * (~yt).sum()):.4f}")

# 11. Censored demand: training on sales = min(demand, stock) underestimates demand; a censored likelihood recovers it.
lam, stock = 20.0, 18; D = rng.poisson(lam, 5000); S = np.minimum(D, stock); cens = D >= stock
from scipy.optimize import minimize_scalar
def nll(l): return -(stats.poisson.logpmf(S[~cens], l).sum() + cens.sum() * stats.poisson.logsf(stock - 1, l))
print(f"Poisson demand 20 with stock 18 ({cens.mean():.0%} of days censored): mean sales {S.mean():.2f}, censored MLE {minimize_scalar(nll, bounds=(1, 60), method='bounded').x:.2f}")
```

**Measured results.** The fair walk stopped at $+10$ in 33.5% of 20,000 runs (exact $\frac13$). Twelve-element permutations had 3.335 interior local maxima on average (exact $\frac{10}3$). For two envelopes with $X$ uniform on $\lbrace1,\dots,1024\rbrace$ (powers of two), switching gained $+1$, $+0.5$, and $+256$ after seeing 1, 2, and 1024, lost 1024 after seeing 2048, and gained exactly 0 on average; with the geometric prior, it gained 1 after seeing 1 and $a/10$ at larger possible amounts (0.2, 0.4, 6.4 after seeing 2, 4, 64), while partial sums of $\mathbb{E}[X]$ diverged (16.8, 314, and 99,436 after 10, 20, and 40 terms). Kelly betting at $p=0.6$ was optimal at $f=0.20$ with growth 0.0201 per bet, negative at $f=0.4$ ($-0.0024$) and $f=0.6$ ($-0.0845$); after 500 bets the median wealth multiple was $2.4\times10^4$ at $f=0.2$ and $4.2\times10^{-8}$ at $f=0.5$. The photo estimate was 270 TB per month and the recomputation load 5 CPU-seconds per second. Duplicated requests succeeded with probability 0.980 under independence and 0.942 with a shared dependency that is down 5% of the time. The conditional dice probability was $\frac5{11}$. Adjacent flips reached exactly the 32 even-parity configurations of six coins. The best of 20 equal variants with noise of 0.5 points reported a spurious gain of 0.935 points on average, and the top ten of 500 null signals had an average annualized Sharpe ratio of 2.41. An A/A test checked 96 times had a false-positive rate of 0.369. Moving a calibrated score from prevalence 0.30 to 0.05 raised its calibration error from near zero to 0.162; the Bayes prior correction reduced it to 0.0009, and AUROC stayed 0.856. With Poisson demand of mean 20 and stock 18, the mean of observed sales was 17.09 and the censored maximum-likelihood estimate 20.09.

## Fundamentals and follow-up

### Research interviews and paired evidence

**Fundamentals.** A model's accuracy is 68% on 100 prompts with original images and 68% with shuffled images. How many correct answers are there in each run?

**Follow-up.** You can review 200 items to assess useful image grounding. Give a sampling and scoring plan and one result that would change your conclusion.

### Worked solutions

**Fundamentals.** There are 68 in each run. Looking at this total alone does not reveal which prompts changed outcomes.

**Follow-up.** Define an image-dependent slice using criteria and labels collected independently of current predictions. Sample from it and from a comparison slice, preserving pairs of original and carefully edited images. Judge whether each edit changes the correct answer and count paired correctness transitions. A substantial increase in correct, edit-consistent responses on the dependent slice would support useful grounding more directly than aggregate accuracy after shuffling.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Multiagent Learning (Fall 2026)](source:C03). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Huyen, *Designing Machine Learning Systems* (2022), and her open "Machine learning interviews" book (2021), for the structure of ML interviews and system-design questions. Kohavi, Tang, and Xu, *Trustworthy Online Controlled Experiments* (2020), for interference, sample-ratio mismatch, guardrails, and peeking. Johari et al., "Always valid inference: continuous monitoring of A/B tests" (Operations Research 2022). Bailey, Borwein, López de Prado, and Zhu, "The probability of backtest overfitting" (Journal of Computational Finance 2017), and Harvey and Liu, "Backtesting" (Journal of Portfolio Management 2015), on selecting among many strategies. Kelly, "A new interpretation of information rate" (Bell System Technical Journal 1956), and Thorp, "The Kelly criterion in blackjack, sports betting, and the stock market" (2006). Saerens, Latinne, and Decaestecker, "Adjusting the outputs of a classifier to new a priori probabilities" (Neural Computation 2002), for prior-shift correction. Chalmers, "The St. Petersburg two-envelope paradox" (Analysis 2002), and Broome, "The two-envelope paradox" (Analysis 1995), for the role of infinite expectations. Chapters 4, 11, 54, 57, 61, and 62 of this book, on which most of the simulations build.
