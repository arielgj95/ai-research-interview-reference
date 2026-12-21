# The Amazon applied-scientist loop: Leadership Principles, science application and the bar raiser

An interviewer asks how you would predict returns at checkout. Before choosing a model, find out where the prediction goes. Does it change which warehouse ships the item, or which orders a team reviews? Then ask when you can know that an order was kept. Both answers change how you would collect data, set a threshold and test the result.

This chapter works through that kind of scientific decision and the experience questions that accompany it. Prepare one project deeply enough to explain its design, implementation and weakest result. Prepare several shorter stories that describe your own decisions, what colleagues contributed and what you learned.

## What Amazon says about the process

Amazon's published guide describes an application, one or two 60-minute technical phone screens depending on the role, and a loop of four 55-minute interviews in its example. It lists coding and problem solving, scientific breadth and depth, and a technical talk among the competencies or activities to prepare for. It also recommends bringing evidence from past work and using Situation, Task, Action and Result (STAR) to organise behavioural answers. Use the instructions for your own role to confirm the schedule and the talk. [Amazon applied scientist interview preparation](https://atoz.amazon/en-us/jobs/hiring-process/interview-prep/applied-scientist)

Candidate reports describe variations in round count and emphasis. They include product case studies, technical questions about basic and advanced machine learning, and close discussion of a project. They are useful examples of what to practise. The exercises below are original. [Glassdoor candidate reports](https://www.glassdoor.com/Interview/Amazon-Interview-Questions-E6036.htm?filter.jobTitleExact=Sr.+Applied+Scientist)

## The Leadership Principles, read as a scientist

Amazon describes sixteen principles. Amazon's guide says that interviewers are assigned principles to evaluate and typically ask two or three behavioural questions. The list below paraphrases each principle, says what evidence a scientist's story should contain, and gives questions of the kind interviewers ask. Use the official wording on amazon.jobs when preparing; the paraphrases here are for orientation.

**Customer Obsession.** Start from the customer and work backwards; earn and keep their trust. For a scientist, "customer" includes the internal teams who consume a model and the end users affected by it. *Evidence*: you found out what customers actually needed (data, interviews, error analysis on their cases) and changed the work because of it. *Questions*: "Tell me about a time you changed your technical approach because of customer feedback." "Describe a time the metric you were optimising did not reflect what customers wanted."

**Ownership.** Act on behalf of the whole company and the long term; never say "that's not my job". *Evidence*: you took responsibility beyond your assignment, for example fixing a data pipeline you did not own because your model's correctness depended on it, or maintaining a model after launch. *Questions*: "Tell me about a time you took on something outside your area of responsibility." "Describe a time you made a long-term trade-off at a short-term cost."

**Invent and Simplify.** Expect and require innovation, find ways to simplify, accept being misunderstood for a time. *Evidence*: a new method or a simplification (replacing a complex system with a simpler one that worked better), with the reason it was right. *Questions*: "Tell me about the most innovative thing you have built." "Describe a time you simplified a complex process or model."

**Are Right, A Lot.** Strong judgement, seeking diverse perspectives, working to disconfirm one's beliefs. *Evidence*: a decision made under uncertainty with the reasoning, the data used, the alternatives considered and how you tested your own assumption. *Questions*: "Tell me about a time you made a decision without enough data." "Describe a time you were wrong. How did you find out?"

**Learn and Be Curious.** Keep learning and exploring. *Evidence*: a skill or field learned to solve a problem, and how quickly it was applied. *Questions*: "What is something you learned recently that changed how you work?" "Tell me about a time you went deep into an unfamiliar area."

**Hire and Develop the Best.** Raise the performance bar with each hire; coach others. *Evidence*: mentoring a student or colleague, interviewing, building documentation or tools that raised a team's level. *Questions*: "Tell me about someone you mentored. What changed for them?" "Describe a time you gave difficult feedback."

**Insist on the Highest Standards.** Continually raise the bar; do not send defects downstream. *Evidence*: you refused to ship a result that was not rigorous enough (a leaky evaluation, an uncalibrated model), or raised a team's standard (tests, reproducibility). *Questions*: "Tell me about a time you were not satisfied with the quality of a deliverable." "Describe a time you pushed back on launching."

**Think Big.** Create a bold direction that inspires results. *Evidence*: a proposal whose scope went beyond the immediate task, with how you made the case for it. *Questions*: "Tell me about a time you proposed a much larger vision than you were asked for."

**Bias for Action.** Speed matters; many decisions are reversible and need no extensive study. *Evidence*: a calculated risk taken quickly with a reversible decision, and what you did to limit the downside. *Questions*: "Tell me about a time you had to act without complete information." "Describe a time you launched something quickly and then iterated."

**Frugality.** Accomplish more with less; constraints breed resourcefulness. *Evidence*: reducing compute or labelling cost (a smaller model, active learning, reuse of existing data) without losing quality. *Questions*: "Tell me about a time you achieved a goal with fewer resources than expected."

**Earn Trust.** Listen, speak candidly, treat others respectfully, be self-critical. *Evidence*: admitting a mistake publicly and fixing it; building trust with a skeptical partner team. *Questions*: "Tell me about a time you had to deliver bad news." "Describe a time you had to earn the trust of a team that doubted your work."

**Dive Deep.** Operate at all levels, stay connected to details, audit frequently, be skeptical when metrics and anecdotes differ. *Evidence*: finding a root cause in the data or the code that others missed, with the exact steps. *Questions*: "Tell me about a time a metric looked right but something was wrong." "Walk me through the most complex debugging you have done." Interviewers test this principle *during every story* by asking for details: expect "what exactly was the data size, the baseline, the confidence interval?"

**Have Backbone; Disagree and Commit.** Challenge decisions respectfully when you disagree, even when it is uncomfortable; once a decision is made, commit fully. *Evidence*: a disagreement argued with data, its outcome, and how you supported the final decision even if it went against you. *Questions*: "Tell me about a time you disagreed with your manager." "Describe a time you committed to a decision you disagreed with."

**Deliver Results.** Focus on the key inputs, deliver with the right quality and on time, rise to setbacks. *Evidence*: a project delivered despite an obstacle, with the measured outcome. *Questions*: "Tell me about a time you missed a deadline." "Describe your most significant result and how you measured it."

**Strive to be Earth's Best Employer.** Create a safer, more productive, more diverse and more just work environment; lead with empathy. *Evidence*: improving a team's working conditions, inclusion, or the growth of colleagues. *Questions*: "Tell me about a time you made your team a better place to work."

**Success and Scale Bring Broad Responsibility.** Be humble and thoughtful about the secondary effects of actions on communities and the world. *Evidence*: anticipating and mitigating harm from a model (bias, privacy, misuse, environmental cost). *Questions*: "Tell me about a time you considered the broader impact of your work." "Describe a time you identified a fairness or privacy risk in a model."

## Building and testing the story bank

**Choose eight to twelve stories,** each a real project episode in which you made decisions: a research project that changed direction, a model that failed in production, a disagreement with a collaborator, a mentoring relationship, a deadline under pressure, a mistake you caused and fixed. Recent stories (the last two or three years) are more convincing.

**Map stories to principles in a matrix.** Write the stories as rows and the sixteen principles as columns, and mark where each story provides strong evidence. Every principle should have at least two strong stories, because the same principle may be probed by several interviewers and repeating a story to two interviewers is weak (they compare notes in the debrief). Most stories cover two or three principles; a story about catching a leaky evaluation before launch, for example, shows Insist on the Highest Standards, Dive Deep and Earn Trust.

**Write each story in STAR form with numbers.** Situation in two or three sentences; the task and *your* responsibility; actions in the first person, with the reasoning behind each decision and the alternatives you rejected; result with metrics (error reduced from 12.1% to 9.4% on a held-out set of 40,000 examples; inference cost cut by 35%; adopted by three teams) and what you learned. A story told in about two minutes leaves time for follow-ups, which is where most of the evidence is collected.

**Rehearse the follow-ups.** For every story, prepare answers to: What exactly did you do, as opposed to the team? What data did you have, and how large was it? What was the baseline, and how did you know the improvement was real? What alternatives did you consider, and why reject them? What went wrong? What would you do differently? Who disagreed, and how was it resolved? What happened afterwards? A story that collapses under three follow-ups counts against the candidate.

**Failure stories.** Amazon explicitly asks for failures. A good failure story has a real failure (not a disguised success), clear ownership without blaming others, the specific mechanism of the mistake, and a concrete change in practice afterwards.

**An illustrative answer.** The following answer is written for this book to show the structure; it is not a real candidate's story. *Question*: "Tell me about a time a metric looked right but something was wrong." *Situation*: "I was the scientist responsible for a product-categorisation model whose offline accuracy had improved from 91% to 94% after a retraining." *Task*: "I had to decide whether to approve the new model for launch." *Actions*: "The gain was larger than any of our previous changes, so before approving I broke accuracy down by marketplace and by product age. The gain came almost entirely from products created in the last month, which surprised me. I sampled 200 of those test examples and found that 30% had near-duplicates in the training set, because sellers relist the same product with small edits and our random split put the copies on both sides. I rebuilt the split by grouping near-duplicates (title and image hash), retrained, and the real improvement was 0.6 points, from 91.0% to 91.6%, with a bootstrap interval of plus or minus 0.3. I presented both results to the team and proposed the grouped split as our standard." *Result*: "We launched the model with the honest estimate, and the online error rate matched it within 0.2 points. The grouped split became the default in our evaluation library, and two other teams found the same leakage in their pipelines." *Learning*: "Any unusually large gain is now a reason for a leakage check before a celebration." The story provides evidence for Dive Deep, Insist on the Highest Standards and Earn Trust, and its numbers invite exactly the follow-ups the candidate has prepared.

## The bar raiser

A bar raiser is an experienced interviewer from outside the hiring team, trained to judge whether the candidate would raise the average level of the role. The bar raiser participates in the debrief and, as described by former Amazon executives (Bryar and Carr, *Working Backwards*, 2021), can veto a hire. Candidate reports describe the bar raiser round as mostly behavioural, often with deeper and more probing follow-ups than other rounds, sometimes with technical content as well; reports of its length vary. You may have no advance indication of who holds this role. For every conversation, prepare to explain the evidence behind the outcome and the choices you made when the outcome was still uncertain.

## The phone screen

The technical phone screen of 60 minutes usually combines a few Leadership Principle questions with technical content that varies by team: ML breadth questions, a discussion of a past project, and sometimes a coding exercise in a shared editor. Candidates report probability questions (a Bayesian coin-toss question appears in one 2025 report) and model-comparison questions (BERT versus GPT). Preparation is the same as for the loop, compressed: two or three stories ready to tell in two minutes each, fast and accurate answers on fundamentals (Chapter 164's bank), and one project you can explain at any depth.

## The science-application round: method

The page asks candidates to show they can "deal with ambiguous, poorly defined problems". In practice the interviewer states a business problem in a sentence and watches how the candidate turns it into a science problem. A sequence that works:

1. **Clarify the goal and the decision.** Who uses the output, what decision does it change, and how is success measured for the business? A prediction is only useful through a decision.
2. **Formulate the learning problem.** What is the unit (an order, a listing, a customer-session)? What is the target, and when is it known? Is it classification, ranking, regression, forecasting, or causal estimation?
3. **Data and labels.** Which sources exist, how labels are obtained (logs, human annotation, weak supervision), their delay, noise and bias, and how the training set is sampled.
4. **Baseline, then model.** A simple, robust baseline first (a heuristic or a linear or tree model), then a model justified by the data's structure.
5. **Offline evaluation.** A split that respects time and grouping, a metric aligned with the decision (precision at a capacity, calibrated probability, ranking metric), and slices.
6. **Online evaluation and launch.** An A/B test with a primary metric and guardrails, power analysis, and monitoring for drift and feedback loops.
7. **Risks and trade-offs.** Latency and cost, fairness and abuse, what would make the approach fail.

Spend the first few minutes on steps 1–3 and say the assumptions aloud. The interviewer will introduce complications (labels are delayed, positives are rare, the metric is gameable); welcome them and adapt.

### Worked problem 1: predicting returns when labels arrive late

*Prompt.* "We want to predict, at checkout, the probability that an order will be returned, to decide where to route inventory."

*Formulation.* The unit is an order; the target is "returned within 30 days" (agree on the window with the business); features at checkout time only (product category, price, size options, customer return history, seller, product return rate), to avoid leakage from post-checkout events. The output must be a calibrated probability, because routing decisions compare expected costs.

*The trap: delayed labels.* On any snapshot date, orders placed in the last 30 days have not finished their return window. If the label is "a return exists in the database", recent returners are labelled as non-returns. The bias in the overall rate is modest when the business is stable, but it is large where data are mostly recent, such as a new category or a growing marketplace, and it is not uniform across features: products with long typical return delays are hurt most. Three fixes: train only on *matured* orders, whose window has closed (simple, but discards the most recent data); model the time to return with a survival model, which uses immature orders as *censored* observations; or use an observation model with a justified inverse-probability correction. Weighting requires a positive chance of observation for the relevant outcomes and a defensible estimate of that chance.

*Laboratory.* The simulation draws 200,000 orders over 120 days with a logistic return model and exponential return delays (mean 9 days), takes a snapshot on day 120, and compares the estimates.

```python
import numpy as np
# Laboratory: predicting returns when labels arrive late. An order is "returned" if a return happens within
# 30 days. On the snapshot date, recent orders have not had 30 days yet: naive labels call them non-returns.
ret_rng = np.random.default_rng(1651)
n = 200_000
order_day = ret_rng.integers(0, 120, n)                       # orders placed over 120 days; snapshot on day 120
risk = ret_rng.normal(size=n)                                  # a feature that raises return probability
p_return = 1 / (1 + np.exp(-(-2.0 + 1.0 * risk)))              # true 30-day return probability
will_return = ret_rng.random(n) < p_return
delay = np.minimum(ret_rng.exponential(9.0, n), 29.99)         # days from order to return, if it happens
snapshot = 120
age = snapshot - order_day
observed_return = will_return & (order_day + delay < snapshot)  # what the database shows on the snapshot date

true_rate = will_return.mean()
naive_rate = observed_return.mean()
matured = age >= 30                                            # orders whose 30-day window has closed
print(f"true 30-day return rate {true_rate:.4f}; naive rate from all orders {naive_rate:.4f}; "
      f"rate from matured orders only {observed_return[matured].mean():.4f} ({matured.mean():.0%} of orders)")

# Discrete-time hazard (survival) estimate that also uses immature orders: for each day d since the order,
# hazard h_d = returns on day d / orders still at risk that were observed on day d. Then P(return within 30)
# = 1 - prod_d (1 - h_d). Kaplan-Meier logic: an order contributes to day d only if its age exceeds d.
day_of_return = np.floor(delay).astype(int)
h = np.zeros(30)
for d in range(30):
    at_risk = (age > d) & ~(observed_return & (day_of_return < d))
    events = observed_return & (day_of_return == d) & (age > d)
    h[d] = events.sum() / at_risk.sum()
print(f"discrete-time survival estimate from all orders {1 - np.prod(1 - h):.4f}")

# A model trained on naive labels is biased by order age; the fix is to train on matured orders or to weight.
from sklearn.linear_model import LogisticRegression
X = risk[:, None]
for name, mask, y in [("naive labels, all orders", np.ones(n, bool), observed_return),
                      ("matured orders only", matured, observed_return)]:
    m = LogisticRegression().fit(X[mask], y[mask])
    print(f"{name:26s} intercept {m.intercept_[0]:+.3f}, slope {m.coef_[0, 0]:.3f}  (true -2.000, 1.000); "
          f"mean prediction {m.predict_proba(X)[:, 1].mean():.4f}")

# The bias depends on how much of the data is recent. A category launched 40 days before the snapshot, with
# orders growing linearly, has most of its orders inside the open 30-day window.
new_day = 80 + np.floor(40 * np.sqrt(ret_rng.random(50_000))).astype(int)   # density increasing towards day 120
new_ret = ret_rng.random(50_000) < 0.1557
new_delay = np.minimum(ret_rng.exponential(9.0, 50_000), 29.99)
new_obs = new_ret & (new_day + new_delay < snapshot)
print(f"new category: true rate {new_ret.mean():.4f}, naive rate {new_obs.mean():.4f}, "
      f"matured share {(snapshot - new_day >= 30).mean():.0%}")
```

The true 30-day return rate is 0.1557. Counting returns observed by the snapshot among all orders gives 0.1447, a 7% relative underestimate; using only the 76% of orders whose window has closed gives 0.1556; a discrete-time survival estimate that uses all orders, with immature ones contributing only the days they have been observed, gives 0.1551. A logistic model trained on naive labels shifts its intercept from the true $-2.000$ to $-2.088$ and predicts a mean of 0.1447; trained on matured orders it recovers $-2.004$ and 1.007. For a category launched 40 days before the snapshot with growing sales, only 8% of orders are matured and the naive rate is 0.1027 against a true 0.1545, an underestimate by a third. In the interview, the point to make is that the label definition includes time, and that the evaluation set must use the same matured-label definition, or the offline metric will disagree with what happens online.

*Evaluation and launch.* Offline: log loss and calibration by category and by price band on matured orders from a later time period (Chapter 11). Online: the routing policy changes costs, so test the policy, not just the model, in an A/B test on cost per order with delivery-time guardrails. Risks: a model that uses customer return history could penalise customers unfairly in other uses; agree on where the score may and may not be used.

#### Decide what the return probability is worth at checkout

**Interview prompt.** A warehouse route adds 3 dollars in shipping for every order and saves 20 dollars in reverse-logistics costs when an order is returned within 30 days. Suppose the route itself has no effect on the chance of return. You have 100 similar historical orders. Sixty have completed their 30-day window, of which 12 returned. Of the 40 still inside their window, four have already returned. What rate would you use to make a preliminary decision? How would you test the new route?

**Worked answer.** The 12 returns out of 60 mature orders give a rate of $`12/60=20\%`$ for that cohort. Sixteen returns out of 100 orders gives the share known to have returned so far. The other recent orders still have time to return. You can label the four already returned as positive. You need to leave the remaining 36 recent labels unresolved until they return or close their windows. The mature group's 20 percent is applicable to new orders only if the return habits and product mix are comparable. If the new group differs, a time-to-return model with appropriate features and censoring can use additional partial follow-up.

Let $p$ be the 30-day return probability for the new orders. The expected saving is $20p$ dollars and the certain extra cost is 3 dollars, so expected net saving is $20p-3$. Break-even is $`p=3/20=15\%`$. A reasonably calibrated 20 percent estimate gives $20(0.20)-3=1$ dollar in expected saving per order. A different supplier or a longer delivery promise may change costs or the probability of return. In that case the threshold calculation needs new assumptions.

Randomly assign eligible orders to the current or new routing policy and compare the total net cost per assigned order after both arms have mature outcomes. Track delivery times and cancellations as separate outcomes. Measure returns and their costs independently if the route can change whether customers return an item. A customer- or region-level allocation may be preferable if repeated orders or warehouse capacity make outcomes in the two arms interact.

```python
from fractions import Fraction

break_even = Fraction(3, 20)
mature_rate = Fraction(12, 60)
observed_share = Fraction(12 + 4, 100)
assert break_even == Fraction(15, 100)
assert observed_share == Fraction(16, 100)
assert 20 * mature_rate - 3 == 1
assert 40 - 4 == 36
```

### Worked problem 2: detecting counterfeit listings with few, biased labels

*Prompt.* "Some sellers list counterfeit branded products. Build a system to find them."

*Formulation and labels.* The unit is a listing (or a seller–brand pair). Positive labels come from brand-owner complaints and past investigations: they are few, biased towards famous brands, and only cover what someone already looked at. Unlabelled listings are not negatives. This is **positive-unlabelled learning**: under the assumption that labelled positives are a random sample of all positives ("selected completely at random"), a classifier trained to separate labelled from unlabelled examples is proportional to the true class probability (Elkan and Noto, 2008), and the constant can be estimated on held-out labelled positives; when selection depends on the brand, reweight or stratify by brand.

*Features and model.* Price relative to the brand's typical price, seller age and history, shipping origin, text and image similarity to the brand's authentic catalogue (embeddings), and network features (sellers sharing addresses, payment instruments or images). A gradient-boosted model on these features is a strong baseline (Chapter 9); graph features capture organised rings (Chapter 83).

*The decision and its metric.* Investigators can review a fixed number of listings per day, so the model's job is to rank the queue: measure precision at the daily capacity, and expected harm removed (weighted by sales). Recall cannot be measured from the investigated items alone, because the queue is chosen by the model; reserve a small budget of *random* audits to estimate recall and the base rate, and to break the **feedback loop** in which the model is only ever retrained on the kinds of cases it already flags (Chapter 81).

*Adversaries.* Counterfeiters adapt: monitor drift in feature distributions and in the precision of recent decisions, retrain frequently, and keep some features hidden from sellers' view. False positives harm legitimate sellers, so the action for medium scores should be a review or a request for documents, not removal.

### Worked problem 3: measuring the effect of a new recommendation widget

*Prompt.* "We added a 'frequently bought together' widget to product pages. Did it work?"

*Formulation.* This is causal estimation, not prediction: the question is how much the widget changed outcomes compared with not showing it. A before-and-after comparison is confounded by seasonality and other launches; the standard design is a randomised A/B test (Chapter 96).

*Metric.* The widget's own click-through rate is not the goal, because clicks may cannibalise purchases that would have happened anyway. The primary metric is a customer-level outcome such as orders or revenue per visitor over the test period; guardrails include page latency, return rate and the purchase rate of the main product.

*Power.* Suppose a visitor's metric has standard deviation $\sigma$ and the two arms each receive $n$ independent visitors. The variance of an arm mean is $\sigma^2/n$. Independence between arms adds those variances, so the standard error of their difference is $\sigma\sqrt{2/n}$. In a normal approximation, a two-sided 5 percent test needs an effect about 1.96 standard errors from zero to reach the rejection boundary. To have roughly 80 percent power under the stated alternative, place the expected difference about another 0.84 standard errors past that boundary. For a target absolute difference $\delta$, set $\delta\approx(1.96+0.84)\sigma\sqrt{2/n}$ and solve for $n$:

```math
n\approx \frac{2(1.96+0.84)^2\sigma^2}{\delta^2}.
```

With $\sigma=1.5$ orders per visitor and $\delta=0.01$ orders per visitor, this gives $2(2.80)^2(1.5)^2/0.01^2=352{,}800$ visitors per arm. Estimate the variance at the randomisation unit. A pre-experiment covariate can shrink the variance when it predicts the outcome and is measured before treatment. [Deng et al., 2013](https://doi.org/10.1145/2433396.2433413)

*Pitfalls.* Novelty effects (users click on anything new for a while: look at the effect over time), randomisation unit (randomise by customer, not by page view, to avoid one customer seeing both versions), interference (if the widget shifts demand towards items with limited stock, treated customers affect control customers' availability), and multiple metrics (pre-register the primary metric). For long-term effects, keep a small long-running holdout.

## Science breadth: where Amazon's topic list is covered

| Amazon topic area | Chapters |
|---|---|
| Supervised learning (linear and logistic regression, naive Bayes, bagging and boosting, k-NN, trees, SVMs, kernels, SGD, Bayesian linear regression, Gaussian processes, overfitting, regularisation, metrics) | 7, 8, 9, 11, 5, 55, 148 |
| Unsupervised learning (clustering, k-means, anomaly detection, Markov methods, DBSCAN, self-organizing maps, deep belief nets, EM, GMMs, clustering metrics) | 10, 22, 48, 148 |
| Probabilistic graphical models (Bayesian networks, Markov networks, variational inference, Markov chains, Monte Carlo, LDA, belief propagation, Gibbs sampling) | 3, 48 |
| Dimensionality reduction (autoencoders, t-SNE, PCA, SVD, spectral clustering, matrix factorisation) | 1, 10, 22, 54 |
| Sequential models (HMMs, CRFs, RNNs, NER and POS tagging) | 15, 33, 48 |
| Reinforcement learning (SARSA, exploration, bandits with $\epsilon$-greedy, UCB, Thompson sampling, Q-learning, DQN) | 27, 28, 31 |
| Deep learning (feed-forward networks, CNNs, backpropagation, RNNs, LSTMs, GANs, attention, dropout, vanishing gradients, activations) | 2, 13, 14, 15, 16, 23 |
| NLP (statistical language modelling, LDA, NER, word embeddings, word2vec, sentiment, BERT, ULMFiT) | 33, 48, 25 |
| Vision (detection, recognition, FaceNet, CNNs, YOLO) | 14, 25, 50 |
| Training and optimisation (adaptive gradients, regularisation, losses, Bayesian versus maximum likelihood, class imbalance, k-fold cross-validation, bias and variance) | 4, 5, 7, 11, 12 |
| Evaluation (accuracy, precision, recall, ROC AUC, $R^2$, MAP, MRR, equal error rate, A/B testing) | 4, 11, 96 |
| Coding (data structures, algorithms, dynamic programming, production-quality code) | 105–123, 128, 129, 147 |

## Science depth: defending your own work

The depth interviewer chooses something from the candidate's CV and goes down until the candidate's knowledge ends. Prepare each major project at four levels: the problem and why it matters (one minute); the method and why it was chosen over alternatives; the evaluation and what it does and does not show; and the details (data sizes, hyperparameters, failure cases, what you would change). Expect questions that connect the work to the literature ("how does this compare with X?", "what is the classical approach?") and to production ("how would this scale to a billion items?", "what is its latency?"). Chapter 62 treats research reasoning and Chapter 146 project deep dives.

### Practice connecting science depth to a decision

A forecasting model reduces average absolute error by 8% but increases missed delivery promises for one region. Start by stating the business decision that used the forecast. If it promised delivery by a chosen quantile, the mean absolute error improvement may not say whether the promised date was calibrated. For each region, compare the promised service probability with the observed share delivered on time and report sample sizes. Show what happened when you changed the promise policy on the same held-out orders. Discuss why you would or would not ship the change and which post-launch measure would make you reverse that decision.

## Interview questions with model answers

**"Tell me about a time you disagreed with a senior colleague about a technical decision."** Choose a disagreement about substance (a method, an evaluation, a launch), describe the evidence you gathered rather than the argument you won, show that you understood the other view, and state the outcome honestly, including if you were overruled and committed to the decision. The evidence sought is Have Backbone; Disagree and Commit, and Earn Trust.

**"Your model improves the offline metric by 5% but the A/B test shows no change. What do you do?"** Check, in order: that the test had power to detect the expected effect; that the model was actually served (logging, feature parity between training and serving); that the offline metric reflects the online decision (an improvement in ranking quality where users never look does not change behaviour); leakage or distribution shift in the offline evaluation; and dilution (the model only changes a small fraction of decisions). This is also a Dive Deep answer.

**"How do you handle class imbalance?"** First identify the decision, the deployment prevalence and the cost of each error. Population log loss is minimized by the true conditional probability under the target distribution. A finite-sample or misspecified model can still be miscalibrated, so check calibration on representative held-out data. If there are too few positive examples, collect more positives or consider weighted training or resampling. If sampling changes the class prior while leaving the class-conditional distributions fixed, adjust predicted odds to the target prior and validate the result. Choose thresholds from costs or capacity, and report metrics such as precision–recall and recall at a fixed precision.

## Exercises

**Exercise 165.1.** Build your own story matrix: list ten stories and the sixteen principles, and mark strong evidence. Which principles have fewer than two strong stories, and which story could be retold to cover one of them?

*Solution.* There is no single answer; the procedure is the point. Common gaps for researchers are Frugality (find a story about reducing compute, data or annotation cost), Hire and Develop the Best (mentoring a student or onboarding a colleague), Deliver Results under a hard deadline, and Success and Scale Bring Broad Responsibility (a fairness, privacy or misuse consideration). A gap is better filled by a smaller true story than by stretching a large one.

**Exercise 165.2.** In worked problem 1, write the discrete-time hazard estimator and explain why it is unbiased under independent censoring.

*Solution.* For each day $d$ since the order, $`h_d=\frac{\#\text{returns on day }d\text{ among orders observed on day }d}{\#\text{orders observed on day }d\text{ and not yet returned}}`$, and $P(\text{return within }30)=1-\prod_{d=0}^{29}(1-h_d)$. An order observed on day $d$ (age greater than $d$) and not yet returned is a random draw from the population at risk on day $d$, provided the snapshot time (the censoring) is independent of the return process given the variables in the model; then $h_d$ estimates the conditional probability of returning on day $d$ given no return before. The product of the conditional survival probabilities is the survival function (the Kaplan–Meier construction). Independent censoring fails if, for example, recent orders differ systematically (a new category), in which case the hazard should be estimated within strata or with covariates.

**Exercise 165.3.** In worked problem 3, the widget's click-through rate is 4%, and the A/B test shows +0.3% revenue per visitor with a 95% interval of $`[-0.1\%,+0.7\%]`$. What do you recommend?

*Solution.* The interval includes zero and extends from a small loss to a gain of 0.7 percent. Explain which ends of that range would change the product decision. Check the planned analysis time, guardrails and novelty effects. If the study has already reached its planned stopping point, use a separately planned follow-up or a valid sequential design for further evidence. A realised interval that includes zero does not establish that the real effect is smaller than the design target.

## Fundamentals and follow-up

### Applied science and rare positives

**Fundamentals.** A fraud classifier predicts every transaction as legitimate, and only 1% are fraudulent. What accuracy and fraud recall does it get?

**Follow-up.** A reviewer can process only 100 transactions daily. Design an assessment when missed fraud and false alarms have different costs.

### Worked solutions

**Fundamentals.** It gets 99% accuracy because legitimate transactions dominate. It identifies zero fraudulent cases, so fraud recall is zero.

**Follow-up.** Rank by the expected value of review, incorporating fraud likelihood, loss size and review cost where estimated. Measure precision and captured fraud loss among the highest-ranked 100 on a representative, point-in-time evaluation. Include capacity-constrained alternatives and audit a sample outside the queue so missed cases are measurable.

## Further reading

Amazon: the applied-scientist interview preparation page and the Leadership Principles page on amazon.jobs; the Amazon Science website for the company's published research by area, useful for preparing the question "why this team?". Candidate reports, read as indications: interviewing guides by Interview Kickstart, DataFord and IGotAnOffer on Amazon applied scientists (2025–2026), Glassdoor reviews of applied-scientist interviews, and the 2025 applied-scientist intern report in the Nybles publication on Medium. On the bar raiser and Amazon's hiring process: Bryar and Carr, *Working Backwards* (2021), chapter 2. Methods: Elkan and Noto, "Learning classifiers from only positive and unlabeled data" (KDD 2008); Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments* (2020); Deng et al., "Improving the sensitivity of online controlled experiments by utilizing pre-experiment data" (WSDM 2013); Kaplan and Meier, "Nonparametric estimation from incomplete observations" (JASA 1958), and for delayed feedback in conversion prediction Chapelle, "Modeling delayed feedback in display advertising" (KDD 2014).
