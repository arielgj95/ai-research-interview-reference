# The machine-learning system design interview and a universal method

A company asks you to design product recommendations for its home page. Before choosing a model, ask what the page should accomplish. If the goal is to help shoppers find something they will keep, clicks alone are incomplete evidence. If an item is unavailable, no predicted click rate makes it a valid recommendation. If the page must load quickly, you may also need to narrow the catalog before scoring items in detail.

Those answers give you a system to design. A first stage retrieves a manageable list from the catalog. A second scores the eligible items with the information available at request time. The page shows a few of them. The system records what it showed, then connects those records to events such as purchases and returns. Each step answers a question from the prompt, and the same line of reasoning works when the goal is payments, search, or an inference service.

## What the interview evaluates

The question tells you what to establish first. For a recommendation or search product, work out what choice the system makes and how you will know that choice helped. For an inference service, start with the request and response, the deadline, and what happens when capacity runs short. A training platform may put the emphasis on moving data, resuming after failures, and comparing runs fairly.

Once the goal is clear, describe the simplest feasible design. Walk one request through it. Explain why each component is there, then put numbers on the part most likely to constrain the design. If an interviewer changes the peak request rate or says that recommendations must reflect a stock change within a minute, trace that change through your design. It may affect one cache or one stage instead of requiring a new model.

## The decision is the object of design

Almost every machine-learning system exists to make a decision: which items to show, whether to approve a payment, which ad to allocate and at what price, which warehouse should ship an order, which tool an agent should call next, which model variant should answer a request. Writing the decision down first makes the rest of the design clearer, because it separates two kinds of component that are often confused.

The **estimator** predicts an uncertain quantity. Write $x$ for what is known at decision time, such as the payment amount, the device, or the user's location. Write $Y$ for an uncertain outcome. A model might estimate $p=P(Y=1\mid x)$, where $Y=1$ means a payment attempt is fraudulent. A **decision policy** uses that estimate to choose an action from the set $\mathcal A(x)$ of actions that are allowed. The simplest rule assigns a utility $U(a,y)$ to an action $a$ and outcome $y$. For a fixed underlying outcome, such as whether the attempt was fraudulent before we decided, the expected utility of $a$ is $\sum_y U(a,y)P(Y=y\mid x)$. Compare the expected utilities only among actions in $\mathcal A(x)$.

For example, suppose accepting fraud costs 100 units and blocking a legitimate payment costs 4. In this example the other two cases have zero cost. Accepting costs $100p$ on average because it costs 100 only when the attempt is fraudulent. Blocking costs $4(1-p)$ because it costs 4 only when the attempt is legitimate. Blocking has smaller expected cost when $4(1-p)<100p$, or $p>4/104$. This calculation depends on the estimated probability and the costs. A policy owner can change a cost without retraining the estimator.

Sometimes the action changes the outcome itself. Showing an item can change whether it is purchased, and one displayed item can take attention away from another. In that case write $Y(a)$ for the outcome that would result from action $a$. The quantity to compare is $\mathbb E[U(a,Y(a))\mid x]$. An observed purchase rate among past viewers may not estimate this quantity: if the previous system showed the item only to loyal customers, their purchase rate mixes exposure with customer selection. A randomized comparison among eligible actions is one way to estimate the difference.

Hard constraints belong in the feasible set. A recommendation system can filter unavailable items before producing a slate and check availability again when it serves the slate. A large penalty in the scoring model may discourage an unavailable item but cannot guarantee the rule. Write down who owns each constraint and where it is enforced before deciding how to train the score.

The following table lists the decision structure of common prompts. It is worth reconstructing for any new problem before drawing a single box.

| System | Decision | Feasible set | Quantities to estimate | Utility |
|---|---|---|---|---|
| Recommendation | Slate of items for a surface | Eligible, in stock, not blocked, policy-compliant | Probabilities of click, purchase, long watch, hide | Weighted engagement or long-term value, minus negative feedback |
| Fraud | Approve, challenge, review, or decline | Actions allowed by regulation and customer state | Probability of fraud, expected loss if fraud | Negative expected loss minus friction cost |
| Ads | Allocation and price of ad slots | Budget, targeting, policy, frequency caps | Click and conversion probabilities | Advertiser value, platform revenue, user experience |
| Fulfillment | Warehouse, carrier, promised delivery date | Inventory, capacity, cut-off times | Delivery-time distribution | On-time rate, cost, customer conversion |
| Agent | Next tool call or message | Tools the user authorized | Probability that the action advances the task | Task success minus cost and risk |
| Model routing | Which model answers a request | Models available in the region within capacity | Quality of each model on this request | Quality minus cost, subject to latency |

### Worked example: a proxy that ranks the wrong system first

Suppose two recommendation systems are compared on click-through rate (CTR). System A has CTR 10%, system B has CTR 8%. If CTR were the objective, A would win. Suppose the real objective is purchases, and the purchase rate among clicks is 3% for A and 8% for B. The purchase probability per impression is the product of the two,

```math
P(\text{purchase}) = P(\text{click})\thinspace P(\text{purchase}\mid\text{click}),
```

which is $0.10\times0.03=0.003$ for A and $0.08\times0.08=0.0064$ for B. System B produces more than twice as many purchases per impression while losing on the proxy. A system ranking items by predicted CTR will tend to promote items that attract clicks but disappoint, which is a mild form of clickbait. The remedy is not to discard CTR, which remains a useful diagnostic and a dense training signal, but to rank by an estimate of the quantity that matters, for example $\hat p(\text{click})\thinspace\hat p(\text{purchase}\mid\text{click})\thinspace\text{value}$, and to monitor the proxy and the objective separately.

### Worked example: a decision threshold derived from costs

A payment system must approve or decline each transaction. Let $p=P(\text{fraud}\mid x)$, let $L$ be the expected loss when a fraudulent transaction is approved (the amount plus chargeback fees), and let $c$ be the cost of declining a legitimate transaction (lost margin plus the probability that the customer leaves). Approving has expected cost $pL$; declining has expected cost $(1-p)c$. Declining is better exactly when

```math
pL > (1-p)c \quad\Longleftrightarrow\quad p > p^\star = \frac{c}{c+L}.
```

With $L=200$ USD and $c=10$ USD, $p^\star=10/210\approx0.048$: the system should decline a transaction whose fraud probability exceeds about 5%, even though such a transaction is 95% likely to be legitimate. The threshold depends on the amount, so a 5,000 USD transaction with the same $c$ has $p^\star\approx0.002$. Three consequences follow. First, the threshold is a property of the decision layer, not of the model; changing $c$ after a customer-experience review requires no retraining. Second, the rule is only correct if $p$ is a calibrated probability (Chapter 11): a model whose scores are twice the true probabilities would decline legitimate customers at true fraud probabilities above 2.4%. Ranking metrics such as AUC are blind to this error, which is why systems that feed probabilities into economic decisions must monitor calibration. Third, adding actions changes the structure. A "challenge" action (step-up authentication) with friction cost $f$ for legitimate users that stops a fraction $r$ of fraud has expected cost $p(1-r)L+(1-p)f$, and the policy becomes a partition of the probability axis into approve, challenge and decline regions. The laboratory at the end of the chapter computes these regions.

### The cost of a miscalibrated threshold

How much does a miscalibrated score cost? Write the two expected costs at true fraud probability $p$ as $pL$ for approving and $(1-p)c$ for declining. Their difference is $pL-(1-p)c=(L+c)(p-p^\star)$, a straight line through zero at the correct threshold $p^\star$. Suppose the deployed rule effectively declines above some other probability $p'$, because the scores are miscalibrated or the threshold was set on the wrong population. Transactions with $p$ between $p'$ and $p^\star$ receive the wrong action, and each costs $(L+c)\lvert p-p^\star\rvert$ more than the right one. With $f$ the density of true probabilities over the traffic, the expected excess cost per transaction is

```math
R(p')=(L+c)\int_{\min(p',p^\star)}^{\max(p',p^\star)}\lvert p-p^\star\rvert\thinspace f(p)\thinspace dp\approx\tfrac12(L+c)\thinspace f(p^\star)\thinspace(p'-p^\star)^2 .
```

Two facts follow. The regret is **second order** in the threshold error: transactions near the threshold are nearly indifferent, so a small calibration error costs little. And it is weighted by $f(p^\star)$, the amount of traffic near the threshold, so the same calibration error is cheap for a model whose scores are bimodal and expensive for one that piles traffic around the decision point. A score twice too large moves the effective threshold from 4.8% to 2.4%, a first-order shift; on the synthetic population of the laboratory at the end of the chapter it raises the expected cost per transaction from 0.8821 to 0.9373, about 6%. The same integral applies to any decision with a linear utility in a probability, which is why calibration should be monitored most carefully in the region of the operating threshold (Chapters 11 and 77).

## Objectives, proxies, and guardrails

Product requests rarely state an objective that can be optimized directly. "Increase engagement" could mean clicks, time spent, sessions per week, or retention, and those quantities disagree. A useful decomposition has three layers. The **primary objective** is the long-term outcome the organization cares about, such as retained users, completed purchases net of returns, or successful agent tasks. It is usually delayed, noisy and only observable in aggregate. **Proxy objectives** are measurable, faster signals that correlate with the primary objective and can be predicted per decision: clicks, add-to-cart events, long watches, thumbs-up ratings. Models are trained on proxies because the primary objective is too sparse and delayed. **Guardrails** are quantities that must not degrade beyond a tolerance even if the objective improves: latency, error rates, reports and hides, unsubscribe rates, creator diversity, safety-policy violations, cost per request.

The relationship between proxy and objective is the crux. When a proxy becomes the target of optimization, the system finds the ways in which the proxy and the objective differ; this is Goodhart's law, and it appears in every domain of this book. A feed optimized for predicted clicks surfaces sensational content; a support bot optimized for short conversations ends them prematurely; a language model optimized against a reward model learns the reward model's preference for length (Chapter 91). Interview answers should therefore always state how the proxy will be validated against the objective: by combining several proxies into a value function whose weights are tuned in online experiments against the primary metric, by holding out long-term experiments (Chapter 96), and by monitoring guardrails that capture the known failure modes of the proxy.

A related distinction is between **offline** and **online** metrics. Offline metrics (AUC, recall at $K$, NDCG, log loss, pinball loss, pass rates on an evaluation set) measure the predictive capability of a model on historical or curated data. Online metrics (conversion, retention, revenue, fraud loss, task completion) measure the effect of a deployed policy on the product. An offline improvement is evidence, not proof, of an online improvement. The logged data were produced by the previous policy, so they say little about items it never showed; the offline metric may not measure what the product needs; the new model may change user behaviour in ways the logs cannot anticipate. Every design should therefore state both the offline metric used to select models and the online metric used to decide whether to launch them.

### Why optimizing a proxy disappoints: shrinkage, the winner's curse and heavy tails

Goodhart's law can be made quantitative, and the quantitative version tells a designer how much to discount a proxy gain and when to stop optimizing. Model each candidate (an item, a policy, a model variant) by its true value $V$ and its proxy score $U=V+\varepsilon$, where $\varepsilon$ is the proxy's error, independent of $V$. A system that selects the candidate with the highest proxy among $n$ is an optimizer; the question is how much true value it obtains.

**Gaussian errors.** Let $V\sim\mathcal N(0,1)$ and $\varepsilon\sim\mathcal N(0,\sigma^2)$. Then $(V,U)$ is jointly Gaussian with correlation $\rho=1/\sqrt{1+\sigma^2}$, and the regression of $V$ on $U$ is linear:

```math
\mathbb E[V\mid U=u]=\frac{\mathrm{Cov}(V,U)}{\mathrm{Var}(U)}\thinspace u=\frac{u}{1+\sigma^2}=\rho^2u .
```

The winner has $U=U_{(n)}$, the largest of $n$ draws with standard deviation $\sqrt{1+\sigma^2}$, so $\mathbb E[U_{(n)}]=\sqrt{1+\sigma^2}\thinspace m_n$, where $m_n$ is the expected maximum of $n$ standard normals ($m_n\approx\sqrt{2\ln n}$ for large $n$). By the tower property the winner's true value is

```math
\mathbb E[V_{\text{selected}}]=\rho^2\thinspace\mathbb E[U_{(n)}]=\rho\thinspace m_n,
```

against $m_n$ for an oracle that sees $V$. Two lessons follow. The optimizer still gains as $n$ grows, at a fraction $\rho$ of the oracle's rate. And the proxy overstates the gain: the winner's measured score is $1/\rho^2=1+\sigma^2$ times its expected true value. This is the **optimizer's curse** (Smith and Winkler, 2006), the same phenomenon as the winner's curse in auctions and the optimism of the best of many offline evaluations (Chapter 74). The remedy in a design review is to shrink: report the expected improvement of a selected launch as $\rho^2$ times its measured improvement, with $\rho$ estimated from how well past proxy gains predicted realized ones.

**Heavy-tailed errors.** If the proxy's error has a heavier tail than the true value, more optimization can make things worse. The posterior of $V$ given $U=u$ is proportional to $\varphi(v)\thinspace f_\varepsilon(u-v)$. When $f_\varepsilon$ decays polynomially, $f_\varepsilon(u-v)/f_\varepsilon(u)\to1$ for every fixed $v$ as $u\to\infty$, so the posterior tends to the prior and $\mathbb E[V\mid U=u]\to\mathbb E[V]$: an extreme proxy score is most likely an extreme error. Selecting the maximum of more and more candidates pushes the winner into that region, and its true value first rises and then falls back to the population mean. Kwa et al. (2024) prove a version of this for policies optimized against a learned reward under a KL penalty ("catastrophic Goodhart"), and Gao et al. (2022) measured the rise-then-fall of true reward as policies are optimized against reward models. For a recommender, the heavy-tailed errors are clickbait and logging artefacts; for a fraud model, adversarial inputs; for a language model, reward-model exploits.

The laboratory selects the best of $n$ candidates by a proxy with Gaussian error ($\sigma=1$, so $\rho=0.71$) and by a proxy with Student-$`t`$ error on two degrees of freedom (scaled by $1/\sqrt2$, so its interquartile range of 1.15 is close to the Gaussian's 1.35, but its variance is infinite). With Gaussian error the selected candidate's true value is 1.103, 1.756, 2.305 and 2.745 for $n=10$, 100, 1,000 and 10,000, matching $\rho\thinspace m_n$ (1.092, 1.770, 2.290, 2.729) within Monte Carlo error, while the oracle reaches 1.554 to 3.853. With heavy-tailed error the selected value falls as optimization pressure grows: 0.857, 0.547, 0.142 and $-0.045$. In design terms: cap optimization pressure against a single proxy, combine several proxies whose errors are not shared, audit the top of the proxy's ranking (where errors concentrate), and validate with the primary objective in an experiment.

```python
import numpy as np, math
# Proxy selection: true value V ~ N(0,1); proxy U = V + e. Select argmax U among n candidates.
gh_rng = np.random.default_rng(6801)
def gh_expected_max(n, trials=20000):
    return gh_rng.standard_normal((trials, n)).max(axis=1).mean()
def gh_selected_value(n, noise, trials=4000):
    V = gh_rng.standard_normal((trials, n))
    if noise == 'gauss':
        E = gh_rng.standard_normal((trials, n))
    else:                                   # Student t with 2 degrees of freedom: heavier tail than V
        E = gh_rng.standard_t(2, (trials, n)) / math.sqrt(2)
    pick = (V + E).argmax(axis=1)
    return V[np.arange(trials), pick].mean(), V.max(axis=1).mean()
print("n      best possible  Gaussian proxy (theory)   heavy-tailed proxy")
for n in [10, 100, 1000, 10000]:
    trials = 4000 if n <= 1000 else 600
    g, best = gh_selected_value(n, 'gauss', trials)
    h, _ = gh_selected_value(n, 't', trials)
    theory = gh_expected_max(n, 4000 if n <= 1000 else 300) / math.sqrt(2)
    print(f"{n:6d}  {best:12.3f}  {g:8.3f} ({theory:6.3f})        {h:8.3f}")
```

### Guardrails as constraints, and what the multiplier means

A guardrail is a constraint, and constraints have prices. Let a policy $\pi$ have primary value $R(\pi)$ and guardrail cost $G(\pi)$ (unsubscribes, latency, reports), and suppose the requirement is

```math
\max_\pi R(\pi)\quad\text{subject to}\quad G(\pi)\le g .
```

The Lagrangian $R(\pi)-\lambda\big(G(\pi)-g\big)$ turns this into an unconstrained problem for each $\lambda\ge0$: maximize the scalarized objective $R-\lambda G$. If the set of achievable pairs $(G,R)$ is convex, which holds when the system may randomize between policies, strong duality holds: some $\lambda^\star$ makes the scalarized optimum satisfy the constraint, with $\lambda^\star=0$ if the constraint is slack and $G=g$ otherwise (complementary slackness). Moreover $\lambda^\star=dR^\star/dg$, the rate at which the best achievable primary value rises as the guardrail is loosened. Three practical consequences follow. Tuning the weights of a value function in online experiments is a search for $\lambda^\star$, and reporting the implied multiplier ("we are paying 0.4% of revenue per 0.1 point of unsubscribe rate") makes the trade-off explicit to the people who own it. A guardrail whose multiplier is zero does not bind, and tightening it is free. And when the frontier is not convex, a weighted sum cannot reach some constrained optima, which is one reason to keep guardrails as explicit constraints in launch criteria rather than folding them into a single score. Because guardrails are measured with noise, a launch rule tests non-inferiority with a margin (Chapter 96), not the absence of a significant regression.

## A universal sequence of questions

The method is a sequence of questions, each of which constrains the next. For product systems:

**Decision and objective.** What action is being chosen, for whom, how often, and what makes it good? What are the primary objective, proxies and guardrails?

**Requirements and scale.** How many users, items, requests per second at peak, and what latency (p50, p99) and availability are required? What are the hard constraints: privacy, regulation, safety, budget? (Chapter 69 shows how to turn these into numbers.)

**Data and labels.** What signals exist, how are they logged, when do labels arrive, which labels are missing because of the system's own decisions, and how are training examples assembled without leaking the future? (Chapter 72.)

**Candidates.** If the action space is large, how is it reduced to a set small enough for expensive models, and what recall does that reduction lose?

**Estimation.** What exactly does each model predict, with what features, loss and architecture, and how is it validated? (Chapters 73–74 and the domain chapters.)

**Policy.** How are estimates, constraints and business rules combined into the final action?

**Serving.** Where does each computation run (offline batch, nearline stream, online request path), what state does it read, and how are latency and cost met? (Chapter 76.)

**Learning loop.** How often is each component updated, and how does the deployed policy shape future training data? (Chapters 75 and 96.)

**Evaluation and launch.** Which offline gates and online experiments decide a release, and how is it rolled out and rolled back?

**Failure and monitoring.** What happens when each dependency fails, how are data and prediction drift detected, and how is an incident localized? (Chapter 77.)

For infrastructure prompts (a training platform, an inference service, an evaluation system), the same discipline applies with different nouns: **workload** (what jobs or requests, with what size distribution), **scale** (how many accelerators, tokens, requests), **parallelism and placement** (how work is split across devices and machines), **state and storage** (what must persist, at what bandwidth), **scheduling** (who gets resources when demand exceeds supply), **reliability** (which failures occur at this scale and how often), **observability** (how a slow or wrong component is found), and **recovery** (what is lost when something fails, and how quickly service resumes).

The sequence is a checklist of questions, not a fixed order of presentation. Some prompts invert it. "Design a distributed environment-generation system for training a robot policy" has no feature store and no request path. Its core is a loop: a policy acts in many environments, trajectories flow to storage, a learner updates the policy, and the policy is published back to the actors. The sequence still tells you what to ask (what the learner consumes per step, how stale actor policies may be, what happens when an environment hangs), but the architecture is built around the loop, not around a ranking funnel.

## Two worlds and the feedback loop

Nearly every production system divides into two worlds with different constraints (Figure 68.1). The **offline world** collects logs, builds datasets, trains and evaluates models, and publishes versioned artifacts. It is throughput-bound: its jobs run for minutes to days, process terabytes, and can be retried. The **online world** answers requests: it reads fresh state, generates candidates, scores them, applies the decision policy, and returns a response, typically within tens to hundreds of milliseconds. It is latency-bound and must degrade gracefully when a dependency fails. Between them sit two interfaces that cause most production incidents: the **release** of artifacts from offline to online, and the **logging** of what the online system did and what happened afterwards.

![Figure 68.1. The offline world turns logged exposures and outcomes into versioned artifacts; the online world combines released artifacts with fresh state to decide. The dashed path closes the loop: the deployed policy determines what is logged, and therefore what the next model learns from.](../diagrams/sd-two-worlds.pdf)

The dashed arrow is the most important feature of the figure. A deployed policy decides which items users see, which transactions are approved, which ads win auctions. Only those exposures produce outcomes. The next model is trained on data whose distribution depends on the previous model:

```math
\pi_t \enspace\longrightarrow\enspace \text{exposures}_t \enspace\longrightarrow\enspace \mathcal D_t \enspace\longrightarrow\enspace \pi_{t+1}.
```

This loop creates biases that no amount of model capacity fixes. Items never shown have no labels, so their quality is unknown (exposure bias). Items shown in top positions receive more clicks regardless of relevance (position bias). Declined transactions never reveal whether they were fraudulent (selective labels). An agent trained on its own trajectories sees only the situations its current policy reaches. Recognizing the loop leads to concrete design elements: logging the propensity with which each action was chosen, reserving a small amount of randomized exploration, weighting training examples to correct for exposure, and evaluating new policies with causal experiments rather than only with historical data. Chapters 72, 78 and 96 develop these techniques.

The release interface needs equal care. A model is rarely deployable alone: it depends on feature definitions, embedding tables, approximate nearest-neighbour indexes built with a particular encoder, tokenizers, calibration maps, thresholds and business rules. If any of these changes without the others, the system can fail silently; a retriever whose query encoder is updated while the item index still holds embeddings from the previous encoder returns nonsense with no error. The unit of release should therefore be a **compatible bundle** of model, features, indexes, calibration and policy configuration, versioned together and rolled out and rolled back together.

### A model of the feedback loop

Two simple models explain what the loop does and why exploration and propensity logging are the standard remedies.

**Retraining against a moving target.** Let the data distribution depend on the deployed parameters, $z\sim\mathcal D(\theta)$, as when prices change demand, risk scores change who applies, or rankings change what is clicked. Retraining on the data produced by the current model is the iteration $\theta_{t+1}=\arg\min_\theta\mathbb E_{z\sim\mathcal D(\theta_t)}\ell(z;\theta)$, and its fixed points, models that are optimal for the data they themselves induce, are called **performatively stable** (Perdomo et al., 2020). Perdomo et al. prove that if the loss is $\gamma$-strongly convex in $\theta$ and $\beta$-smooth, and the distribution map is $\epsilon$-sensitive (moving $\theta$ by $\delta$ moves $\mathcal D(\theta)$ by at most $\epsilon\delta$ in Wasserstein distance), repeated retraining converges at a linear rate to a unique stable point when $\epsilon< \gamma/\beta$, and that it can diverge when $\epsilon\ge\gamma/\beta$. They also show that a stable point need not minimize the loss the model actually incurs once its own effect is taken into account. The smallest example is a squared loss with $z\sim\mathcal N(\mu_0+e\theta,1)$, for which retraining sets $\theta_{t+1}=\mu_0+e\theta_t$: it converges to $\mu_0/(1-e)$ when $\lvert e\rvert<1$ and diverges otherwise, and convergence slows as $e$ approaches 1. In a design review this is the question "does retraining settle down?", and the answer depends on how strongly the deployed model shifts its own data.

**Learning only from what is shown.** The second model is the selective-labels loop of a recommender. A policy shows one of $K$ items per request, observes a click or not, and updates the click-rate estimate of the shown item only. A **greedy** policy always shows the item with the highest estimate. The leader's estimate converges to its true rate, while every other item keeps the estimate it had when it was last shown. If the truly best item happened to start with an estimate below the leader's true rate, it is never shown again, and the error is permanent: no amount of further data corrects it, because the data are generated by the policy (Jiang et al., 2019, analyse such degenerate loops). Randomized exploration with logged propensities breaks the lock-in, and Thompson sampling, which shows each item with the posterior probability that it is the best, explores in proportion to remaining uncertainty.

The laboratory runs 20 items with true click rates drawn from a Beta(2, 38) distribution (mean 5%), each starting from 20 logged impressions, for 10,000 requests and 60 independent runs. The greedy policy loses 7.7% of the clicks the best item would have produced during those requests, and ends on a worse item in 40% of runs, so that its loss per request afterwards remains 7.6%. Epsilon-greedy with 5% uniform exploration spends 11.4% during learning, still ends on a worse item in 40% of runs, and keeps a 5.2% loss: 5% spread over 20 items is too little exploration per item. Thompson sampling spends the most while learning (12.6%) and ends on a worse item in only 15% of runs, with a remaining loss of 0.9%. Over a short horizon greedy looks best; over the life of a system the lock-in dominates. The same code shows retraining converging for sensitivities 0.5 and 0.9 (to 2 and 9.95, against stable points 2 and 10) and diverging for 1.1.

```python
# Feedback loop: a policy shows one of K items per request and learns only from what it shows.
fb_rng = np.random.default_rng(6802)
def fb_run(policy, K=20, T=10000, eps=0.05):
    ctr = fb_rng.beta(2, 38, K)                      # true click rates, mean 0.05
    clicks = fb_rng.binomial(20, ctr).astype(float)  # 20 logged impressions per item at launch
    shows = np.full(K, 20.0)
    reward = 0.0
    for t in range(T):
        if policy == 'greedy':
            a = int(np.argmax(clicks / shows))
        elif policy == 'eps':
            a = int(fb_rng.integers(K)) if fb_rng.random() < eps else int(np.argmax(clicks / shows))
        else:                                        # Thompson sampling with a Beta(1,1) prior
            a = int(np.argmax(fb_rng.beta(1 + clicks, 1 + shows - clicks)))
        c = fb_rng.random() < ctr[a]
        clicks[a] += c; shows[a] += 1; reward += c
    best = ctr.max()
    final = int(np.argmax(clicks / shows))
    return 1 - reward / (T * best), ctr[final] < best - 1e-12, 1 - ctr[final] / best
for policy in ['greedy', 'eps', 'thompson']:
    res = np.array([fb_run(policy) for _ in range(60)])
    print(f"{policy:8s}: reward lost in the first 10,000 requests {res[:,0].mean():.3f}, runs ending on a worse item "
          f"{res[:,1].mean():.2f}, loss per request of the item it now exploits {res[:,2].mean():.3f}")

# Repeated retraining when the deployed parameter shifts the data: z ~ N(mu0 + e*theta, 1),
# squared loss, so retraining sets theta <- mean of z = mu0 + e*theta.
for e in [0.5, 0.9, 1.1]:
    theta, mu0 = 0.0, 1.0
    for _ in range(50):
        theta = mu0 + e * theta
    print(f"sensitivity e={e}: theta after 50 retrainings {theta:.3g}; stable point mu0/(1-e) = {mu0/(1-e):.3g}")
```

## Time scales: state versus weights

Different information changes at different speeds, and the speed determines where it should live. A user's age changes over years; their long-term taste over weeks; their current intent over seconds; the inventory of a product over minutes; a trending topic over hours. Putting all of these into model weights forces a choice between retraining constantly (expensive and risky) and responding slowly (inaccurate). A better division is

```math
\text{seconds}\enspace\to\enspace\text{online state},\qquad
\text{minutes to hours}\enspace\to\enspace\text{selected parameters},\qquad
\text{days}\enspace\to\enspace\text{global weights}.
```

Rapidly changing facts belong in **state** that the model reads at serving time: session features computed by a stream processor, counters in a key-value store, the current inventory, the documents retrieved for a language model. State can be updated in milliseconds, inspected and corrected directly, and its errors have a small blast radius. Parameters that need to adapt within hours (embeddings of new items, the bias terms of a fast-moving ranker, a calibration map) can be updated incrementally with validation. Global weights, which encode generalizable patterns, change on a slower, gated schedule. This principle answers many interview follow-ups. "How do you react to a breaking news event?" Through fresh state and retrieval, not by retraining the ranker. "How does a language model know today's prices?" Through tools and retrieval, not through weights. "Why not update the model every minute?" Because fast labels are noisy, delayed and policy-selected, and a bad update to global weights affects every request.

## The candidate funnel

When the action space is large, the cost of scoring every action with the best available model is prohibitive, and systems use a cascade. Let stage $k$ score $N_k$ candidates at a cost of $c_k$ operations per candidate and pass the best $N_{k+1}$ to the next stage. The cost of one request is

```math
C = \sum_k N_k\thinspace c_k,
```

and the cascade works because $c_k$ grows as $N_k$ shrinks. A catalogue of $N_0=5\times10^8$ items cannot be scored by a ranker costing $10^9$ floating-point operations per candidate: that would be $5\times10^{17}$ operations per request. Approximate nearest-neighbour retrieval (Chapter 82) reduces the catalogue to a few thousand candidates at a cost that is sublinear in $N_0$; a light pre-ranker reduces them to hundreds; the heavy ranker scores those; a re-ranker composes the final slate under diversity and policy constraints.

Each stage has a different objective. Retrieval optimizes **recall**: the probability that the items the final ranker would choose are among those retrieved. Ranking optimizes **ordering** among the retrieved candidates. Re-ranking optimizes the **slate** as a whole, enforcing constraints the per-item scores cannot express. The stages are coupled: a ranker cannot recover an item that retrieval dropped, so the recall of early stages bounds the quality of the system. The first question to ask when a ranking system misbehaves is therefore: was the correct candidate available to the stage that should have chosen it? If not, the failure lies upstream.

### Sizing the funnel

How many candidates should each stage pass on? Let $V(N_1,\dots,N_K)$ be the expected value of the final decision when stage $k$ keeps $N_k$ candidates, and let ranking cost $c_k$ per candidate. Maximizing $V-\sum_kc_kN_k$, or maximizing $V$ under a compute budget $\sum_kc_kN_k\le C$ with multiplier $\lambda$, gives the first-order conditions

```math
\frac{\partial V}{\partial N_k}=\lambda\thinspace c_k\qquad\text{for every stage }k,
```

so at the optimum the marginal value per unit of compute is equal across stages. Spending more on a stage whose marginal value per unit cost is below the others' is waste; this is the quantitative form of "find the binding stage". The condition is useful because $V$ is typically concave in each $N_k$: recall rises quickly and then saturates.

The saturation can be derived in a simple model. Let relevance be $r\sim\mathcal N(0,1)$ over $N_0$ items, let the retriever observe $s_1=r+\sigma_1Z$, and let it keep the $N_1$ items with the highest $s_1$. The most relevant item has relevance near $r^\ast\approx m_{N_0}$, the expected maximum of $N_0$ normals. It survives retrieval if its score exceeds the cut-off $t(N_1)$, the $1-N_1/N_0$ quantile of $s_1\sim\mathcal N(0,1+\sigma_1^2)$, so its recall is

```math
\mathrm{recall}(N_1)\approx1-\Phi\left(\frac{t(N_1)-r^\ast}{\sigma_1}\right),\qquad t(N_1)=\sqrt{1+\sigma_1^2}\thinspace\Phi^{-1}\left(1-\frac{N_1}{N_0}\right).
```

Because the Gaussian quantile changes only logarithmically with $N_1/N_0$, each tenfold increase of $N_1$ buys a roughly constant increment of recall while multiplying ranking cost by ten, which is why the marginal value per candidate falls by roughly an order of magnitude per decade of $N_1$.

The laboratory simulates 100,000 items, a retriever with $\sigma_1=1$ and a ranker with $\sigma_2=0.3$, over 200 trials. The measured recall of the single best item is 0.155, 0.305, 0.490, 0.680, 0.830 and 0.950 for $N_1=10$, 30, 100, 300, 1,000 and 3,000, against the formula's 0.199, 0.331, 0.518, 0.702, 0.870 and 0.960; the formula overstates recall by 0.01 to 0.04 because it replaces the best item's relevance by its mean. The relevance of the item finally shown rises from 3.731 to 4.249, and at $N_1=3{,}000$ it matches the 4.241 of running the ranker on every item, within Monte Carlo error. The slope of value against $N_1$ falls from $1.0\times10^{-2}$ per candidate between 10 and 30 to $3.9\times10^{-4}$ between 100 and 300, $6.9\times10^{-5}$ between 300 and 1,000 and $1.0\times10^{-5}$ beyond. With a ranking cost of $10^{-4}$ per candidate the best grid point is $N_1=300$, and with $10^{-3}$ it is 100, exactly where the slope crosses the cost, as the marginal condition predicts.

```python
from math import erf, sqrt
# Two-stage cascade: N0 items with relevance r ~ N(0,1). The retriever sees s1 = r + 1.0*noise and keeps
# the top N1; the ranker sees s2 = r + 0.3*noise and shows its top item.
cf_rng = np.random.default_rng(6803)
cf_N0, cf_s1, cf_s2, cf_trials = 100_000, 1.0, 0.3, 200
cf_grid = [10, 30, 100, 300, 1000, 3000]
cf_recall = {n: 0.0 for n in cf_grid}; cf_value = {n: 0.0 for n in cf_grid}; cf_ideal = 0.0
for _ in range(cf_trials):
    r = cf_rng.standard_normal(cf_N0)
    s1 = r + cf_s1 * cf_rng.standard_normal(cf_N0)
    s2 = r + cf_s2 * cf_rng.standard_normal(cf_N0)
    order = np.argsort(-s1); best = int(np.argmax(r))
    rank_of_best = int(np.where(order == best)[0][0])
    cf_ideal += r[np.argmax(s2)] / cf_trials                    # ranker applied to every item
    for n in cf_grid:
        kept = order[:n]
        cf_recall[n] += (rank_of_best < n) / cf_trials
        cf_value[n] += r[kept[np.argmax(s2[kept])]] / cf_trials
# Analytic recall of the single most relevant item: its retriever score r_best + s1*Z must exceed the
# (1 - n/N0) quantile of s1 ~ N(0, 1 + s1^2). Approximate r_best by its mean, E[max of N0 normals].
r_best = np.mean([cf_rng.standard_normal(cf_N0).max() for _ in range(200)])
def Phi(x): return 0.5 * (1 + erf(x / sqrt(2)))
def Phi_inv(p):
    lo, hi = -10.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if Phi(mid) < p else (lo, mid)
    return lo
print(f"ranker on all {cf_N0} items: mean relevance of the shown item {cf_ideal:.3f}")
for n in cf_grid:
    t = sqrt(1 + cf_s1 ** 2) * Phi_inv(1 - n / cf_N0)
    analytic = 1 - Phi((t - r_best) / cf_s1)
    print(f"N1={n:5d}: recall of best item {cf_recall[n]:.3f} (analytic {analytic:.3f}), "
          f"relevance of shown item {cf_value[n]:.3f}")
# Net value with a value of 1 per unit of relevance and a ranking cost c per candidate.
for c in [1e-4, 1e-3]:
    net = {n: cf_value[n] - c * n for n in cf_grid}
    print(f"cost {c:g} per candidate: best N1 on the grid {max(net, key=net.get)}")
# The marginal condition: the optimum lies where the slope of value against N1 crosses c.
for a, b in zip(cf_grid[:-1], cf_grid[1:]):
    print(f"slope of value between N1={a} and {b}: {(cf_value[b] - cf_value[a]) / (b - a):.1e} per candidate")
```

### Research on proxies, feedback and cascades

The ideas of this section have current research behind them, which a research-engineering interviewer may probe. Performative prediction (Perdomo et al., 2020) and its successors give conditions under which retraining converges and methods that optimize the performative risk directly. Degenerate feedback loops in recommenders were analysed by Jiang et al. (2019), who model user-interest dynamics together with the recommender's behaviour, separate the echo-chamber effect from the filter-bubble effect, and propose ways to slow the degeneration. Reward-model over-optimization was measured by Gao et al. (2022), who used a fixed "gold" reward model in place of humans and found that the gold reward of a policy optimized against a proxy follows smooth functional forms, different for best-of-$`n`$ sampling and for reinforcement learning, that eventually decline with optimization; and Kwa et al. (2024) show that a KL penalty does not prevent the failure when the reward error is heavy-tailed, while reporting that the reward models they measured appear light-tailed. These results are stated here from the papers' abstracts. Cascade design has a long literature in search and ads; the present section's derivation is the elementary version of the stage-wise optimization those systems perform.

## Comparing alternatives

Interviewers often ask "which is better, A or B?": batch or online inference, a gradient-boosted tree or a neural network, a single model or a cascade, retrieval or fine-tuning. The answer is a comparison along six dimensions, followed by a choice under stated assumptions. Ask what each alternative **optimizes** or can represent; what it **costs** in latency, compute, memory and engineering; how **fresh** its outputs can be; what **data** it requires; how it **fails** and with what blast radius; and under which **conditions** it wins.

Take batch versus online inference. Batch inference precomputes predictions for all users or items on a schedule and stores them for lookup. It amortizes computation efficiently, tolerates slow models, and makes serving a key-value read, but its predictions are as stale as the last batch and it wastes computation on users who never arrive. Online inference computes predictions at request time. It can use the current session and context, and computes only what is requested, but it must meet a latency budget, scale with peak traffic, and handle dependency failures on the request path. The answer is not "online is better". It is: if relevance depends mainly on slowly changing preferences, precompute daily; if what the user did in the last minute materially changes what they want, use online ranking; and in most large systems, combine them, with precomputed candidates and embeddings plus an online ranker that reads session features. The interviewer is checking whether the choice follows from a stated property of the problem.

## Running a 45–60 minute interview

Time is the scarcest resource in the interview, and a plan prevents two common failures: spending twenty minutes on requirements, and reaching the end with an architecture but no discussion of data, evaluation or failure. A schedule that works for most prompts is the following.

**Minutes 0–5: frame the problem.** Restate the task as a decision system ("I'll treat this as choosing a slate of items for the home page from a catalogue of hundreds of millions, under a page-load latency budget"). Ask the questions that change the design: the objective and its guardrails, the scale, the latency and freshness requirements, the available signals, any hard constraints such as privacy or regulation. When the interviewer leaves numbers open, propose reasonable values and say they are assumptions; a strong candidate moves forward under uncertainty rather than asking for every number. State the primary metric, the proxy you will train on, and the guardrails.

**Minutes 5–15: skeleton and one estimate.** Draw the main components end to end, offline and online, with only a few boxes. Do one or two capacity calculations that drive the architecture: requests per second at peak, candidate-scoring operations per second, the memory of an embedding table or of a model's weights and key–value cache. State one architectural thesis early, for example "I'll spend expensive computation only after reducing the candidate set" or "authorization stays outside the model". The interviewer now knows the plan and can steer.

**Minutes 15–35: deep dives.** Go deeper where the problem is hardest, or where the interviewer points. For most product systems, that is data and labels (where examples come from, how they are joined without leakage, how biases from the feedback loop are handled), then the models of each stage (features, loss, architecture, how they are validated), then serving (where each computation runs, caching, how latency is met). For infrastructure systems, it is parallelism, state, scheduling and the dominant bottleneck.

**Minutes 35–50: evaluation, launch and failure.** Describe offline evaluation and the online experiment that decides a launch, including the randomization unit and guardrails. Describe the rollout (shadow, canary, ramp) and rollback. Walk through what happens when each important dependency fails, and how monitoring detects data drift, prediction drift and silent breakage.

**Minutes 50–60: extensions and summary.** Address the interviewer's perturbations, mention what you would do with more time (cold start, multi-region, privacy, long-term effects), and summarize the design in a few sentences that connect the requirements to the main choices.

Throughout, signpost ("I'll first cover the data path, then the models"), check in at transitions ("Would you like me to go deeper on retrieval or move to serving?"), and keep the diagram current. The drawing is a shared map of the conversation; boxes should be labelled with what they do, and arrows with what flows along them.

## Responding to perturbations

After the skeleton is agreed, the interview often becomes a sequence of perturbations. Each tests whether you can locate the binding constraint instead of redesigning from scratch.

When told that **traffic grows tenfold**, ask which resource saturates first: candidate-scoring compute, feature-store reads, the fan-out to index shards, accelerator memory for key–value caches, network bandwidth. Then scale that resource specifically: more replicas behind a load balancer for stateless scoring, more shards or replicas for the index, caching for repeated reads, larger batches where latency allows.

When told that **latency is too high**, decompose the request path into stages and measure each at the percentile that matters. A slow p99 is often caused by queueing, a straggler among parallel calls, or a cold cache, not by the model. Only after the dominant stage is known does it make sense to shrink a model, reduce candidates, or precompute.

When told that **quality dropped**, trace the stages: did retrieval recall fall, did a feature go stale or change definition, did the score distribution shift, did a policy rule change, did the traffic mix change? Retraining is the last resort, because a model retrained on corrupted data reproduces the corruption.

When told that **costs doubled**, attribute cost to components (data processing, feature serving, model inference, storage, external tools), compare each component's marginal cost with its marginal contribution to the objective, and remove or cheapen computation that does not pay for itself.

When told that **the system occasionally does something catastrophic**, ask whether a deterministic layer can prevent the catastrophic action from being committed. If it can, add containment: hard constraints, confirmation steps, rate limits, rollback. If it cannot, restrict deployment. Rare catastrophes must not be averaged against mean improvements.

When told that **there are no labels**, ask why: labels may be delayed (fraud chargebacks arrive weeks later), censored (declined transactions never resolve), expensive (expert annotation), subjective (helpfulness), or rare (a few incidents a year). Each cause has a different remedy: proxies and survival models for delay, exploration for censoring, active learning for expense, multiple raters and calibration for subjectivity, synthetic and adversarial data for rarity.

When told that **the system is stale**, ask what is stale: the catalogue, the inventory, user state, embeddings, model weights. Each lives on a different time scale and has a different refresh mechanism. "Retrain more often" is rarely the right first answer.

## Calibrating to seniority

The same prompt is answered differently at different levels, and it helps to know what pushes an answer up. A **mid-level** answer names the main services, chooses a reasonable model, mentions a database, a cache and monitoring, and is correct but shallow. A **senior** answer adds the arithmetic that sizes the system, the candidate cascade and its recall constraint, the semantics of labels and point-in-time correctness, the release and rollback process, calibration where probabilities feed decisions, feedback loops, distributed failure modes, and explicit trade-offs; the candidate can defend why each component exists. A **staff-level** answer sees systems interacting with systems: platform boundaries shared by many teams, multi-tenant isolation, interference between experiments in a marketplace or social network, migrations, cost attribution, blast radius, and the multiple time scales at which the system adapts. A **research-level** answer, expected in strong research-engineering interviews, additionally asks where the statistical assumptions fail, how the evaluation itself may be biased, where better modelling genuinely helps and where it cannot (missing information is not recovered by a larger model), how data should be acquired to answer the open question, and how learned, causal, deterministic and optimization components should be combined.

## A worked opening: recommendations on an e-commerce home page

The prompt is "Design the recommendation system for the home page of a large online store." What follows is what the first fifteen minutes might sound like, with the reasoning made explicit.

*Framing.* "The decision is a ranked slate of about 50 products for each home-page load. I'll assume the primary objective is purchases net of returns over the following weeks, with clicks and add-to-cart events as proxies, and guardrails on page latency, return rate, and the share of impressions given to new items. Hard constraints: only in-stock, eligible, policy-compliant items; respect user privacy settings."

*Scale.* "I'll assume 100 million daily active users with about five home-page loads each, so $5\times10^8$ requests per day, or about 5,800 per second on average. With a peak-to-average ratio of three, I'll design for about 17,000 requests per second. The catalogue has 500 million products. The home page must render in under 200 ms at p99, of which the recommendation service gets about 100 ms."

*Architecture thesis.* "Scoring 500 million items per request is impossible, so I'll use a cascade: several retrievers produce about 2,000 candidates, a light ranker keeps 500, a heavy ranker orders them, and a re-ranker composes the slate with diversity and business rules. Precomputed item embeddings and an approximate nearest-neighbour index make retrieval cheap; session features computed by a stream processor give the ranker the user's last few minutes of behaviour."

*One estimate.* "If the heavy ranker costs about $10^9$ floating-point operations per candidate, which is plausible for a transformer-based ranker over a user's history, then 500 candidates per request cost $5\times10^{11}$ operations, and at 17,000 requests per second that is $8.5\times10^{15}$ operations per second. An accelerator with about $10^{15}$ dense BF16 operations per second that sustains 30% utilization on small inference batches delivers $3\times10^{14}$, so I need about 30 accelerators at peak, plus headroom for failures and growth, perhaps 45. That is affordable, which tells me the cascade sizes are reasonable. Item embeddings at 128 dimensions in 16-bit precision take $5\times10^8\times128\times2\approx128$ GB, which must be sharded across index servers. Logging 50 impressions of about 200 bytes per request is $5\times10^8\times50\times200=5$ TB per day."

*Next steps.* "I'd like to go deeper on how training examples are built, because impressions are position-biased and products never shown have no labels, then on the ranker's objective, then on serving and failure handling." From here the interview proceeds through the deep dives of Chapter 78.

Notice what this opening does not contain: no model architecture details, no technology brand names, no list of every possible feature. It establishes the decision, the scale, the constraint that forces the cascade, a quantitative check, and a plan.

## A worked opening: an infrastructure prompt

The prompt is "Design the system that generates training experience for a robot manipulation policy using thousands of simulated environments." There is no request path and no feature store, so the product sequence does not fit. The infrastructure sequence does.

*Workload.* "The learner consumes batches of trajectories and produces new policy weights. Actors run the current policy in simulators and produce trajectories. I need the throughput of experience to match what the learner consumes at the allowed staleness."

*Scale.* "Suppose the learner processes batches of 4,096 transitions per step at two steps per second, so it consumes about 8,200 transitions per second. If a simulator produces 50 transitions per second on one CPU core including rendering, I need about 160 cores of simulation at a replay ratio of one, more if I want fresher or more diverse data, and the policy inference for actors either runs on CPU for small policies or is batched on a few accelerators."

*Architecture thesis.* "I'll separate environment execution, actor inference, trajectory storage and the learner, because they have different resource profiles: simulators are CPU-bound and sometimes hang, inference is batched accelerator work, storage is I/O, and the learner is a synchronous distributed job. Every trajectory records the policy version that generated it, so the learner can measure and bound policy lag."

*Failure.* "Simulators crash and hang; a supervisor restarts them and discards partial episodes. A slow actor must not stall the learner, so trajectories flow through a bounded queue with backpressure. Policy publication is versioned and atomic, so an actor never runs half of an update."

The same discipline produced a different architecture, which is the point of the method.

## Common traps

The following table collects mistakes that interviewers deliberately invite. Recognizing them quickly is a large part of interview performance.

| Tempting statement | Better response |
|---|---|
| "Just use a bigger model." | Find the bottleneck first: missing information, retrieval recall, constraints, policy, or execution. A larger model cannot use information it is not given. |
| "The model with the highest AUC wins." | If the scores feed economic decisions, calibration and expected cost matter; AUC ignores both. |
| "An item that was shown but not clicked is a negative; an item never shown is a negative." | Unclicked impressions are weak negatives confounded by position; unshown items are unlabeled, because exposure was chosen by the policy. |
| "Observed sales equal demand." | Not when items were out of stock: sales are censored demand. |
| "Multiply predicted CTR and predicted CVR." | Only if the conversion model is conditional on a click and both are calibrated on the same population. |
| "A user-level A/B test always works." | Not when treatment affects control through shared inventory, auctions, social networks or supply; use cluster, switchback or geographic designs. |
| "The model can enforce authorization." | Authorization must be deterministic and outside the model. |
| "A timeout means the action failed." | The outcome is unknown; reconcile before retrying non-idempotent actions. |
| "Low GPU utilization means the GPUs are slow." | Check the input pipeline, network, embedding lookups and synchronization first. |
| "Dense retrieval replaces lexical search." | Exact identifiers, names and structured constraints still need lexical or structured retrieval; hybrids are usually best. |
| "Train on the latest data only." | Replay older data to avoid forgetting and feedback-loop collapse. |
| "The benchmark average improved, so release." | Inspect slices, tails and severe regressions; averages hide rare catastrophic failures. |
| "Migration means switching the endpoint." | Schemas, state, indexes, training data and rollback must all be compatible. |

## Implementation laboratory

The laboratory makes three ideas of the chapter concrete: ranking by a proxy versus ranking by the objective, decision regions derived from costs and the damage done by miscalibration, and a candidate-funnel budget.

```python
import numpy as np
rng = np.random.default_rng(0)

# 1. Ranking by click probability versus by purchase probability.
# Each item has a click propensity and a purchase-given-click rate; "clickbait" items
# have high click rates and low purchase rates.
n_items, slate = 10_000, 50
p_click = rng.beta(2, 20, n_items)
p_buy_given_click = rng.beta(2, 30, n_items)
clickbait = rng.random(n_items) < 0.1
p_click[clickbait] = np.minimum(2.5 * p_click[clickbait], 0.95)
p_buy_given_click[clickbait] *= 0.2
p_buy = p_click * p_buy_given_click
by_ctr = np.argsort(-p_click)[:slate]
by_buy = np.argsort(-p_buy)[:slate]
for name, top in [("rank by CTR", by_ctr), ("rank by purchase", by_buy)]:
    print(f"{name:18s} CTR={p_click[top].mean():.3f}  purchases/impression={p_buy[top].mean():.4f}"
          f"  clickbait share={clickbait[top].mean():.2f}")
assert p_buy[by_buy].mean() > p_buy[by_ctr].mean() and p_click[by_ctr].mean() > p_click[by_buy].mean()
```

```python
# 2. Fraud decisions: approve / challenge / decline regions from costs, and the cost of
# miscalibration. Costs per transaction: L = loss if fraud approved, c = cost of declining a
# legitimate customer, f = friction of a challenge for a legitimate user, r = share of fraud
# stopped by the challenge.
L, c, f, r = 200.0, 10.0, 1.0, 0.8

def expected_costs(p):
    return np.stack([p * L,                         # approve
                     p * (1 - r) * L + (1 - p) * f, # challenge
                     (1 - p) * c])                  # decline

grid = np.linspace(0, 1, 100_001)
best = expected_costs(grid).argmin(axis=0)
edges = grid[1:][np.diff(best) != 0]
print("approve below p = %.4f, challenge until p = %.4f, decline above" % tuple(edges))
# Analytic boundaries: approve/challenge where pL = p(1-r)L + (1-p)f -> p = f/(rL+f);
# challenge/decline where p(1-r)L + (1-p)f = (1-p)c -> p = (c-f)/((1-r)L + c - f).
p1 = f / (r * L + f); p2 = (c - f) / ((1 - r) * L + c - f)
assert abs(edges[0] - p1) < 1e-4 and abs(edges[1] - p2) < 1e-4

# A population of transactions with true fraud probabilities; compare the cost of deciding
# with calibrated scores versus scores that are twice too large (capped at 1).
p_true = np.clip(rng.beta(0.3, 30, 1_000_000), 0, 1)
def realized_cost(scores):
    action = expected_costs(scores).argmin(axis=0)
    return expected_costs(p_true)[action, np.arange(len(p_true))].mean()
calibrated = realized_cost(p_true)
overconfident = realized_cost(np.minimum(2 * p_true, 1))
print(f"cost per transaction: calibrated {calibrated:.4f}, overconfident x2 {overconfident:.4f}")
assert overconfident > calibrated
```

```python
# 3. A candidate funnel: compute per request and accelerators needed at peak.
stages = [  # (name, candidates scored, FLOPs per candidate)
    ("ANN retrieval (amortized)", 2_000, 2e4),
    ("light ranker", 2_000, 1e6),
    ("heavy ranker", 500, 1e9),
    ("re-ranker (slate)", 50, 1e7),
]
peak_qps, effective_flops_per_accelerator = 17_000, 0.3e15
per_request = sum(n * c for _, n, c in stages)
for name, n, cost in stages:
    print(f"{name:26s} {n:6d} x {cost:8.0e} = {n*cost:9.2e} FLOPs ({n*cost/per_request:6.1%})")
accelerators = per_request * peak_qps / effective_flops_per_accelerator
print(f"per request {per_request:.2e} FLOPs; accelerators at peak = {accelerators:.1f}")
brute_force = 5e8 * 1e9
print(f"heavy ranker on the whole catalogue: {brute_force:.1e} FLOPs per request "
      f"({brute_force/per_request:.0e} times the cascade)")
assert 25 < accelerators < 35
```

The first block shows that ranking by predicted CTR fills the slate entirely with clickbait: it more than doubles CTR (0.64 against 0.26) while producing about one-sixth of the purchases per impression (0.008 against 0.043) of ranking by the purchase estimate. The second recovers the analytic decision boundaries, $p_1=f/(rL+f)\approx0.006$ and $p_2=(c-f)/((1-r)L+c-f)\approx0.18$, and shows that doubling every probability raises the realized cost per transaction by about 6% (from 0.88 to 0.94), because it moves the challenge and decline boundaries to half their intended probabilities. The third confirms the estimate of the worked opening: about 28 accelerators at peak, dominated by the heavy ranker, whereas scoring the catalogue with the heavy ranker would cost about a million times more.

## Interview questions with model answers

**"Design a recommendation system. Where do you start?"** With the decision and the objective, not the model: what is being recommended, on which surface, to optimize what (with which proxies and guardrails), at what scale and latency, with what signals. Then a skeleton: retrieval, ranking and re-ranking, offline training from logged exposures and outcomes, online serving with fresh session state. Then one capacity estimate, and a plan for the deep dives.

**"Why separate the model from the decision policy?"** Because they change at different speeds and have different correctness requirements. The model estimates uncertain quantities and is retrained from data; the policy encodes hard constraints that must hold exactly and business trade-offs that product owners adjust. Mixing them makes constraints probabilistic and makes business changes require retraining.

**"Your model's offline AUC improved by two points. Do you ship it?"** Not on that evidence alone. AUC measures ranking on historical, policy-dependent data; it ignores calibration, which matters when scores feed thresholds or auctions; and offline gains often fail to transfer because the logs do not cover what the new model would show. I would check calibration and slices, run a shadow deployment for operational safety, and launch through an online experiment measured on the primary metric and guardrails.

**"When would you choose batch prediction over online prediction?"** When the inputs that matter change slowly relative to the batch interval, when the set of entities to score is bounded, and when cost or model latency makes online scoring hard. When recent context changes what is relevant, use online scoring, usually with precomputed candidates and embeddings to keep it cheap.

**"What is the most common cause of a model that is excellent offline and poor online?"** Training–serving skew and leakage are the first suspects: features computed differently online and offline, or training features that used information unavailable at decision time. Then policy-dependent evaluation data, a mismatch between the offline metric and the online objective, and changed user behaviour.

**"How do you handle an interviewer who keeps changing the requirements?"** Treat each change as a perturbation of the binding constraint: identify which assumption broke, which resource or component it affects, and change that part. Redrawing the whole design suggests that the original design was not understood.

## Hard interview questions with worked answers

**Q1 (decision theory). "Derive the decision regions of a fraud system with approve, challenge and decline actions, and explain what happens if the model's probabilities are miscalibrated."** With fraud probability $p$, approved-fraud loss $L$, false-decline cost $c$, challenge friction $f$ and challenge stop rate $r$, the expected costs are $pL$ (approve), $p(1-r)L+(1-p)f$ (challenge) and $(1-p)c$ (decline). Each is linear in $p$, so the minimum is a piecewise-linear concave function and the optimal action changes at most twice as $p$ increases. Equating costs gives the boundaries $p_1=f/(rL+f)$ between approve and challenge and $p_2=(c-f)/((1-r)L+c-f)$ between challenge and decline, valid when $p_1< p_2$; otherwise challenge is never optimal and the rule reduces to the two-action threshold $c/(c+L)$. The boundaries are expressed in true probability. A miscalibrated model applies them to a distorted score $s=g(p)$, which is equivalent to applying boundaries $g^{-1}(p_i)$ to the true probability. If $g(p)=2p$, the effective boundaries halve, so the system challenges and declines more legitimate customers than intended. Ranking metrics are invariant to monotone $g$ and cannot detect this, so calibration must be monitored separately, by segment, because miscalibration often differs between regions or merchants.

**Q2 (feedback loop). "Your recommendation model is retrained daily on the previous day's logs. Over months, the share of impressions going to the top 1% of items rises steadily, and new items rarely gain traction. Explain the mechanism and what you would change."** The model learns from outcomes of items it chose to show. Items it ranks highly receive impressions and therefore labels and features (counts, embeddings) that make them easier to rank highly again; items it ranks low receive few impressions, so their estimates stay uncertain and conservative. The training distribution narrows toward the model's own preferences, a positive feedback loop. Remedies operate on the loop: reserve a small randomized or uncertainty-driven exploration budget so that all items receive some exposure (Chapter 31); log propensities and weight training examples to correct for exposure; give new items content-based embeddings so they can be retrieved without interaction history; add a guardrail on item-coverage metrics; and measure the effect with a long-running holdout, because short experiments undercount loss of discovery.

**Q3 (cascade). "Retrieval returns 1,000 candidates with recall 0.9 for the items the ranker would choose from the full catalogue. Someone proposes doubling the ranker's size instead of improving retrieval. How do you decide?"** Quantify the ceiling. With recall 0.9, in about 10% of requests an item the full-catalogue ranker would have chosen is absent, and no ranker improvement can fix those requests. Measure the online value of the missing items (for example, by occasionally scoring a larger candidate set offline with the same ranker and comparing the best achievable slates), compare it with the expected gain of the larger ranker on the retrieved set, and compare costs: doubling the ranker doubles the dominant cost of the request, whereas increasing retrieval to 2,000 candidates raises light-ranker cost and index lookups. The decision follows from marginal value per unit of cost, measured, not assumed.

**Q4 (time scales). "A news app's recommendations miss breaking stories for an hour. The team proposes retraining the ranker every five minutes. What do you propose instead?"** Retraining every five minutes changes global weights on a small, noisy, policy-selected sample, which risks instability, and still requires the story to accumulate interactions. Breaking stories are new items, so the bottleneck is likely retrieval and features, not ranker weights. Add a fresh-content retriever that indexes new stories within seconds using content embeddings, compute real-time engagement counters in a stream processor and feed them to the ranker as features, and give new items an exploration budget. Then fresh information enters through state, which can change in seconds with a small blast radius, while the ranker is retrained on its normal schedule.

**Q5 (proxy optimization). "Your team launched the variant with the best of twenty offline proxy scores; it was 4% better offline and 1% better online. Was the online test broken?"** Not necessarily, and the size of the gap is informative. Selecting the best of twenty noisy estimates inflates the winner's measured gain (the optimizer's curse): with proxy gain $U=V+\varepsilon$, the expected true gain of the winner is $\rho^2$ times its measured gain, where $\rho$ is the correlation between proxy and true gains across past launches. A ratio of one quarter corresponds to $\rho\approx0.5$, which is plausible for an offline proxy of an online metric. Check it against history: regress past online deltas on offline deltas. If the slope is near 0.25, the launch behaved as expected and future offline gains should be shrunk by that factor before they are promised. If the slope is much higher and only this launch fell short, look for interference, novelty or a population mismatch. If the variants were found by aggressive search against a learned proxy, inspect the top of the proxy ranking for exploits, because heavy-tailed proxy errors make the most optimized candidates the least trustworthy.

**Q6 (funnel sizing). "Ranking costs are up 40% because the retriever now returns 2,000 candidates instead of 500. How do you decide whether that was worth it?"** Measure the marginal value of the extra candidates: the change in the final metric (recall of items the ranker would choose from the full catalogue, or online value per request) between 500 and 2,000, divided by the extra ranking cost. Compare it with the marginal value per unit cost of the other places the money could go: a larger ranker, more features, another retriever. At the optimum these marginal ratios are equal. Recall typically rises by a roughly constant amount per tenfold increase in candidates, so going from 500 to 2,000 buys much less than going from 50 to 200. If the gain is small, spend the compute on a better retriever (which moves the whole recall curve up) or on a pre-ranker that cuts 2,000 to 500 cheaply.

## Exercises

**Exercise 68.1.** A video platform ranks by predicted probability of a click. The average watch time after a click is 40 seconds for one class of videos and 6 minutes for another, with click probabilities 0.12 and 0.05. Which class produces more watch time per impression, and what should the ranking score be?

*Solution.* Expected watch time per impression is $0.12\times40=4.8$ seconds for the first class and $0.05\times360=18$ seconds for the second. The second produces nearly four times more. If watch time is the objective (or a proxy for it), rank by $\hat p(\text{click})\thinspace\hat{\mathbb E}[\text{watch time}\mid\text{click}]$, with guardrails, because pure watch time also has failure modes (it rewards long, low-quality content).

**Exercise 68.2.** In the two-action fraud problem, approving fraud costs $L=80$ USD and declining a legitimate customer costs $c=4$ USD. What is the decline threshold? If a model's scores satisfy $s=\sqrt{p}$, what threshold should be applied to the scores?

*Solution.* $p^\star=c/(c+L)=4/84\approx0.048$. Because $s=\sqrt p$ is increasing, decline when $s>\sqrt{0.048}\approx0.218$. Applying the probability threshold 0.048 directly to $s$ would decline transactions with $p>0.0023$, about twenty times too aggressive.

**Exercise 68.3.** A service has 200 million daily active users who each open the app eight times a day; each open triggers a ranking request. Peak traffic is 2.5 times the average. How many requests per second must the ranking service handle at peak?

*Solution.* $2\times10^8\times8=1.6\times10^9$ requests per day, $1.6\times10^9/86{,}400\approx18{,}500$ per second on average, about 46,000 at peak.

**Exercise 68.4.** A cascade has three stages that score 10,000, 1,000 and 100 candidates at costs of $10^4$, $10^7$ and $10^9$ operations per candidate. Which stage dominates the cost? If the last stage could be removed by making the second stage 10 times more expensive, would that be cheaper?

*Solution.* The costs are $10^8$, $10^{10}$ and $10^{11}$; the last stage dominates with $1.1\times10^{11}$ total. Making stage two cost $10^8$ per candidate gives $10^{11}$ for stage two and removes $10^{11}$ from stage three, so the totals are $1.0001\times10^{11}$ against $1.101\times10^{11}$: slightly cheaper, but the quality question (whether a stage-two model at $10^8$ per candidate ranks as well as the $10^9$ model on the top 100) decides.

**Exercise 68.5.** List three hard constraints and three utility terms for an agent that books travel for users, and say which components enforce each.

*Solution.* Hard constraints: the agent may only spend within the user's approved budget; it may only book with payment methods the user authorized; it must obtain explicit confirmation before a non-refundable purchase. These are enforced by deterministic services (a policy gateway and the booking service) that check every proposed action. Utility terms: match to the user's stated preferences (time, price, airline), total cost, and probability of disruption (tight connections). These are estimated by models and combined by the planner. The model proposes; the gateway authorizes; the booking service commits.

**Exercise 68.6.** An interviewer says, "Your design works, but now user data cannot leave the user's country." Which parts of a recommendation design change?

*Solution.* Logging, training data and feature stores must be regional, so training happens per region or with techniques that move only aggregated or privacy-protected information (Chapter 87); global models trained on pooled data are replaced by regional models or by federated or aggregated updates. Serving must route requests to the user's region, and caches and indexes containing personal data must stay there. Item-side artifacts that contain no personal data, such as content embeddings, can still be shared. Evaluation and monitoring must also respect the constraint.

**Exercise 68.7.** A proxy's correlation with the true value of candidates is $\rho=0.6$, with Gaussian errors. The best of 1,000 candidates by the proxy is launched. As a fraction of what an oracle would obtain, what true value do you expect, and by what factor does the winner's proxy score overstate its expected true value?

*Solution.* The expected true value of the proxy winner is $\rho\thinspace m_n$ against the oracle's $m_n$, so 60% of the oracle's. The proxy score overstates the winner's expected true value by $1/\rho^2\approx2.8$ times, in the units in which the proxy is scaled to the true value.

**Exercise 68.8.** Retraining sets $\theta_{t+1}=\mu_0+e\theta_t$. With $\mu_0=1$ and $e=0.9$, how many retrainings bring $\theta$ within 1% of the stable point, starting from zero?

*Solution.* The stable point is $\theta^\ast=10$, and the error shrinks by the factor $e$ each retraining: $\lvert\theta_t-\theta^\ast\rvert=10\times0.9^t$. Requiring $10\times0.9^t\le0.1$ gives $t\ge\ln100/\ln(1/0.9)\approx43.7$, so 44 retrainings. A model that changes its own data strongly takes many cycles to settle, and every cycle in between is a different model in production.


## Worked decision, capacity, and release contracts

### Turn an ambiguous request into a decision contract

Start with the user and the decision. For a feed, the decision is an ordered slate under eligibility and repetition constraints. For a fraud service, it may be allow, block, or review a transaction before a deadline. For an assistant, it may be answer, retrieve, request clarification, or invoke a tool. These actions have different consequences and observation mechanisms. Predicting an accurate probability is useful only insofar as it improves the decision under those consequences.

Write the entity, decision time, candidate action set, optimization horizon, hard constraints, and baseline. Ask whether the task needs personalization, real-time adaptation, or generation at all. For a new product, a deterministic rule or batch retrieval baseline can expose whether the labels and measurement are sound before a complex model obscures them. Specify excluded scope: a ranking service may depend on an identity service without owning account creation. This is ordinary boundary definition, not an excuse to ignore a dependency's failure.

A metric has a unit and a denominator. Clicks per impression, satisfied sessions per eligible session, and retained users per randomized user are not interchangeable. Optimizing short-term click rate can favor repeated exposure to a few items, delay content discovery, and alter future training data. State a primary outcome and separate hard constraints or guardrails, such as a latency target, an unsafe-exposure ceiling, a minimum seller opportunity, or a review-queue budget. A weighted score encodes a trade-off; it does not automatically enforce a hard constraint. For long-term objectives, distinguish the immediate proxy from the outcome and explain how the proxy is audited.

An interview answer becomes concrete when it gives one feasible baseline and one upgrade justified by a measured bottleneck. Avoid listing every possible model before deciding what the system needs. If the task has no historical labels, explain whether you will use human annotation, rules, pretrained representations, exploration, or a pilot. Each choice changes both the learning problem and the data pipeline.

### Derive scale, latency, availability, and cost separately

Suppose a search product receives 20 million queries daily. The average rate is $20\times10^6/86400\approx231.5$ queries/s. A hypothetical eight-times daily-average peak is about 1,852 queries/s; provision an explicit 2,000-query/s design point rather than treating the daily average as peak. At 500 ranker candidates per query, that is one million candidate scores per second. A 96-value float32 feature vector is 384 bytes per candidate, implying 384 MB/s of raw feature values before keys, metadata, replication and protocol overhead. Reusing user and context features across candidates changes this volume; the system should not fetch the same user vector 500 times.

Now define an end-to-end deadline, for example 120 ms. Allocate budgets to request validation, retrieval, features, ranking, policy checks and network overhead. Independent parallel work contributes the maximum of its branch times; sequential work contributes a sum. The 99th percentile of a sum is not generally the sum of component 99th percentiles. One conservative allocation is to require each of four sequential stages to meet its budget with failure probability at most .0025. A union bound then limits any stage-budget violation to .01, without independence. This is sufficient, often conservative, and different from measuring the actual combined latency distribution.

Fanout changes tails. If 16 independently required shards each meet a deadline with probability .99, all meet it with probability $.99^{16}\approx.851$. Correlated failures can be worse or have a different shape. Decide whether partial retrieval can produce a useful result, whether a redundant replica can answer, and how a late branch is cancelled. Hedging can improve some tails but multiplies work during overload unless bounded. A shard timeout should not turn an otherwise usable result into an empty response by accident.

Queue stability requires offered work below sustainable service capacity. A worker processing one request in a mean 20 ms has nominal rate 50/s under that model. At 2,000/s, 40 workers is the saturation boundary, not a safe deployment. At target utilization .6, the arithmetic gives $\lceil2000/(50\cdot.6)\rceil=67$ workers, before failure reserve and workload variability. Benchmark the real batching and service-time distribution; mean latency alone cannot establish a tail target. Little's law $L=\lambda W$ relates steady-state mean in-flight work, arrival rate and time in system, with consistent population and units. It is not a formula for p99.

Availability is also a dependency calculation. A required online feature store, ranker and policy service form a serial availability chain; correlated regional failure makes multiplying independent probabilities unjustified. Design explicit fallbacks: cached eligible candidates, a nonpersonalized ranker, stale-but-bounded features, or rejection for actions that cannot be safely approximated. Quantify how much useful behavior remains. Capacity during a region failure depends on traffic redistribution and data locality, not just the number of spare replicas.

Cost per successful outcome includes retrieval CPU, accelerator time, storage, network, annotation, human review and wasted retries. Compare models at matched quality or matched cost. A faster model that increases retries or generates more tokens can cost more per completed task. State hypothetical prices as variables or dated inputs; do not convert a synthetic example into a claim about current cloud pricing.

### The data plane needs reproducible state

Log an immutable decision record with a request identifier, event time, model bundle, eligibility policy, chosen action or slate, candidate set where feasible, action probabilities for randomized decisions, and references to the feature state. Record feedback separately and join it by stable identifiers. A user clicking twice is different from a retry delivering the same click twice. Define event identity and deduplication scope before counting labels. For very large candidate sets, sampled logging may be necessary, but preserve the sampling probability and recognize which future evaluations become impossible.

The training example's features must be those available at its historical decision time. Chapter 65 explains the two-clock distinction: event occurrence time and ingestion or availability time. A late event can have an old event time but still be unavailable to the original prediction. Revisions require an ordering rule, and backfills must not overwrite the evidence needed to reconstruct the original feature. A reproducible dataset manifest records input snapshots, transformation versions, cutoff rules, label maturity, sampling policy and split membership. A list of SQL text without pinned inputs is not a reproducible dataset.

A feature store is useful when it provides these contracts, rather than just two copies of a table. Offline and online transformations should share a specification and validation cases. The online path needs defaults, timeouts, freshness bounds, key/schema versions, and an owner. Missing because a source failed is different from legitimately absent; encode missingness and monitor its reason. A default of zero can be harmless for a centered dense feature and catastrophic for a monetary amount. Separate feature retrieval availability from feature semantic correctness.

For delayed outcomes, label an example negative only after its specified observation horizon, or explicitly model censoring. If conversion is measured within seven days, an exposure from yesterday is not a completed negative. A training cutoff needs seven-day maturation plus ingestion allowance. A survival formulation can use incomplete follow-up under its assumptions; dropping unfinished cases changes the sampled population and may bias the estimate. Deletions and privacy changes need propagation into derived stores, training eligibility, evaluation sets and caches according to the system's stated retention policy.

![An atomic release bundle binds preprocessing, model, index, policy, and schema before traffic is routed to it.](../../ml-interview-book/diagrams/integrated-release-bundle.pdf)

### A release is a compatible bundle, not one weight file

A ranking model trained against one categorical vocabulary cannot safely consume another vocabulary merely because both tensors have the same width. A retrieval encoder and an ANN index must agree on embedding space, normalization and similarity metric. A score calibration layer is specific to a model and population. Define an immutable release bundle containing preprocessing, schema, encoder, ranker, calibration, index, policies, and relevant configuration. Give it an identifier and content hashes. Validate a compatibility matrix before exposing it to traffic.

Training orchestration then becomes a state machine: validate data, train a candidate, evaluate, register artifacts, pass release gates, stage dependencies, warm serving, route traffic, and monitor. Every transition needs an owner, retry semantics and an auditable result. A checkpoint is a recoverable training state including optimizer, schedule, data position, random state and sharding metadata as required; Chapters 41–43 derive this in detail. A model registry records provenance and approval evidence; it does not by itself prove the data were eligible or the model is safe.

For a two-tower retrieval update, build a new item index with the new item encoder and publish the matching query encoder as one versioned bundle. Keep the old complete bundle until rollback is no longer needed. A mixed rollout that sends new query embeddings to the old index may degrade recall without any service exception. Run exact retrieval on a controlled small corpus as a diagnostic reference, and measure full-corpus ANN recall separately from model relevance. An offline metric that uses sampled negatives cannot certify candidate recall in production.

#### Serve degraded behavior deliberately

The online sequence usually validates authorization, resolves a bundle, generates eligible candidates, fetches features, scores, applies policy and logs the decision. Authorization and deletion constraints must survive fallback. If a personalized feature source times out, a simpler model may be acceptable; returning a previously cached private result to a different user is not. If the policy gate is mandatory, its failure may require a conservative result rather than bypassing it. Make that choice from the action's consequences and the stated contract.

Cache keys need model/bundle version and all semantic context. A popular-item response may be reusable across a region; a personalized private answer may not be. TTL bounds staleness only from insertion and does not prove that the value was fresh when inserted. Version stamps and invalidation streams can prevent old in-flight reads from republishing stale state. Chapter 66 develops these races. Track not only cache hit rate but validity, age and downstream quality.

### Evaluation and rollout produce different evidence

Offline validation asks whether a candidate predicts well on a defined eligible population. Time-based splits test future deployment more realistically than random row splits when users, items or labels have temporal dependence. Group by the unit that can leak information, and prevent duplicate or near-duplicate content from crossing splits where appropriate. Compare a simple baseline, ablate suspicious features, inspect slices and calibrate uncertainty. Evaluation must include eligible rare events, changing catalog states and cold-start users, not just convenient dense data.

Shadow traffic runs the candidate without making its decisions effective; it tests compatibility, latency and output differences but usually cannot measure the outcomes that would follow changed actions. A canary exposes a bounded population and tests operational behavior. A randomized controlled experiment estimates a policy effect under the randomization and interference assumptions. Randomizing impressions in a shared marketplace may contaminate both arms through budgets, prices or inventory. User-, cluster- or time-based switchback designs change the estimand and need their own analysis. Chapters 4 and 31 supply the statistical tools.

Predefine success and guardrails, minimum exposure, analysis windows and stopping rules. A non-significant harm estimate is not evidence that harm is below a required threshold; a noninferiority margin and adequate precision address that question. Repeatedly searching slices or checkpoints needs a confirmation set or other selection-aware analysis. The unit of independent information may be a user, task or market rather than the number of logged events. Rollback thresholds should be connected to effect size, severity and detection delay, not solely to statistical significance.

### An experiment must include the fallback path

**Prompt.** A new ranker runs on an online experiment. When its features are late, it serves the old ranker. The new-ranker dashboard shows 14% purchase conversion, against 12% for control. Is that enough to launch?

Both arms randomized 10,000 users. In the new-policy arm, 8,000 got a response from the new ranker and 1,120 of them purchased. The remaining 2,000 got the old ranker through fallback, and 60 of them purchased. In control, 1,200 of 10,000 purchased. Count each user once and observe purchases for the same seven-day window after assignment in both arms. Assume outcome tracking is complete.

The dashboard calculated $`1{,}120/8{,}000=14\%`$. This describes the users for whom the new path completed. The reason for falling back may also be related to purchasing. For example, a distant region may have slower feature lookups and a lower purchase rate. Filtering by completion can leave different populations in the two denominators.

To estimate the effect of assigning the **whole policy**, count fallback users in the group to which they were assigned. The new-policy rate is $`(1{,}120+60)/10{,}000=11.8\%`$. Compare it with $`1{,}200/10{,}000=12\%`$. The observed difference is $-0.2$ percentage points. Before attributing the difference to the policy or deciding what to ship, calculate uncertainty at the user level and verify the assignment, logging and observation window. The completion and fallback breakdown is useful for diagnosing the policy's behavior.

**Follow-up.** The launch requires at least 95% of requests to receive an eligible response within the deadline. How should you count fallback? A valid fallback delivered before the deadline counts as a successful response under that contract. Measure full ranker coverage separately. Here it is 80% of assigned users at their measured decision. If the product also requires fresh personalized rankings on 95% of decisions, this pilot fails that requirement even if every fallback meets the latency deadline. Calculate each metric against its own declared denominator. [Google SRE's examples of service-level objectives](https://sre.google/workbook/slo-document/)

```python
from fractions import Fraction

new_path, fallback, old_policy = (1120, 8000), (60, 2000), (1200, 10000)
served_only = Fraction(*new_path)
assigned_policy = Fraction(new_path[0] + fallback[0], new_path[1] + fallback[1])
control = Fraction(*old_policy)
assert served_only == Fraction(14, 100)
assert assigned_policy == Fraction(118, 1000)
assert assigned_policy - control == Fraction(-1, 500)
```

### Incident diagnosis and migration

When offline gain accompanies online loss, partition hypotheses before retraining: population mismatch, logging/denominator defects, missing feature state, model/index incompatibility, candidate recall loss, policy interaction, latency-induced abandonment and genuine objective mismatch. Compare exposed and eligible populations. Reconstruct a few decisions exactly. Inspect bundle IDs and score distributions by version. Check whether the experiment actually changed which actions users received. A familiar model family does not excuse skipping these checks.

A migration moves state as well as traffic. Build the new path, backfill historical state under a consistent cutoff, catch up live updates, reconcile checksums and semantic aggregates, shadow requests, then canary a compatible bundle. A dual write that succeeds in only one destination is a divergence source; an outbox or durable event log gives a replayable change stream, with idempotent consumers. Define a watermark at which the new system is caught up. Keep a rollback route whose state is still current, and test the switch under load. For non-backward-compatible transformations, old and new feature/index bundles may need separate namespaces through the transition.

### Implementation laboratory

This code checks the arithmetic and a local compatibility gate. It deliberately does not simulate a production feature store or prove a service-level objective from a mean. Failure to match a vocabulary or embedding space is rejected even when the model versions themselves are individually valid.

```python
from dataclasses import dataclass
from math import ceil, isclose

average_qps = 20_000_000 / 86400
peak_qps = 2000
candidate_scores = peak_qps * 500
feature_bytes = candidate_scores * 96 * 4
workers = ceil(peak_qps / (50 * .6))
assert isclose(average_qps, 231.4814814814815)
assert feature_bytes == 384_000_000 and workers == 67
assert isclose(.99 ** 16, .8514577710948755)

@dataclass(frozen=True)
class Bundle:
    model_id: str
    model_schema: str
    feature_schema: str
    query_space: str
    index_space: str

def validate_bundle(b):
    if b.model_schema != b.feature_schema:
        raise ValueError('feature-schema mismatch')
    if b.query_space != b.index_space:
        raise ValueError('encoder-index mismatch')
    return True

assert validate_bundle(Bundle('v2', 's2', 's2', 'e2', 'e2'))
for b in [Bundle('v2','s2','s1','e2','e2'), Bundle('v2','s2','s2','e2','e1')]:
    try:
        validate_bundle(b)
    except ValueError:
        pass
    else:
        raise AssertionError('incompatible bundle accepted')
print('Scale, worker and fanout arithmetic; two release incompatibilities: pass')
```

### Exercises with solutions

**Exercise 68.R1 (capacity under failure).** Three equal regions share 3,600 requests/s. Each is normally at 50% of its measured capacity. Can two serve all traffic at the same utilization? **Solution.** Each receives 1,200/s and has capacity 2,400/s. After one fails, each survivor receives 1,800/s, or 75%. To retain 50%, each survivor would need capacity 3,600/s. Check data locality and shared dependencies before assuming perfect redistribution.

**Exercise 68.R2 (tail budgets).** Three sequential stages each meet a chosen budget with failure probability at most .003. Bound the chance their sum exceeds the sum of budgets. **Solution.** Exceeding the sum implies that at least one stage exceeded its own budget. The union bound gives at most .009, independent of dependence among stages. This does not identify the actual combined p99 or account for omitted stages.

**Exercise 68.R3 (label maturity).** On day 30, train a seven-day-conversion model with a one-day ingestion allowance. What is the latest fully mature exposure day under integer-day boundary conventions? **Solution.** Exposures no later than day 22 have had eight days. Write exact timestamps in production: exposure time plus seven days plus allowance must be no later than the extraction cutoff. More recent examples require censoring treatment, not automatic negatives.

**Exercise 68.R4 (feature lag).** A purchase occurred at 10:00 and arrived at 10:10. Can it enter the feature vector for a prediction at 10:05? **Solution.** No, if the historical prediction only used ingested events. Event-time ordering alone leaks this purchase. Require both occurrence eligibility and availability by 10:05, with explicit revision precedence.

**Exercise 68.R5 (shadow evidence).** A shadow ranker has better predicted scores and equal latency. Has it improved revenue? **Solution.** No. Its rankings did not affect the users whose revenue was measured. Shadowing establishes operational and output evidence. A policy evaluation with appropriate support or a controlled exposure experiment is needed for an outcome claim.

**Exercise 68.R6 (rollback).** Why can restoring last week's model fail to restore last week's behavior? **Solution.** Features, vocabulary, calibration, eligibility policies or the retrieval index may have changed. Roll back a compatible bundle and confirm that its required state is still available and current enough. Restoring one weight file can produce a syntactically valid but semantically incompatible pipeline.

**Exercise 68.R7 (freshness).** A cache has a ten-minute TTL. Does that prove data are at most ten minutes old? **Solution.** No. A value can already be an hour old when inserted. Track source event/availability timestamps and enforce a semantic age bound. Invalidation races can also republish obsolete values after a deletion or update.

**Exercise 68.R8 (candidate bottleneck).** A perfect ranker receives relevant items on only 60% of requests. Can ranker improvements alone produce 90% relevant top-one responses? **Solution.** No under that definition of relevance and candidate generation: the ranker cannot select an absent relevant item. Its achievable success is bounded by candidate-set coverage. Improve retrieval, eligibility or corpus coverage, and distinguish that bound from ranking quality conditional on a successful candidate set.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "The Universal ML System Design Method" contained 8 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Think About Labels Before Models.** Consider recommendation logs:

```math
(\text{user},\text{item},\text{shown},\text{clicked},\text{purchased})
```

It may seem obvious to train clicked items as positives and unclicked items as negatives. But there is a serious problem. Your dataset was produced by the previous recommendation policy. If an item was never shown, you do not know whether the user would have liked it. Thus the training dataset is not an unbiased sample from P(user preference). It is closer to

```math
P(\text{observed behavior}\mid\text{previous serving policy})
```

This produces exposure bias. And position matters too. An item appearing at position 1 may receive more clicks merely because it was visible. Therefore:

```math
P(\text{click}\mid\text{position}=1) \neq P(\text{click}\mid\text{position}=20)
```

even if underlying relevance is equal. An experienced interviewer may now ask: “How will you correct position bias?” Possible directions include randomized exploration, propensity weighting, counterfactual learning-to-rank methods or explicit exposure models. The key point for today is simpler: A strong ML system designer asks: “Where did the labels come from?” before asking: “Which neural network should I train?”

**Build the Architecture in Two Worlds.** Almost every production ML architecture should initially be divided into an offline/training world and an online/serving world. Conceptually:

```text
                    OFFLINE / TRAINING
User events
    |
    v
Event log
    |
    v
Data warehouse / data lake
    |
    v
Data cleaning + label generation
    |
    v
Feature / dataset pipeline
    |
    v
Training
    |
    v
Evaluation
    |
    v
Model registry
    |
    v
Deployment
                    ONLINE / SERVING
Request
    |
    v
User/context features
    |
    v
Candidate generation
    |
    v
Ranking
    |
    v
Re-ranking / constraints
    |
    v
Response
    |
    v
Interaction logs
    |
    +---------------------> training data
```

That final feedback arrow is extremely important. Machine-learning systems are usually loops.

```math
\text{model} \rightarrow \text{predictions} \rightarrow \text{user behavior} \rightarrow \text{data} \rightarrow \text{next model}
```

Therefore the deployed model influences its own future training distribution. That can create feedback loops.

**Feature Freshness Changes the Architecture.** Consider two features: $x_1=\text{user age}$ and

```math
x_2=\text{products viewed in the previous 30 seconds}
```

The first changes extremely slowly. The second changes continuously. You should not necessarily compute and store them in the same way. A system may therefore contain offline features and online features. Offline: historical purchase count long-term user embedding product category 30-day conversion rate.
Online: last query current session last several clicks current inventory.
This creates one of the classic ML-production problems: training-serving skew. If training computes a feature one way and production computes it another way, then

```math
P_{\text{train}}(x) \neq P_{\text{serve}}(x)
```

Your offline AUC can look excellent while your production model performs poorly. We will later study feature stores, event-time semantics, point-in-time joins and how to prevent leakage.

**Candidate Generation and Ranking Are Different Problems.** Suppose you have 500M products. A sophisticated ranking model cannot realistically score all of them for every request. So retrieval solves: $500M \rightarrow 1,000$. Ranking solves: $1,000 \rightarrow 100$. Re-ranking might solve: $100 \rightarrow 50$. The goals are different. Retrieval emphasizes recall. If the truly relevant item never enters the candidate set, the downstream ranker cannot recover it. Therefore retrieval may optimize something like Recall@K. Ranking emphasizes ordering quality. It may optimize NDCG, pairwise objectives, expected conversion, revenue or other target metrics. Re-ranking may incorporate constraints such as diversity, inventory, safety, policy constraints, deduplication or business rules. Thus:

```math
\text{retrieval} \neq \text{ranking} \neq \text{reranking}
```

even though all three participate in recommendation.

**The Interviewer Will Attack the Design.** After you establish the architecture, the interview often becomes a sequence of perturbations. For example: “Traffic suddenly increases 10×.” Now discuss autoscaling, batching, caching, load shedding and capacity. “A feature service goes down.” Now discuss fallbacks. “The embedding service becomes stale.” Now discuss freshness guarantees and graceful degradation. “The new model improves CTR but reduces purchases.” Now question the objective. “New products have no historical interactions.” Now solve cold start. “New users have no history.” Another cold-start problem. “The model keeps recommending similar items.” Now discuss diversity. “Popular products dominate.” Now discuss popularity bias. “The model behaves differently in Italy and Japan.” Now investigate distribution differences, calibration, localization or data imbalance. “Training says AUC = 0.95, production performance is awful.” Now investigate leakage, serving skew, distribution shift, incorrect labels, logging errors, calibration and evaluation mismatch. Your job is not merely to draw boxes. Your job is to defend the system when those boxes start failing.

**DeepMind and Amazon Do Not Emphasize Exactly the Same Things.** There is substantial overlap, but preparing identically for both would be a mistake. Amazon Amazon system-design reasoning is particularly product- and constraint-driven. Amazon’s official SDE system-design material explicitly calls out practicality, accuracy, efficiency, reliability, optimization and scalability. Its Applied Scientist guide emphasizes practical problems, careful modeling assumptions, experimentation and scalable implementation. This means you should expect questions to connect model choices to measurable customer or business effects. A useful Amazon way of thinking is:

```math
\text{customer problem} \rightarrow \text{metric} \rightarrow \text{ML formulation} \rightarrow \text{system}
```

Starting with an exotic model before identifying the customer objective is usually a poor approach. Recent publicly reported Amazon questions reinforce the breadth. One July 2026 Applied Scientist II report gives the question: “Design an agentic recommendation system. How would you structure the system, what models or components would you use, and how would you evaluate its quality and safety?” That is candidate-reported rather than an official Amazon question bank, so it should be treated as evidence of the style, not a guarantee that you will receive that exact prompt. Another recent candidate-reported question asks about the differences among data, tensor and pipeline parallelism, indicating that scalable ML infrastructure can also surface in Applied Scientist interviews. There are also candidate reports of Amazon MLE questions involving designing a ranking structure whose sales-based ranking must support operations around $O(\log n)$, showing that ML-oriented roles can blend ML system reasoning with classical data-structure/system reasoning. So for Amazon we need to be strong in both ML and conventional production engineering.

**The Framework You Should Eventually Internalize.** At the start of almost any interview, your mental sequence should become:

**Goal → Requirements → Scale → Metrics → Data → Baseline → Model → Training → Serving → Evaluation → Monitoring**

And surrounding everything:

**reliability + latency + cost + privacy + safety + scalability**

This is not intended to become a rigid script. That is important. A DeepMind interviewer may give you a question where “features → training → serving” is not the right abstraction at all. For example: “Design a distributed environment-generation system for training a robotics policy.” Then the architecture might instead revolve around:

```math
\text{policy} \rightarrow \text{actors} \rightarrow \text{environments} \rightarrow \text{trajectories} \rightarrow \text{replay/data storage} \rightarrow \text{learner} \rightarrow \text{policy}
```

The framework tells you what kinds of questions to ask. It should not prevent you from adapting.

**Realistic Question Bank We Will Eventually Solve.** Public candidate reports already give us useful signals about current interview content. For Amazon, recent reports include agentic recommendation-system design and questions about distributed model parallelism. Older public candidate reports also repeatedly mention recommender-system design or improvement. For DeepMind, current reports suggest that Research Engineer ML-system-design rounds can be strongly team-specific rather than only standard product-recommendation cases. We will therefore practice both categories. At the product level, we will solve recommendation, search, ads ranking, fraud detection, spam, anomaly detection, forecasting, churn, notification ranking and marketplace systems. At the frontier-ML level, we will solve LLM pretraining, distributed training, LLM inference, RAG, agentic systems, post-training, RL, robotics, multimodal learning, massive embedding systems, evaluation infrastructure and large-scale experiment platforms. And I will deliberately modify the requirements halfway through designs, because real interviewers do this. For example: “Everything works, but now we need to support 100× more users.” or “Now assume labels arrive six months late.” or “Now the model must operate in 30 ms.” or “Now user data cannot leave a particular country.” or “Now the model is 500B parameters.” or “Now half of your accelerators are connected through a slow inter-node network.” That is where actual understanding becomes visible.

The single most important idea is:

**Do not design the model. Design the system that solves the objective.**

A good answer therefore does not begin with “Transformer,” “XGBoost,” “two-tower model,” “Kafka,” “Redis,” “Kubernetes,” or “SageMaker.” It begins with something approximately like: “Before choosing the model, I want to clarify what success means, what the serving constraints are, the scale of the system, how fresh predictions must be, and what training signal is available.” Only after those constraints are known should architecture emerge. In the next step, we should go deeply into requirements, metrics and capacity estimation, because this is where the first five to ten minutes of a system-design interview are won or lost. We will cover how to derive QPS, storage, bandwidth, compute and latency budgets; how to distinguish business, ML and system metrics; how to select p50/p95/p99 SLOs; and how interviewers deliberately use ambiguous requirements to test whether you identify the right constraints.

## Fundamentals and follow-up

### Defining a prediction service

**Fundamentals.** A team asks for a model to predict late deliveries. What time must it identify before choosing features?

**Follow-up.** Define the prediction, policy and evaluation for a service that can send only 500 warnings daily.

### Worked solutions

**Fundamentals.** It must name when the prediction is issued. A dispatch-time prediction uses information available then, and the label can be computed later from the actual arrival time.

**Follow-up.** Predict the risk of missing the promised delivery window for each eligible order at a fixed decision time. Rank by expected benefit of warning and cap the number of warnings at 500. Check risk calibration and late-delivery recall among the top 500 offline. Randomize warning assignment in an eligible slice to measure the effect on customer outcomes separately from predictive accuracy.

## Further reading

Chip Huyen, *Designing Machine Learning Systems* (O'Reilly, 2022), is a careful book-length treatment of the production lifecycle. D. Sculley et al., "Hidden technical debt in machine learning systems" (NeurIPS 2015), explains why the model is a small part of a production ML system and names the feedback loops and entanglement problems this chapter discusses. Martin Zinkevich, "Rules of Machine Learning: Best Practices for ML Engineering" (Google, available online), collects practical advice on objectives, features and launch decisions. Eric Breck et al., "The ML test score: a rubric for ML production readiness and technical debt reduction" (IEEE Big Data 2017), turns these concerns into a checklist. Saleema Amershi et al., "Software engineering for machine learning: a case study" (ICSE-SEIP 2019), describes the workflow at Microsoft. Léon Bottou et al., "Counterfactual reasoning and learning systems: the example of computational advertising" (JMLR 2013), is the classic analysis of feedback loops in a deployed system. Ali Aminian and Alex Xu, *Machine Learning System Design Interview* (ByteByteGo, 2023), presents interview-style designs. Martin Kleppmann, *Designing Data-Intensive Applications* (O'Reilly, 2017), is the standard reference for the distributed-systems foundations of Chapter 70. The attached system-design course materials are listed in Appendix E. On the theory added in this edition: James Smith and Robert Winkler, "The optimizer's curse" (Management Science, 2006); Juan Perdomo et al., "Performative prediction" (ICML 2020, [arXiv:2002.06673](https://arxiv.org/abs/2002.06673)); Ray Jiang et al., "Degenerate feedback loops in recommender systems" (AIES 2019, [arXiv:1902.10730](https://arxiv.org/abs/1902.10730)); Leo Gao, John Schulman and Jacob Hilton, "Scaling laws for reward model overoptimization" ([arXiv:2210.10760](https://arxiv.org/abs/2210.10760)); and Thomas Kwa et al., "Catastrophic Goodhart" ([arXiv:2407.14503](https://arxiv.org/abs/2407.14503)). The last four were read at the level of their abstracts for this edition.

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D03: StaffML: machine-learning systems interview preparation (paper)](source:D03); [D06: Production ML engineering: technical debt and readiness](source:D06).
