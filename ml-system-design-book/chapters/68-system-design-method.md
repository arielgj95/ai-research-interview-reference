# The machine-learning system design interview and a universal method

A company asks you to design product recommendations for its home page. Before choosing a model, ask what the page should accomplish. If the goal is to help shoppers find something they will keep, clicks alone are incomplete evidence. If an item is unavailable, no predicted click rate makes it a valid recommendation. If the page must load quickly, you may also need to narrow the catalog before scoring items in detail.

Those answers give you a system to design. A first stage retrieves a manageable list from the catalog. A second scores the eligible items with the information available at request time. The page shows a few of them. The system records what it showed, then connects those records to events such as purchases and returns. Each step answers a question from the prompt, and the same line of reasoning works when the goal is payments, search, or an inference service.

## What the interview evaluates

The question tells you what to establish first. For a recommendation or search product, work out what choice the system makes and how you will know that choice helped. For an inference service, start with the request and response, the deadline, and what happens when capacity runs short. A training platform may put the emphasis on moving data, resuming after failures, and comparing runs fairly.

Once the goal is clear, describe the simplest feasible design. Walk one request through it. Explain why each component is there, then put numbers on the part most likely to constrain the design. If an interviewer changes the peak request rate or says that recommendations must reflect a stock change within a minute, trace that change through your design. It may affect one cache or one stage instead of requiring a new model.

## The decision is the object of design

Almost every machine-learning system exists to make a decision: which items to show, whether to approve a payment, which ad to allocate and at what price, which warehouse should ship an order, which tool an agent should call next, which model variant should answer a request. Writing the decision down first makes the rest of the design clearer, because it separates two kinds of component that are often confused.

The first component is the **estimator**. It predicts something uncertain. Let $x$ be everything known at the time of the decision, such as the amount of a payment and the device. Let $Y$ be the unknown outcome, for example $Y=1$ if the payment is fraudulent and $Y=0$ if not. The estimator gives a probability, $p=P(Y=1\mid x)$: the chance of fraud, given what we know.

The second component is the **decision policy**. It uses the estimate to choose an action $a$. Only some actions are allowed, and they form the feasible set $\mathcal A(x)$. To compare actions we need to say how good each result is. The **utility** $U(a,y)$ is a number for action $a$ when the outcome is $y$. We do not know the outcome, so we take the average over the possible outcomes, each weighted by its probability:

```math
\text{expected utility of }a=\sum_yU(a,y)\thinspace P(Y=y\mid x).
```

The policy chooses the allowed action with the largest expected utility. A cost is simply a negative utility.

For example, accepting a fraudulent payment costs 100 units, and blocking a legitimate one costs 4. The other two cases cost nothing. If we accept, we lose 100 with probability $p$, so $100p$ on average. If we block, we lose 4 with probability $1-p$, so $4(1-p)$ on average. Blocking is better when

```math
4(1-p)<100p\quad\Longleftrightarrow\quad4<104p\quad\Longleftrightarrow\quad p>\frac4{104}\approx0.038 .
```

So it is right to block a payment that is probably legitimate, if the risk is above about 4%. Notice how the work is divided. The model supplies $p$. The costs belong to the policy, and they can be changed without training the model again.

In this example, the payment is fraudulent or not, whatever we do. Often this is different: **the action changes the outcome**. A user is more likely to buy a product that we show. Then we must write $Y(a)$, the outcome that would follow if we chose action $a$, and compare $\mathbb E[U(a,Y(a))\mid x]$, where $\mathbb E$ means the average.

Such an average cannot always be read from old data. Suppose that the previous system showed a product only to loyal customers, and 10% of them bought it. This does not mean that 10% of *all* users would buy it. The number mixes the effect of showing the product with the kind of customer who saw it. A safe way to find the effect is an experiment that chooses at random who sees the product.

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

### From the decision to a machine-learning problem

Once the decision is known, one more step is needed before a model can be trained: say exactly what is predicted, from which examples, and with which label. The table does this for three prompts. The last column is a simple baseline, that is, the cheapest system that could plausibly work. A baseline shows whether the data and the metric make sense, and it is the reference that a more complex model must beat.

| Request in words | One training example | Label | Baseline |
|---|---|---|---|
| "Show products people will buy" | One product shown to one user at one time | 1 if the user bought it within 7 days, otherwise 0 | Best sellers in the user's favourite category |
| "Stop fraudulent payments" | One payment attempt | 1 if a chargeback was confirmed within 90 days, otherwise 0 | A few rules on amount, country and device age |
| "Warn customers about late parcels" | One order, at dispatch time | 1 if it arrived after the promised date, otherwise 0 | Late rate of the same route last month |

The same request can lead to different training losses. Suppose a user saw products A and B and bought only A, and the model gives them scores $s_A=2$ and $s_B=1$, which a sigmoid would turn into probabilities. A **pointwise** loss, such as binary cross-entropy, treats the two products as separate examples. It asks that the probability of A be near 1 and the probability of B near 0. A **pairwise** loss looks only at the difference. It is $\ln(1+e^{-(s_A-s_B)})=\ln(1+e^{-1})\approx0.313$, and it falls when A moves further above B.

Now add 5 to both scores. The difference is still 1, so the pairwise loss is unchanged, but the sigmoid of $s_B$ jumps from 0.73 to 0.998. A model trained only with the pairwise loss can therefore order products well while its scores mean nothing as probabilities. Choose the pairwise form when only the order matters. Choose the pointwise form when the number itself is used afterwards, for example multiplied by a price or compared with a cost threshold.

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

With $L=200$ USD and $c=10$ USD, $p^\star=10/210\approx0.048$. The system should decline a transaction whose probability of fraud is above about 5%, although such a transaction is probably legitimate. The threshold depends on the amount. For a transaction of 5,000 USD and the same $c$, it is about 0.002.

Three things follow. **First, the threshold belongs to the decision and not to the model.** If the company changes $c$, no new training is needed.

**Second, the rule is right only if $`p`$ is a true probability.** Among all transactions to which the model gives 0.05, about 5% must be fraudulent. A model with this property is called **calibrated** (Chapter 11). Suppose that the model gives twice the true probability. It then declines customers whose true risk is only 2.4%. The AUC does not show this error. It measures only whether fraudulent transactions get higher scores than legitimate ones, and doubling all scores does not change their order. So a system that uses probabilities in cost calculations must check calibration separately.

**Third, more actions give more regions.** Suppose that we can also *challenge* the customer, for example by asking for a code. This annoys legitimate customers, which costs $f$, and stops a fraction $r$ of the fraud. The expected cost is

```math
p(1-r)L+(1-p)f .
```

Now there are three costs to compare for each $p$. The laboratory at the end of the chapter computes where each action is best.

It helps to see the three regions with numbers before trusting the formulas. Keep $L=200$ and $c=10$, and let a challenge cost $f=1$ and stop a fraction $r=0.8$ of fraud. A fraudster passes the challenge with probability $1-r=0.2$, so the challenge still loses $0.2\times200=40$ on a fraudulent payment.

| True fraud probability | Approve: $200p$ | Challenge: $40p+(1-p)$ | Decline: $10(1-p)$ | Cheapest |
|---:|---:|---:|---:|---|
| 0.003 | 0.60 | 1.117 | 9.97 | Approve |
| 0.05 | 10.00 | 2.95 | 9.50 | Challenge |
| 0.30 | 60.00 | 12.70 | 7.00 | Decline |

To find where the first change happens, set the first two costs equal: $200p=40p+1-p$. Moving the terms in $p$ to the left gives $161p=1$, so $p=1/161\approx0.0062$. For the second change, set $40p+1-p=10-10p$. This gives $49p=9$, so $p=9/49\approx0.184$. With letters instead of numbers, the same two lines of algebra give $f/(rL+f)$ and $(c-f)/((1-r)L+c-f)$. Notice that at $p=0.05$ the two-action system would decline, while the three-action system asks for a confirmation and pays less than a third of the cost.

### The cost of a miscalibrated threshold

How much does a wrong threshold cost? Start with one transaction. With $L=200$ and $c=10$ the correct threshold is $p^\star=10/210\approx0.0476$. Take a payment with $p=0.03$. Approving it costs $0.03\times200=6$, and declining it costs $0.97\times10=9.70$. If the system declines it, the mistake costs 3.70. In general the difference between the two costs is

```math
pL-(1-p)c=p(L+c)-c=(L+c)(p-p^\star),
```

because $c=(L+c)\thinspace p^\star$. For our payment it is $210\times(0.03-0.0476)=-3.70$, as found by hand. The sign says which action is cheaper, and the size says how much the wrong action wastes. The size is zero exactly at the threshold and grows in a straight line on both sides.

Now suppose the deployed rule declines above some other probability $p'$, because the scores are miscalibrated or the threshold was chosen on the wrong population. Only transactions between $p'$ and $p^\star$ get the wrong action. Take scores that are twice too large, so $p'=0.0238$. A payment right at $p'$ wastes $210\times0.0238=5$, and a payment right at $p^\star$ wastes nothing. If payments are spread evenly over this short interval, the waste as a function of $p$ is a triangle of base 0.0238 and height 5, whose area is $\tfrac12\times0.0238\times5\approx0.0595$. Multiply by the density of traffic there. A density of 2, for example, means that about $2\times0.0238\approx0.048$, or 4.8%, of payments fall in the interval, and the average waste is $2\times0.0595=0.119$ per payment, counting all payments. With $h(p)$ the density of true probabilities over the traffic, the same steps in general form are

```math
R(p')=(L+c)\int_{\min(p',p^\star)}^{\max(p',p^\star)}\lvert p-p^\star\rvert\thinspace h(p)\thinspace dp\approx\tfrac12(L+c)\thinspace h(p^\star)\thinspace(p'-p^\star)^2 .
```

The integral adds up the waste over the interval, and the approximation is the area of the triangle, valid when $h$ changes little between the two thresholds. Two facts follow. The regret, meaning the extra cost compared with the correct rule, is **second order** in the threshold error: base and height of the triangle both shrink with the error, so halving the error divides the regret by four. And it is weighted by $h(p^\star)$, the amount of traffic near the threshold, so the same calibration error is cheap for a model whose scores are bimodal and expensive for one that piles traffic around the decision point. A score twice too large moves the effective threshold from 4.8% to 2.4%, a first-order shift; on the synthetic population of the laboratory at the end of the chapter it raises the expected cost per transaction from 0.8821 to 0.9373, about 6%. The same integral applies to any decision with a linear utility in a probability, which is why calibration should be monitored most carefully in the region of the operating threshold (Chapters 11 and 77).

## Objectives, proxies, and guardrails

A product request seldom names something that can be optimized directly. "Increase engagement" could mean clicks, time spent, visits per week, or users who come back after a month. These disagree with each other. It helps to separate three layers.

The **primary objective** is what the organization really wants, for example purchases that are not returned. It is usually known late, it varies a lot by chance, and it can be seen only over many users.

**Proxy objectives** are signals that come sooner and are related to the objective: clicks, products put in the cart, videos watched to the end. Models are trained on proxies, because there are too few examples of the primary objective.

**Guardrails** are quantities that must not become much worse, even if the objective improves: response time, errors, complaints, unsubscribes, safety violations, cost.

The difficulty lies between the first two layers. A system that optimizes a proxy finds exactly the cases in which the proxy and the objective differ. This is **Goodhart's law**: a measure that becomes a target stops being a good measure. A feed optimized for clicks shows sensational content. A support bot optimized for short conversations ends them too early. A language model optimized against a reward model writes long answers, if the reward model prefers long answers (Chapter 91).

So in an interview, always say how you will check the proxy. You can combine several proxies in one value and set their weights by experiments that measure the primary objective. You can let some experiments run for a long time (Chapter 96). And you can watch guardrails for the failures you already expect.

A related distinction is between **offline** and **online** metrics. Offline metrics (AUC, recall at $K$, NDCG, log loss, pinball loss, pass rates on an evaluation set) measure the predictive capability of a model on historical or curated data. Online metrics (conversion, retention, revenue, fraud loss, task completion) measure the effect of a deployed policy on the product. An offline improvement is evidence, not proof, of an online improvement. The logged data were produced by the previous policy, so they say little about items it never showed; the offline metric may not measure what the product needs; the new model may change user behaviour in ways the logs cannot anticipate. Every design should therefore state both the offline metric used to select models and the online metric used to decide whether to launch them.

### Why optimizing a proxy disappoints: shrinkage, the winner's curse and heavy tails

How much of a gain in the proxy is real? A small model answers this. Give each candidate, which may be a product, a policy or a version of a model, a true value $V$. We cannot see it. We see only the proxy score

```math
U=V+\varepsilon,
```

where $\varepsilon$ is an error that has nothing to do with $V$. The system chooses the candidate with the highest score among $n$. We ask how large its true value is on average.

**Normally distributed errors.** Let $V$ have a normal distribution with mean 0 and variance 1, and let $\varepsilon$ have a normal distribution with mean 0 and variance $\sigma^2$. The two are independent, so the variance of the score is the sum, $1+\sigma^2$. A high score can come from a high value or from a lucky error. The best estimate of $V$ after seeing a score is therefore smaller than the score. How much smaller depends on the **correlation** between value and score, which is the covariance divided by both standard deviations. The covariance of $V$ and $V+\varepsilon$ is the variance of $V$, which is 1, so

```math
\rho=\frac{1}{\sqrt1\thinspace\sqrt{1+\sigma^2}}=\frac1{\sqrt{1+\sigma^2}} .
```

Before the formula, here is a version that can be counted. Let the true value be $-1$ or $+1$ with equal chance, and let the error also be $-1$ or $+1$ with equal chance, so $\sigma^2=1$. The four equally likely cases give scores $-2$, 0, 0 and 2. A score of 2 occurs only when the true value is 1 and the error is 1. The best estimate of the true value is therefore half of the score. The other half was luck. The Gaussian formula says the same thing: with $\sigma^2=1$, divide the score by $1+\sigma^2=2$.

```math
\mathbb E[V\mid U=u]=\frac{\mathrm{Cov}(V,U)}{\mathrm{Var}(U)}\thinspace u=\frac{u}{1+\sigma^2}=\rho^2u .
```

Now find the winner. Its score $U_{(n)}$ is the largest of $n$ scores. Scores have standard deviation $\sqrt{1+\sigma^2}$, so $\mathbb E[U_{(n)}]=\sqrt{1+\sigma^2}\thinspace m_n$, where $m_n$ is the expected maximum of $n$ standard normals ($m_n\approx\sqrt{2\ln n}$ for large $n$). For $n=10$, $m_{10}\approx1.54$ and with $\sigma^2=1$ the winning score is about $1.414\times1.54\approx2.18$ on average. The formula above applies to the winner too, because the winner was chosen using scores only: once its score is known, the other scores say nothing more about its true value. So we first average the true value for a fixed score, which gives $\rho^2u$, and then average over the possible winning scores. This two-step averaging is called the tower property. It gives a true value of about $2.18/2=1.09$, and in general

```math
\mathbb E[V_{\text{selected}}]=\rho^2\thinspace\mathbb E[U_{(n)}]=\rho\thinspace m_n,
```

where the last step uses $\rho\sqrt{1+\sigma^2}=1$. An oracle, a selector that sees $V$ itself, would get $m_n$. Two lessons follow. The optimizer still gains as $n$ grows, at a fraction $\rho$ of the oracle's rate. And the proxy overstates the gain: the winner's measured score is $1/\rho^2=1+\sigma^2$ times its expected true value. This is the **optimizer's curse** (Smith and Winkler, 2006), the same phenomenon as the winner's curse in auctions and the optimism of the best of many offline evaluations (Chapter 74). The remedy in a design review is to shrink: report the expected improvement of a selected launch as $\rho^2$ times its measured improvement, with $\rho$ estimated from how well past proxy gains predicted realized ones.

**Errors that are sometimes huge.** So far, choosing among more candidates always helped. This can change if the error is occasionally enormous, much larger than any true value. Such a distribution is called **heavy-tailed**: very large values are rare, but their probability falls slowly.

Suppose that we see a score of 1,000, while true values are seldom above 3. The error must be about 1,000. Whether it is 1,000 or 997 makes hardly any difference to its probability, because the tail is so flat. So the score says almost nothing about $V$, and our best estimate of $V$ goes back to the average of all candidates. With a normal error this is different: there, 997 is far more probable than 1,000, and so a high score still speaks for a high value.

Now choose among more and more candidates. At first the winner gets better. When there are enough candidates, one of them almost surely has a huge error, and it wins. Its true value is then only average.

Kwa et al. (2024) prove a version of this for language models that are optimized against a learned reward, and call it "catastrophic Goodhart". Gao et al. (2022) measured how the true reward first rises and then falls. In a recommender, the huge errors are clickbait and logging mistakes. In a fraud model, they are inputs made by attackers.

A counting example again shows why. Let the true value be 0 or 1 with equal chance. In 99% of cases the score equals the true value. In the remaining 1% a logging glitch, unrelated to the true value, replaces the score with a random number between 100 and 1,000. We choose the candidate with the highest score.

| Candidates $n$ | Chance of no glitch, $0.99^n$ | True value of the winner, on average |
|---:|---:|---:|
| 2 | 0.980 | 0.745 |
| 10 | 0.904 | 0.951 |
| 500 | 0.007 | 0.503 |

With no glitch, the winner has value 1 unless all $n$ values are 0, so its average is $1-0.5^n$. With at least one glitch, the winner is a glitch, and its true value is a coin flip with average 0.5. For $n=10$ the total is $0.904\times0.999+0.096\times0.5\approx0.951$. More candidates help at first, because a good one is more likely to be present. Later they hurt, because a glitch is almost certain to be present and it always wins.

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

An example with three policies shows what the constraint does. Revenue $R$ is an index, and $G$ is unsubscribes per thousand users. The limit is $g=3$.

| Policy | $R$ | $G$ | $R-1\cdot G$ | $R-1.5\thinspace G$ | $R-2\thinspace G$ |
|---|---:|---:|---:|---:|---:|
| A | 100 | 1 | 99 | 98.5 | 98 |
| B | 106 | 2 | 104 | 103 | 102 |
| C | 109 | 4 | 105 | 103 | 101 |

Policy C breaks the limit. Policy B respects it but leaves some room. If half of the users, chosen at random, receive B and half receive C, then $G=3$ exactly and $R=107.5$, which is better than B alone.

The last three columns subtract a price for each unsubscribe. At price 1, C has the best score. At price 2, B has the best score. At price 1.5 they tie, and this is the price at which mixing them is optimal. The same number is the exchange rate between the two policies: going from B to C gains 3 units of revenue for 2 units of unsubscribes, so 1.5 per unit. Loosening the limit from 3 to 3.1 would therefore gain about 0.15.

In general notation, the price is the **Lagrange multiplier** $\lambda\ge0$. For each $\lambda$ we maximize the single score $R-\lambda G$. If the set of achievable pairs $(G,R)$ is convex, which holds when the system may randomize between policies, some $\lambda^\star$ gives the constrained optimum. Either the limit is not reached and $\lambda^\star=0$, or the limit is reached exactly, $G=g$. This either-or rule is called complementary slackness. Where the best achievable value $R^\star$ is a smooth function of the limit, $\lambda^\star=dR^\star/dg$, the exchange rate of the example.

Three practical consequences follow. Tuning the weights of a value function in online experiments is a search for $\lambda^\star$, and reporting the implied price ("we are paying 0.4% of revenue per 0.1 point of unsubscribe rate") makes the trade-off explicit to the people who own it. A guardrail with multiplier zero does not bind, and tightening it slightly is free.

The third consequence concerns policies that cannot be mixed. Add policy D with $R=107$ and $G=3$. Without mixing, D is the best policy that respects the limit. Yet no price selects it: D beats B only when $107-3\lambda>106-2\lambda$, that is $\lambda<1$, and it beats C only when $107-3\lambda>109-4\lambda$, that is $\lambda>2$. A weighted sum can miss the right answer, which is one reason to keep guardrails as explicit limits in launch criteria. Because guardrails are measured with noise, a launch rule should ask whether the harm is shown to be below a stated margin (Chapter 96). "No significant harm was found" is weaker, since a small experiment finds nothing.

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

### Functional and non-functional requirements

Requirements come in two kinds, and interviewers often ask for both by name. A **functional requirement** says what the system does: "return 50 products for the home page", "let a user hide an item". A **non-functional requirement** says how well it must do it: how fast, how often available, how fresh, how private, at what cost. Two products with the same functional requirements can need very different designs. A list of products that may be one day old can be computed at night and looked up. The same list, required to react to a click made ten seconds ago, needs an online path.

You do not have time to ask everything. A useful test is to imagine two different answers to your question. If both answers lead to the same design, skip the question and state an assumption. "Must results change within the session?" passes the test, because yes adds a stream processor and online features, and no removes them. "Which cloud provider do you use?" usually fails it.

**A small example.** The prompt is "warn customers when a parcel will be late". Ask when the warning is useful. If the answer is "at least a day before", a nightly job over all open orders is enough, and the hard part is the data. If the answer is "as soon as the van is delayed", the system must process location events all day. One question separated two architectures. Then ask how many warnings may be sent, because a daily limit turns the problem from "decide for each order" into "choose the best 500 orders".

## Two worlds and the feedback loop

Nearly every production system divides into two worlds with different constraints (Figure 68.1). The **offline world** collects logs, builds datasets, trains and evaluates models, and publishes versioned artifacts. It is throughput-bound: its jobs run for minutes to days, process terabytes, and can be retried. The **online world** answers requests: it reads fresh state, generates candidates, scores them, applies the decision policy, and returns a response, typically within tens to hundreds of milliseconds. It is latency-bound and must degrade gracefully when a dependency fails. Between them sit two interfaces that cause most production incidents: the **release** of artifacts from offline to online, and the **logging** of what the online system did and what happened afterwards.

![Figure 68.1. The offline world turns logged exposures and outcomes into versioned artifacts; the online world combines released artifacts with fresh state to decide. The dashed path closes the loop: the deployed policy determines what is logged, and therefore what the next model learns from.](../diagrams/sd-two-worlds.svg)

The dashed arrow is the most important feature of the figure. A deployed policy decides which items users see, which transactions are approved, which ads win auctions. Only those exposures produce outcomes. The next model is trained on data whose distribution depends on the previous model:

```math
\pi_t \enspace\longrightarrow\enspace \text{exposures}_t \enspace\longrightarrow\enspace \mathcal D_t \enspace\longrightarrow\enspace \pi_{t+1}.
```

This loop creates biases that no amount of model capacity fixes. Items never shown have no labels, so their quality is unknown (exposure bias). Items shown in top positions receive more clicks regardless of relevance (position bias). Declined transactions never reveal whether they were fraudulent (selective labels). An agent trained on its own trajectories sees only the situations its current policy reaches. Recognizing the loop leads to concrete design elements: logging the propensity with which each action was chosen, reserving a small amount of randomized exploration, weighting training examples to correct for exposure, and evaluating new policies with causal experiments rather than only with historical data. Chapters 72, 78 and 96 develop these techniques.

The release interface needs equal care. A model is rarely deployable alone: it depends on feature definitions, embedding tables, approximate nearest-neighbour indexes built with a particular encoder, tokenizers, calibration maps, thresholds and business rules. If any of these changes without the others, the system can fail silently; a retriever whose query encoder is updated while the item index still holds embeddings from the previous encoder returns nonsense with no error. The unit of release should therefore be a **compatible bundle** of model, features, indexes, calibration and policy configuration, versioned together and rolled out and rolled back together.

### A model of the feedback loop

Two simple models explain what the loop does and why exploration and propensity logging are the standard remedies.

**Retraining against a moving target.** Let the data distribution depend on the deployed parameters, $z\sim\mathcal D(\theta)$, as when prices change demand, risk scores change who applies, or rankings change what is clicked. Retraining on the data produced by the current model is the iteration $\theta_{t+1}=\arg\min_\theta\mathbb E_{z\sim\mathcal D(\theta_t)}\ell(z;\theta)$, and its fixed points, models that are optimal for the data they themselves induce, are called **performatively stable** (Perdomo et al., 2020). Perdomo et al. prove that if the loss is $\gamma$-strongly convex in $\theta$ and $\beta$-smooth, and the distribution map is $\epsilon$-sensitive (moving $\theta$ by $\delta$ moves $\mathcal D(\theta)$ by at most $\epsilon\delta$ in Wasserstein distance), repeated retraining converges at a linear rate to a unique stable point when $\epsilon< \gamma/\beta$, and that it can diverge when $\epsilon\ge\gamma/\beta$. They also show that a stable point need not minimize the loss the model actually incurs once its own effect is taken into account. The smallest example is a squared loss with $z\sim\mathcal N(\mu_0+e\theta,1)$, for which retraining sets $\theta_{t+1}=\mu_0+e\theta_t$: it converges to $\mu_0/(1-e)$ when $\lvert e\rvert<1$ and diverges otherwise, and convergence slows as $e$ approaches 1. In a design review this is the question "does retraining settle down?", and the answer depends on how strongly the deployed model shifts its own data.

The iteration can be followed by hand. With $\mu_0=1$ and $e=0.5$, start from $\theta=0$ and apply $\theta\leftarrow1+0.5\thinspace\theta$ repeatedly: 0, 1, 1.5, 1.75, 1.875. The distance to 2 is 2, 1, 0.5, 0.25, 0.125, so each retraining halves it. The stable point is the value that does not move, found from $\theta=1+0.5\thinspace\theta$, which gives $\theta=2$. With $e=1.1$ the same steps give 0, 1, 2.1, 3.31, and the increments grow. In words: the change caused by one deployment produces a response larger than itself, so retraining never catches up. The formal condition above says when this can happen for general losses. **Wasserstein distance** measures how far probability mass must be moved to turn one distribution into another. **Strong convexity** means that the loss curves upward at least as much as a parabola with curvature $\gamma$. **Smoothness** bounds how fast its gradient can change. For the squared loss $\tfrac12(z-\theta)^2$ both constants are 1, so the condition reads $\epsilon<1$, in agreement with $\lvert e\rvert<1$.

**Learning only from what is shown.** A recommender shows one of $K$ items per request, sees whether it is clicked, and updates the click rate of *this* item only. A **greedy** policy always shows the item with the highest estimate. The estimate of this item becomes more and more accurate. All others keep the estimate they had when they were last shown.

Now suppose that the best item had bad luck at the beginning, and its estimate is below the true rate of the leader. It will never be shown again, so its estimate will never be corrected. More data do not help, because the policy decides which data are collected (Jiang et al., 2019, study such loops).

The remedy is **exploration**: sometimes show an item although it does not look best. The simplest way, **epsilon-greedy**, shows a random item in a small fraction of the requests. **Thompson sampling** is more selective. It keeps, for each item, a probability distribution of its possible click rates. For each request it draws one value from every distribution and shows the item with the largest. An item that was shown seldom has a wide distribution, so it sometimes draws a large value and gets another chance. An item that is surely bad does not. In both cases, record the probability with which each item was shown, since it is needed later to correct the data.

Two items are enough to see it. Item A has a true click rate of 5% and item B of 8%, so B is better. At launch each is shown 20 times. A happens to get 2 clicks, an estimate of 10%. B happens to get none, an estimate of 0%, which occurs with probability $0.92^{20}\approx0.19$. The greedy policy shows A. As data accumulate, the estimate for A falls towards its true value of 5%, but this is still above 0%, so B is never tried again. The system loses 3 clicks in every 100 impressions for ever, and its own logs look healthy, because the estimate for A is accurate. A small rate of random exploration would show B again, and its estimate would move towards 8%.

The laboratory compares the three policies with 20 items, whose true click rates average 5%. Each starts with 20 logged impressions. There are 10,000 requests and 60 independent runs. *Loss* means the share of clicks missed compared with always showing the best item.

| Policy | Loss while learning | Runs that end on a worse item | Loss per request afterwards |
|---|---:|---:|---:|
| Greedy | 7.7% | 40% | 7.6% |
| Epsilon-greedy, 5% random | 11.4% | 40% | 5.2% |
| Thompson sampling | 12.6% | 15% | 0.9% |

Over the first 10,000 requests, greedy looks best. Afterwards it keeps losing 7.6% for ever, while Thompson sampling loses almost nothing. Epsilon-greedy did not explore enough here: 5% of the requests, divided among 20 items, is little for each.

The same program follows the retraining loop. For the sensitivities 0.5 and 0.9 it reaches 2 and 9.95, close to the stable points 2 and 10. For 1.1 it grows without limit.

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

Information changes at different speeds. A user's taste changes over weeks, the stock of a product within minutes, and what the user wants right now within seconds. If all of this had to be learned into the weights of a model, we would have to train it all the time, which is expensive and risky, or accept that it is always late. It is better to put each kind of information where it can be updated at the right speed:

```math
\text{seconds}\enspace\to\enspace\text{online state},\qquad
\text{minutes to hours}\enspace\to\enspace\text{selected parameters},\qquad
\text{days}\enspace\to\enspace\text{global weights}.
```

Facts that change quickly belong in **state**: data that the model reads when a request arrives. Examples are the last clicks of the session, counters, the current stock, or the documents retrieved for a language model. State can be updated within milliseconds. It can be looked at and corrected, and a mistake affects only a few requests.

Some parameters must follow within hours, such as the embeddings of new items. They can be updated in small steps, with a check after each. The main weights of the model hold general patterns. They change slowly, and only after an evaluation.

This idea answers several common questions. "How do you react to a breaking news event?" With fresh state and retrieval, not by training the ranker again. "How does a language model know today's prices?" It looks them up. "Why not update the model every minute?" Because early labels are noisy and incomplete, and a bad update of the main weights affects every request.

## The candidate funnel

When the action space is large, the cost of scoring every action with the best available model is prohibitive, and systems use a cascade. Let stage $k$ score $N_k$ candidates at a cost of $c_k$ operations per candidate and pass the best $N_{k+1}$ to the next stage. The cost of one request is

```math
C = \sum_k N_k\thinspace c_k,
```

and the cascade works because $c_k$ grows as $N_k$ shrinks. A catalogue of $N_0=5\times10^8$ items cannot be scored by a ranker costing $10^9$ floating-point operations per candidate: that would be $5\times10^{17}$ operations per request. Approximate nearest-neighbour retrieval (Chapter 82) reduces the catalogue to a few thousand candidates at a cost that is sublinear in $N_0$; a light pre-ranker reduces them to hundreds; the heavy ranker scores those; a re-ranker composes the final slate under diversity and policy constraints.

Each stage has a different objective. Retrieval optimizes **recall**: the probability that the items the final ranker would choose are among those retrieved. Ranking optimizes **ordering** among the retrieved candidates. Re-ranking optimizes the **slate** as a whole, enforcing constraints the per-item scores cannot express. The stages are coupled: a ranker cannot recover an item that retrieval dropped, so the recall of early stages bounds the quality of the system. The first question to ask when a ranking system misbehaves is therefore: was the correct candidate available to the stage that should have chosen it? If not, the failure lies upstream.

### Sizing the funnel

How many candidates should each stage pass on? Let $N_k$ be the number that stage $k$ keeps, $c_k$ the cost of ranking one of them, and $V$ the value of the final result. More candidates give more value and cost more. Suppose that the total cost must not exceed a budget $C$, so $\sum_kc_kN_k\le C$.

Think of moving a little money from one stage to another. If one more unit of money brings more at stage 1 than at stage 2, move it to stage 1. Only when both bring the same is there nothing left to gain. One more candidate at stage $k$ brings $\partial V/\partial N_k$, the increase of $V$ per additional candidate, and costs $c_k$. The gain per unit of money is the quotient of the two, and at the best point it is the same number $\lambda$ for every stage:

```math
\frac{\partial V}{\partial N_k}=\lambda\thinspace c_k\qquad\text{for every stage }k,
```

The number $\lambda$ is the value of one more unit of budget. If a stage has a smaller quotient than the others, it gets too much. If there is no fixed budget, and value and cost are measured in the same unit, simply continue while the next candidate brings more than it costs, which is the case $\lambda=1$. The rule works because each further candidate usually brings less than the one before.

A table makes the rule concrete. Values are in cents per request, and scoring one candidate costs 0.004 cents.

| Candidates kept | Value | Ranking cost | Value minus cost | Extra value per extra candidate |
|---:|---:|---:|---:|---:|
| 100 | 5.0 | 0.4 | 4.6 | |
| 200 | 6.0 | 0.8 | 5.2 | 0.010 |
| 400 | 6.6 | 1.6 | 5.0 | 0.003 |
| 800 | 6.9 | 3.2 | 3.7 | 0.00075 |

Going from 100 to 200 candidates gains 0.010 cents per candidate and costs 0.004, so it pays. Going from 200 to 400 gains only 0.003 and costs 0.004, so it does not. On this grid 200 is best, although 800 candidates have the highest value and would win any comparison that ignores cost.

Why does each further candidate bring less? A simple model shows it. Let $N_0$ items have a true relevance $r$ with a standard normal distribution. The retriever sees only a noisy score $s_1=r+\sigma_1Z$, where $Z$ is a standard normal error and $\sigma_1$ its size. It keeps the $N_1$ items with the highest scores.

What is the chance that it keeps the *best* item? Let $r^\ast$ be the relevance of this item, which is about the expected maximum of $N_0$ standard normal numbers. The item is kept if its score is above the **cut-off** $t(N_1)$, the score of the last item that is kept. A fraction $N_1/N_0$ of all scores lies above it. The scores have the variance $1+\sigma_1^2$, so $t(N_1)$ is found from the normal distribution. Write $\Phi$ for the standard normal distribution function, and $\Phi^{-1}$ for its inverse. The item is kept if $r^\ast+\sigma_1Z>t(N_1)$, that is, if $Z>(t(N_1)-r^\ast)/\sigma_1$. The probability of this is

```math
\mathrm{recall}(N_1)\approx1-\Phi\left(\frac{t(N_1)-r^\ast}{\sigma_1}\right),\qquad t(N_1)=\sqrt{1+\sigma_1^2}\thinspace\Phi^{-1}\left(1-\frac{N_1}{N_0}\right).
```

Now multiply $N_1$ by ten. The cut-off moves down only a little, because the normal distribution falls very quickly on the side. So each multiplication by ten adds a similar amount of recall, while the ranking cost becomes ten times as large. The gain *per candidate* therefore falls to about a tenth each time.

Here is the formula with numbers, for $N_0=100{,}000$, $\sigma_1=1$ and $N_1=100$. Step one: the kept fraction is $100/100{,}000=0.001$, and a standard normal exceeds 3.090 with this probability. Step two: retriever scores have standard deviation $\sqrt{1+1}\approx1.414$, so the cut-off is $t=1.414\times3.090\approx4.370$. Step three: the best of 100,000 items has relevance about $r^\ast\approx4.38$ on average. Its retriever score is 4.38 plus standard normal noise, so it passes the cut-off a little more than half of the time: the formula gives 0.51. Keeping 1,000 items lowers the cut-off to $1.414\times2.326\approx3.290$. The best item now fails only if its noise is below $3.29-4.38=-1.09$, and recall rises to 0.86. (The laboratory reports 0.518 and 0.870 for the formula, because it estimates $r^\ast$ from 200 simulated maxima and obtains a slightly larger value.)

The laboratory simulates 100,000 items over 200 trials, with a retriever of error $\sigma_1=1$ and a ranker of error 0.3. It measures how often the best item is retrieved:

| Candidates $N_1$ | 10 | 30 | 100 | 300 | 1,000 | 3,000 |
|---|---:|---:|---:|---:|---:|---:|
| Measured recall | 0.155 | 0.305 | 0.490 | 0.680 | 0.830 | 0.950 |
| Formula | 0.199 | 0.331 | 0.518 | 0.702 | 0.870 | 0.960 |

The formula is slightly too high, because it uses the average relevance of the best item instead of its varying one.

The relevance of the item finally shown rises from 3.731 with 10 candidates to 4.249 with 3,000. Ranking *all* items gives 4.241, the same within the error of the simulation. The gain per additional candidate falls quickly:

| Between | 10 and 30 | 100 and 300 | 300 and 1,000 | 1,000 and 3,000 |
|---|---:|---:|---:|---:|
| Gain per candidate | $1.0\times10^{-2}$ | $3.9\times10^{-4}$ | $6.9\times10^{-5}$ | $1.0\times10^{-5}$ |

If ranking a candidate costs $10^{-4}$, it pays to go to 300 but not further, since $3.9\times10^{-4}$ is larger than the cost and $6.9\times10^{-5}$ is smaller. If it costs $10^{-3}$, 100 is best. The simulation finds the same two numbers.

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

The same prompt is answered differently at different levels. A **mid-level** answer names the main services, chooses a reasonable model, and mentions a database, a cache and monitoring. It is correct but stays on the surface.

A **senior** answer adds the arithmetic for the size of the system, the stages and the recall each one loses, the exact meaning of the labels, calibration where probabilities enter decisions, feedback loops, failures, release and rollback. The candidate can say why each part is there and what it costs.

A **staff-level** answer looks at several systems together: platforms shared by many teams, experiments that disturb each other in a marketplace, migrations, who pays for what, and how far a failure can spread.

A **research-level** answer also asks where the statistical assumptions fail, how the evaluation itself may be biased, and what data would settle an open question. It says where a better model would help and where it cannot, because the information is missing.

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

The first block ranks by predicted CTR and fills the page with clickbait. The CTR is 0.64 instead of 0.26, but there are only 0.008 purchases per impression instead of 0.043, about one fifth.

The second block finds the borders between the three actions. Challenging becomes cheaper than approving at $p_1=f/(rL+f)\approx0.006$. Declining becomes cheaper than challenging at $p_2=(c-f)/((1-r)L+c-f)\approx0.18$. If all probabilities are doubled by mistake, both borders are reached at half the intended risk, and the cost per transaction rises from 0.88 to 0.94.

The third block repeats the estimate of the worked opening. About 28 accelerators are needed at peak, mostly for the heavy ranker. Scoring the whole catalogue with it would cost about a million times more.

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

The warning about percentiles is easy to check. Let each of two stages take 10 ms in 99% of requests and 100 ms in 1%. Each stage has a 99th percentile of 10 ms, so adding them suggests 20 ms. But at least one stage is slow in $1-0.99^2=0.0199$, or 1.99%, of requests, if the stages are independent. This is more than 1%, so the 99th percentile of the total is 110 ms. The **union bound** is the safe way to combine such statements: the chance that at least one bad event happens is at most the sum of their separate chances. Four stages that each exceed their budget in at most 0.25% of requests give at most 1% in total, whether or not slow stages occur together.

Fanout changes tails. If 16 independently required shards each meet a deadline with probability .99, all meet it with probability $.99^{16}\approx.851$. Correlated failures can be worse or have a different shape. Decide whether partial retrieval can produce a useful result, whether a redundant replica can answer, and how a late branch is cancelled. Hedging can improve some tails but multiplies work during overload unless bounded. A shard timeout should not turn an otherwise usable result into an empty response by accident.

**Hedging** means sending a second copy of a slow request to another replica and using whichever answer comes first. Suppose the second copy is sent at once and the two replicas are late independently, each with probability 0.01. Both are late with probability $0.01^2=0.0001$, and all 16 shards answer in time with probability $0.9999^{16}\approx0.998$ instead of 0.851. The price is twice the work, which is why the second copy is normally sent only after a short wait, and only for a small share of requests. If both replicas are slow for a common reason, such as an overloaded network, the independence assumption fails and the gain disappears.

Queue stability requires offered work below sustainable service capacity. A worker processing one request in a mean 20 ms has nominal rate 50/s under that model. At 2,000/s, 40 workers is the saturation boundary, not a safe deployment. At target utilization .6, the arithmetic gives $\lceil2000/(50\cdot.6)\rceil=67$ workers, before failure reserve and workload variability. Benchmark the real batching and service-time distribution; mean latency alone cannot establish a tail target. Little's law $L=\lambda W$ relates steady-state mean in-flight work, arrival rate and time in system, with consistent population and units. It is not a formula for p99.

Availability is also a dependency calculation. A required online feature store, ranker and policy service form a serial availability chain; correlated regional failure makes multiplying independent probabilities unjustified. Design explicit fallbacks: cached eligible candidates, a nonpersonalized ranker, stale-but-bounded features, or rejection for actions that cannot be safely approximated. Quantify how much useful behavior remains. Capacity during a region failure depends on traffic redistribution and data locality, not just the number of spare replicas.

Cost per successful outcome includes retrieval CPU, accelerator time, storage, network, annotation, human review and wasted retries. Compare models at matched quality or matched cost. A faster model that increases retries or generates more tokens can cost more per completed task. State hypothetical prices as variables or dated inputs; do not convert a synthetic example into a claim about current cloud pricing.

### The data plane needs reproducible state

Log an immutable decision record with a request identifier, event time, model bundle, eligibility policy, chosen action or slate, candidate set where feasible, action probabilities for randomized decisions, and references to the feature state. Record feedback separately and join it by stable identifiers. A user clicking twice is different from a retry delivering the same click twice. Define event identity and deduplication scope before counting labels. For very large candidate sets, sampled logging may be necessary, but preserve the sampling probability and recognize which future evaluations become impossible.

The training example's features must be those available at its historical decision time. Chapter 65 explains the two-clock distinction: event occurrence time and ingestion or availability time. A late event can have an old event time but still be unavailable to the original prediction. Revisions require an ordering rule, and backfills must not overwrite the evidence needed to reconstruct the original feature. A reproducible dataset manifest records input snapshots, transformation versions, cutoff rules, label maturity, sampling policy and split membership. A list of SQL text without pinned inputs is not a reproducible dataset.

A feature store is useful when it provides these contracts, rather than just two copies of a table. Offline and online transformations should share a specification and validation cases. The online path needs defaults, timeouts, freshness bounds, key/schema versions, and an owner. Missing because a source failed is different from legitimately absent; encode missingness and monitor its reason. A default of zero can be harmless for a centered dense feature and catastrophic for a monetary amount. Separate feature retrieval availability from feature semantic correctness.

For delayed outcomes, label an example negative only after its specified observation horizon, or explicitly model censoring. If conversion is measured within seven days, an exposure from yesterday is not a completed negative. A training cutoff needs seven-day maturation plus ingestion allowance. A survival formulation can use incomplete follow-up under its assumptions; dropping unfinished cases changes the sampled population and may bias the estimate. Deletions and privacy changes need propagation into derived stores, training eligibility, evaluation sets and caches according to the system's stated retention policy.

![An atomic release bundle binds preprocessing, model, index, policy, and schema before traffic is routed to it.](../../ml-interview-book/diagrams/integrated-release-bundle.svg)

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

The first-edition handbook made several points about the method that are worth having in one place. They are rewritten here. Figures are illustrative assumptions.

**Ask where the labels came from before choosing a model.** A recommendation log contains rows of the form (user, item, shown, clicked, purchased). It is tempting to call clicked items positive and all others negative. Two problems hide in that choice. First, an item that was never shown has no label at all: the user did not reject it. The log describes behaviour under the previous serving policy, and it is not a fair sample of what users like. This is exposure bias. Second, an item in position 1 is seen by more people than an item in position 20, so it receives more clicks even if both are equally relevant:

```math
P(\text{click}\mid\text{position}=1) \neq P(\text{click}\mid\text{position}=20).
```

This is position bias. If 90% of users look at position 1 and 30% look at position 20, and both items are clicked by 10% of the people who look at them, the log shows click rates of 9% and 3%. Dividing each by its probability of being looked at recovers 10% for both. That is the idea of propensity weighting. Its numbers must come from an experiment, for example from showing the same items in random positions. Chapters 78 and 79 develop it.

**Draw two paths and the arrow that joins them.** The offline path runs from the event log to a data warehouse, label generation, features, training, evaluation, a model registry, and deployment. The online path runs from the request to user and context features, candidate generation, ranking, re-ranking under constraints, and the response. The response produces interaction logs, which feed the offline path again. Many candidates draw the two paths and forget the last arrow. It is the reason why the system influences its own training data.

**Fresh features need a second computation path.** A user's age can be computed once a day. The products viewed in the last 30 seconds cannot. A system that needs both has offline features (purchases in the last year, long-term user embedding, conversion rate of a category over 30 days) and online features (last query, last few clicks, current inventory). Two paths can disagree. Suppose training computes "clicks in the last hour" from complete logs, while the online counter lags by five minutes. The model learned from one quantity and receives another. This is **training–serving skew**, and it can produce an excellent offline AUC with poor online results. The simplest protection is to log the feature values that were actually served and train on those.

**Retrieval, ranking and re-ranking solve different problems.** With 500 million products, retrieval might return 1,000, ranking keep 100, and re-ranking choose 50. Retrieval is judged by recall, because later stages cannot recover a lost item. Ranking is judged by order, or by the expected value of what is placed first. Re-ranking handles properties of the whole list, such as diversity, duplicates, inventory and policy rules, which no single item's score can express.

**The interviewer will attack the design.** After the first sketch, expect a sequence of changes. The table gives the first thing to discuss for each. In every case, name the part that breaks before proposing a remedy.

| The interviewer says | First thing to discuss |
|---|---|
| "Traffic increases ten times." | Which resource saturates first; then batching, caching, more replicas, load shedding |
| "A feature service goes down." | The fallback: default values, a simpler model, or a cached result, and what quality remains |
| "The embedding service is stale." | How stale is acceptable, how staleness is detected, and what is served meanwhile |
| "CTR rises and purchases fall." | The objective: the model optimizes the wrong quantity |
| "New products have no history." | Content features and a small exploration budget |
| "The model keeps showing similar items." | Diversity in re-ranking |
| "Popular products dominate." | Popularity bias and exposure in the training data |
| "It behaves differently in Italy and Japan." | Slices: data volume, language, calibration by country |
| "Training AUC is 0.95 and production is poor." | Leakage, skew, shift, wrong labels, logging errors, wrong metric |

**The emphasis differs between employers.** Product companies tend to start from a customer problem and ask how it becomes a metric, then a learning problem, then a system. Research laboratories often choose a prompt close to the team's own work, such as distributed training, evaluation infrastructure or simulation for robotics. These are tendencies reported by candidates, not rules, and we have not verified any particular report. Read the job description, and prepare one product prompt and one infrastructure prompt in depth.

**Expect requirements to change halfway.** Useful changes to practise on are: "support 100 times more users", "labels arrive six months late", "answer within 30 ms", "user data cannot leave the country", "the model has 500 billion parameters", and "half of the accelerators are behind a slow network". For each, say which earlier assumption is no longer true. The exercises below work through several of them.

A short mental list for any prompt is goal, requirements, scale, metrics, data, baseline, model, training, serving, evaluation and monitoring, with reliability, latency, cost, privacy and safety checked at each step. It is a list of questions, and a prompt such as "generate experience for a robot policy" will need them in a different order. The sentence to remember is this one: do not design the model; design the system that solves the objective.

## Graded practice: turning a prompt into a design

The first exercises need only the definitions and a pencil. The later ones are at interview level. Their themes are common in published question collections, but no company is named because we have not confirmed where a given question was asked. For the open design questions, speak your answer aloud for five minutes before reading the solution. The solution is one good answer, not the only one.

### Warm-up

**Exercise 68.9.** Classify each requirement of a photo-search product as functional or non-functional: (a) the user can search by text; (b) 99% of searches finish within 300 ms; (c) a deleted photo never appears in results; (d) the user can filter by year; (e) the service costs less than 0.01 cents per search.

*Solution.* (a) and (d) are functional, because they say what the product does. (b) and (e) are non-functional, because they say how fast and how cheaply. (c) is a rule about behaviour, so it is functional, but it is also a hard constraint: it must hold for every result, so it belongs in a filter and not in the ranking score. The labels matter less than noticing which requirements allow a trade-off, here (b) and (e), and which do not, here (c).

**Exercise 68.10.** Approving a fraudulent payment costs 90 and declining a legitimate one costs 10. Find the decline threshold. Then compute both costs for a payment with fraud probability 0.3 and say what to do.

*Solution.* The threshold is $10/(10+90)=0.1$. At 0.3, approving costs $0.3\times90=27$ and declining costs $0.7\times10=7$, so decline. The difference is 20, and the formula $(L+c)(p-p^\star)=100\times0.2$ gives the same number.

**Exercise 68.11.** A true value has variance 1 and the error of its proxy has variance 3, both Gaussian with mean zero. The winning candidate has a proxy score of 4. What is your best estimate of its true value?

*Solution.* Divide by $1+\sigma^2=4$, which gives 1. Only a quarter of the score's variance comes from the true value, so only a quarter of an extreme score should be believed.

**Exercise 68.12.** Two independent stages take 5 ms in 99.5% of requests and 60 ms otherwise. What is the 99th percentile of each stage, and what is that of the total?

*Solution.* Each stage is slow in 0.5% of requests, less than 1%, so each 99th percentile is 5 ms. The total is slow in $1-0.995^2=0.009975$, or 0.9975%, of requests, which is still just below 1%, so the 99th percentile of the total is 10 ms. With a third stage of the same kind the slow share is about 1.49%, and the 99th percentile of the total jumps from 15 to 70 ms. Percentiles do not add, and they can change suddenly.

**Exercise 68.13.** For each change, say whether it needs a new model or only a change of the decision rule: (a) the cost of a wrongly declined payment doubles; (b) fraudsters start using a new kind of card; (c) a new law forbids declining without human review.

*Solution.* (a) Only the rule: with $c$ doubled the threshold $c/(c+L)$ rises, and the probability estimates stay the same. (b) The model or its features: the relation between inputs and fraud has changed, so the probabilities are wrong. (c) The set of allowed actions: replace "decline" with "send to review", then recompute the regions with the cost and the daily capacity of reviewers.

### Interview level

**Exercise 68.14 (coding).** Write a function that chooses among actions. It receives the fraud probability, a table with the cost of each action when the payment is fraudulent and when it is not, and the set of allowed actions. It must never return a forbidden action. If nothing is allowed, it must fail clearly.

*Solution.* Filter first, then compare expected costs. The test compares the function with the analytic boundaries of the chapter.

```python
def g68_decide(p, costs, allowed):
    """costs[action] = (cost if fraud, cost if legitimate); returns the cheapest allowed action."""
    if not 0 <= p <= 1:
        raise ValueError("p must be a probability")
    feasible = [a for a in costs if a in allowed]
    if not feasible:
        raise ValueError("no allowed action")
    return min(feasible, key=lambda a: p * costs[a][0] + (1 - p) * costs[a][1])

g68_costs = {"approve": (200, 0), "challenge": (40, 1), "decline": (0, 10)}
g68_all = set(g68_costs)
for g68_i in range(1001):
    g68_p = g68_i / 1000
    g68_want = "approve" if g68_p < 1 / 161 else "challenge" if g68_p < 9 / 49 else "decline"
    assert g68_decide(g68_p, g68_costs, g68_all) == g68_want
assert g68_decide(0.9, g68_costs, {"approve", "challenge"}) == "challenge"
try:
    g68_decide(0.5, g68_costs, set())
except ValueError as g68_err:
    print("refused:", g68_err)
```

**Exercise 68.15 (debugging).** A colleague wrote the version below. All its tests pass in a country where every action is allowed. What goes wrong elsewhere, and why might nobody notice?

```python
# fragment
best = min(costs, key=expected_cost)
if best not in allowed:
    best = "decline"
```

*Solution.* The code takes the minimum over all actions and repairs the result afterwards. When the cheapest action is forbidden, the right answer is the cheapest action among the allowed ones, not a fixed fallback. In a country where challenges are unavailable, a payment with fraud probability 0.02 has costs 4 for approval and 9.8 for decline. The best action overall is the challenge, at $0.02\times40+0.98\times1=1.78$. The code then declines, although approving is less than half as expensive. The fallback "decline" may itself be forbidden. Nobody notices because the program does not fail and no fraud gets through; only good customers are lost, and they appear in no error log. The remedy is to filter before minimizing, and to monitor the share of each action by country.

**Exercise 68.16 (coding).** You may send at most $k$ warnings per day. For order $i$, a warning avoids a loss of $v_i$ with probability $q_i$ and costs $c$ to send. Which orders do you warn? Prove that your rule is best, and check it against brute force.

*Solution.* The expected net benefit of warning order $i$ is $b_i=q_iv_i-c$. The total is the sum of the $b_i$ of the chosen orders. Drop the orders with $b_i\le0$, because removing one from any plan never lowers the total. Among the others take the $k$ largest. If a plan leaves out an order with larger benefit than one it includes, exchanging the two raises the total, so no other plan can be better. Sorting by $q_i$ alone, the usual mistake, ignores that a likely delay may be harmless.

```python
from itertools import combinations
def g68_warn(q, v, c, k):
    gains = sorted(((qi * vi - c, i) for i, (qi, vi) in enumerate(zip(q, v))), reverse=True)
    return [i for b, i in gains[:k] if b > 0]

_g68rng = np.random.default_rng(6814)
for _ in range(300):
    n, k = int(_g68rng.integers(1, 9)), int(_g68rng.integers(0, 5))
    q, v = _g68rng.random(n), _g68rng.uniform(0, 20, n)
    total = lambda chosen: sum(q[i] * v[i] - 2 for i in chosen)
    best = max(total(s) for m in range(min(k, n) + 1) for s in combinations(range(n), m))
    assert abs(total(g68_warn(q, v, 2, k)) - best) < 1e-9
q, v = [0.9, 0.3], [5, 40]
assert g68_warn(q, v, 2, 1) == [1]        # net 10.0 beats net 2.5, although 0.9 > 0.3
print("warning rule equals brute force on 300 random cases")
```

**Exercise 68.17 (coding).** You have several policies, each with a revenue and a guardrail cost, and you may mix them at random across users. Find the best mixture whose average guardrail cost is at most $g$.

*Solution.* A mixture of many policies can be replaced by a mixture of at most two without losing anything. The reason is geometric: the points reachable by mixing form a convex polygon in the plane of cost and revenue, and the best allowed point lies on its boundary, which is made of segments between two policies. So try every single policy within the limit, and every pair with one policy on each side of the limit, mixed so that the average cost is exactly $g$.

```python
def g68_mix(policies, g):
    """policies: list of (R, G). Returns (best R, (i, j, share of j))."""
    options = [(R, (i, i, 0.0)) for i, (R, G) in enumerate(policies) if G <= g]
    for i, (Ri, Gi) in enumerate(policies):
        for j, (Rj, Gj) in enumerate(policies):
            if Gi < g < Gj:
                w = (g - Gi) / (Gj - Gi)
                options.append(((1 - w) * Ri + w * Rj, (i, j, w)))
    if not options:
        raise ValueError("no mixture satisfies the guardrail")
    return max(options)

assert g68_mix([(100, 1), (106, 2), (109, 4)], 3) == (107.5, (1, 2, 0.5))
for _ in range(200):                       # compare with random mixtures: none may do better
    pol = [(float(a), float(b)) for a, b in _g68rng.uniform(0, 10, (4, 2))]
    g = float(_g68rng.uniform(min(b for _, b in pol), 10))
    W = _g68rng.dirichlet(np.full(4, 0.4), 4000)
    R, G = W @ np.array(pol).T[0], W @ np.array(pol).T[1]
    best = g68_mix(pol, g)[0]
    if (G <= g).any():
        assert R[G <= g].max() <= best + 1e-9
print("no random mixture beats the pair solution")
```

The random search supports the argument but does not prove it. The proof is the geometric statement above.

**Exercise 68.18.** A new ranking model raises click-through rate by 6% in an A/B test, while purchases fall by 2%. The product manager asks whether the experiment is broken. What do you answer, and what do you do next?

*Solution.* The two numbers can both be right. Purchases per impression equal clicks per impression times purchases per click. If clicks rise by a factor of 1.06 and purchases fall by a factor of 0.98, purchases per click changed by $0.98/1.06\approx0.925$, a drop of about 7.5%. The model probably moved attractive but disappointing items up.

First check that both changes are larger than their uncertainty, computed per user, and that the assignment of users is balanced. Then compare which items gained impressions, and their purchase rate per click and return rate. If the explanation holds, do not launch. Change the ranking score from the click probability to an estimate of purchase value, for example the product of click probability, purchase probability after a click, and margin. Keep clicks as a diagnostic. The general lesson is that the model did what it was asked to do, and the request was wrong.

**Exercise 68.19.** You designed a system for 1,000 requests per second. One index server holds all item embeddings, one key–value store holds features, and four ranking servers are at 50% load. The interviewer says traffic is now 100 times larger. What changes?

*Solution.* Go through the resources one at a time and separate the load per request from the size of the data. Ranking servers hold no state, so their number grows with traffic: from 4 to about 400 at the same load, which makes cost the new problem and justifies batching, a smaller model for the first cut, and caching.

The index has not grown, because the catalogue is the same. It needs more **replicas** (complete copies that share the reads), not more **shards** (pieces that divide the data). Sharding would be the answer if the catalogue had grown, and it would make every request wait for all shards. The feature store reads user and item features for each request, so it needs partitioning by key, a cache for popular items, and batched reads. Logging also grows 100 times and may need sampling, with the sampling rate recorded.

Then ask about the shape of the traffic. If one item or one user receives a large share, adding partitions does not help, because a single key lives in one partition. The answer that says "we scale everything horizontally" misses the difference between these cases.

**Exercise 68.20.** A fraud system was designed with labels that arrive after a week. Now the interviewer says that confirmed labels arrive after six months. Which parts of the design survive?

*Solution.* Serving survives unchanged. Training, evaluation and monitoring do not. Training only on mature labels means that the newest usable example is six months old, while fraud patterns change in weeks. Use earlier signals as extra targets, such as customer complaints, manual reviews and card-issuer alerts, and check on old data how well they predict the final label. Do not count a recent payment without a chargeback as legitimate. Either exclude it or model the delay: if 40% of eventual chargebacks have arrived after one month, a month-old payment without one is still uncertain.

Put fast reactions outside the slowly trained model: rules, blocklists, and features such as the number of attempts from a device in the last hour. Monitor input distributions, score distributions and reviewer decisions daily, because the true loss will be known too late to raise an alarm. Finally, send a small random sample of payments, including low scores, to human review. This costs money and gives an unbiased early estimate.

**Exercise 68.21.** The ranking service must now answer in 30 ms at the 99th percentile. Today it takes 110: 15 for retrieval, 40 for reading features, 45 for the model, and 10 for policy and network. Assume that these values are typical times of slow requests, so adding them is a fair first estimate. What do you do?

*Solution.* No single repair is enough. Even with an instantaneous model, 65 ms remain. The structure must change. Ask first whether the whole answer must be fresh. If the page can show a precomputed list, compute the expensive ranking after each user action and store the result. The request then reads the list (perhaps 5 ms), checks availability, and re-orders the top 50 with a small model that uses session features (perhaps 10 ms).

If everything must be computed at request time, run retrieval and user-feature reading in parallel, keep item features in the memory of the ranking server instead of a remote store, score fewer candidates, and train a smaller model to imitate the large one (distillation, Chapter 27). Measure the loss of quality of each step separately. State the remaining risk: at 30 ms, a single slow remote read uses the whole budget, so every remote call needs a timeout and a default value.

**Exercise 68.22.** Offline AUC is 0.95. In production the model performs little better than chance. In what order do you check the possible causes?

*Solution.* Order the checks by how cheap they are and how much they exclude. First, replay: take a few hundred production requests, rebuild their features with the training code, and score them offline. If the features differ, the cause is skew. If the features agree and the scores differ, the wrong model version, preprocessing or calibration is deployed. Both checks take hours, not weeks.

Second, suspect the 0.95 itself. Look for a feature that is only known after the outcome, such as "account closed for fraud", and for the same user in training and test data. Repeat the evaluation with a split by time. A large fall reveals leakage or drift.

Third, compare populations. The offline test may contain only cases that the old system let through, or easy negatives chosen at random. Fourth, check the production label and metric: the delay, the join between predictions and outcomes, and the denominator. Retraining comes last, because it repairs none of these.

**Exercise 68.23 (design).** Design a system that finds abusive comments on a platform with 500 million daily users.

*Solution.* Start from the decision. For each comment the system may publish it, hide it, limit its distribution, or send it to a human. The questions that change the design are whether a comment must be checked before it appears, which kinds of abuse matter and how severe each is, how many languages are needed, and whether users can appeal. Assume checking before publication for the most severe kinds, with 100 ms available, and checking within minutes for the others.

*Scale.* If one user in five writes one comment a day, there are $10^8$ comments per day, about 1,160 per second on average and perhaps 6,000 at a peak of five times the average. This is modest traffic. The difficulty is elsewhere: abuse is rare, its form changes, and errors harm people in both directions. If 0.5% of comments are abusive, that is 500,000 per day. If a reviewer handles 500 cases a day, sending even 1% of all comments to review needs $10^6/500=2{,}000$ reviewers. Review capacity, not computing, is the scarce resource.

*Model path.* Use a cascade. Exact rules catch known illegal content and repeated spam. A small multilingual text classifier scores every comment and outputs a calibrated probability for each kind of abuse. Comments with an uncertain score go to a larger model that also reads the conversation, because "you are dead" is a threat in one context and a joke in a game. What remains uncertain and could be severe goes to humans, ordered by expected harm: probability times severity times expected number of views.

*Thresholds.* Hiding a harmless comment and leaving a threat visible have different costs, and the ratio differs by kind of abuse, so each kind has its own threshold, computed as in this chapter.

*Data.* User reports are plentiful but biased: some groups are reported unfairly, and abuse that nobody reports stays invisible. Human labels need a written policy, several annotators for difficult cases, and measured agreement. Label a random sample of all comments every day. It is the only way to estimate how much abuse the system misses.

*Evaluation.* Offline, report precision and recall for each kind and language at the chosen thresholds, never accuracy: a system that publishes everything has 99.5% accuracy. Check false-positive rates across dialects and groups. Online, measure views of abusive comments per 10,000 comment views, estimated from the random sample, together with the rate of successful appeals.

*Failure.* If the large model is unavailable, the small one decides with more cautious thresholds and the review queue grows, so the queue needs a priority and a limit. Attackers will misspell words and test the system, so keep the rules quick to update, watch for sudden changes in the text distribution, and add discovered evasions to training. Close with the main trade-off: checking before publication prevents harm and delays everyone's comments; checking afterwards is cheaper and lets some harm through.

**Exercise 68.24 (design).** Design a shopping assistant that recommends products through a conversation and can place orders. How do you structure it, and how do you evaluate quality and safety?

*Solution.* Separate three jobs. The *language model* understands the request, asks a clarifying question when two readings would lead to different products, and explains the results. The *recommendation services* (search, retrieval, ranking, stock and price lookup) supply facts. The *order service* carries out transactions. The model proposes a tool call such as `search(category, max_price, size)`. A deterministic gateway checks that the call is well formed and permitted for this user, and a purchase needs an explicit confirmation showing the item, total price and address. The model never states a price or stock level from memory; it may only repeat what a tool returned in this conversation.

*A typical request.* "I need running shoes for wet weather, under 100 euros." The model extracts the constraints, search returns 200 candidates that satisfy the price limit as a hard filter, the ranker orders them with the user's size and history, and the model presents three with reasons taken from product data. If the user says "the second one", the state of the conversation, stored outside the model, resolves which product that is.

*Quality.* Test the pieces separately before the whole. For retrieval, use recall on requests with known suitable products. For the constraints, compare extracted values with labelled conversations. For the explanations, check that each claim is supported by the product data. For whole conversations, use simulated and human-written tasks and count how often the right item ends in the basket and how many turns this takes. Online, run a randomized experiment on purchases net of returns, with the ordinary search page as the baseline. The conversation must beat the simpler product, not only look impressive.

*Safety.* List what must never happen: an order without confirmation, one user's data shown to another, an instruction hidden in a product description that the model obeys. Each has a control outside the model: the confirmation step, access checks in the tools, and treating retrieved text as data with no permission to trigger purchases. Test each with adversarial cases, and report the count of violations separately from average quality. After zero violations in 1,000 independent tests, the true rate can still be about 0.3% (Chapter 4, rule of three), so passing a test does not prove safety.

*Failure.* A payment request that times out may have succeeded. The order carries a unique key, so that a retry cannot create a second order, and the assistant says that the status is being checked.

**Exercise 68.25.** Here is the first minute of a candidate's answer to "design notifications for a social network". Say what is wrong and give a better opening. "I would use a transformer with user and post embeddings, trained on Spark and served on Kubernetes. Notifications go into Kafka. We store features in Redis. We optimize click-through rate."

*Solution.* Every noun may be a reasonable choice, but none has been justified, because the answer never says what is being decided. It optimizes clicks, although sending too many notifications makes people switch them off for good, a cost that clicks do not show. It gives no scale and no limit.

A better opening: "The decision is, for each user and each event, whether to send a notification now, later, or never. The goal is that people find the notifications useful and keep them on, so I will predict the probability that the user opens it and the probability that they disable notifications, and send when the expected benefit exceeds the expected cost. A daily cap per user is a hard limit. I assume 500 million users and 20 candidate events per user per day, so $10^{10}$ candidates a day, about 116,000 per second on average. A delay of a minute is acceptable for most events, so this can be a stream-processing system instead of a request path. I would start with a simple rule, messages from close friends only, as the baseline. Shall I go into the data first, or the decision rule?" It names no product, and the listener already knows what will be built and why.

The next block recomputes the small examples of this chapter, so that a wrong digit in the text would stop it.

```python
from statistics import NormalDist as _g68N
def g68_check_examples():
    close = lambda a, b, tol: abs(a - b) <= tol
    # losses, thresholds and the regret triangle
    assert close(math.log(1 + math.exp(-1)), 0.313, 5e-4)
    sig = lambda s: 1 / (1 + math.exp(-s))
    assert close(sig(1), 0.73, 0.002) and close(sig(6), 0.998, 5e-4)
    ps = 10 / 210
    assert close(210 * (0.03 - ps), -3.70, 1e-9) and close(210 * ps / 2, 5, 1e-9)
    assert close(0.5 * (ps / 2) * 5, 0.0595, 5e-5) and close(1 / 161, 0.0062, 5e-5) and close(9 / 49, 0.184, 5e-4)
    # proxies
    assert close(math.sqrt(2) * 1.539, 2.18, 0.005)
    wins = {n: (0.99 ** n) * (1 - 0.5 ** n) + (1 - 0.99 ** n) * 0.5 for n in (2, 10, 500)}
    assert [round(wins[n], 3) for n in (2, 10, 500)] == [0.745, 0.951, 0.503]
    # retraining, lock-in, funnel
    th = [0.0]
    for _ in range(4): th.append(1 + 0.5 * th[-1])
    assert th == [0, 1, 1.5, 1.75, 1.875]
    assert close(0.92 ** 20, 0.19, 0.002)
    val = {100: 5.0, 200: 6.0, 400: 6.6, 800: 6.9}
    assert max(val, key=lambda n: val[n] - 0.004 * n) == 200
    r_star, z = 4.384, _g68N()
    for n1, want in ((100, 0.51), (1000, 0.86)):
        cut = math.sqrt(2) * z.inv_cdf(1 - n1 / 100_000)
        assert close(1 - z.cdf(cut - r_star), want, 0.005)
    # latency and fanout
    assert close(1 - 0.99 ** 2, 0.0199, 1e-9) and close(0.9999 ** 16, 0.998, 5e-4) and close(0.99 ** 16, 0.851, 5e-4)
    assert 1 - 0.995 ** 2 < 0.01 < 1 - 0.995 ** 3
    # exercises
    assert close(0.98 / 1.06, 0.925, 5e-4) and close(1e8 / 86400, 1160, 5) and close(1e10 / 86400, 116_000, 300)
    assert close(0.02 * 40 + 0.98, 1.78, 1e-9)
    assert close(4 / 104, 0.038, 0.001) and close(ps / 2, 0.024, 0.001) and close(10 / 5010, 0.002, 1e-4)
    assert close(0.043 / 0.008, 5.4, 0.1)
    return "small examples confirmed"
print(g68_check_examples())
```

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
