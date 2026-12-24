# Monitoring, reliability, and production failure analysis

A shop has a system that recommends products. On Tuesday, every request gets an answer, all answers are fast, and no program has crashed. But people buy 8 percent less than last Tuesday.

What has happened? Perhaps a new model is worse. Perhaps a table with prices has not been updated since Sunday. Perhaps the purchases of the evening have not reached the statistics yet. Perhaps it is simply a holiday. A display that counts only errors shows a healthy system in all four cases.

A program that fails usually says so. A model that receives nonsense answers politely, with nonsense. This is why systems with models need more than ordinary monitoring. This chapter explains what to measure, how to recognize a real change among random movements, how to protect a service from small faults that grow, and how to find the cause when something goes wrong. At the end we study four failures that really happened, among them one in which a doubled file of model inputs took down a large part of the internet.

## Layers of signals

### From money to machines

Think of five layers. On top is the **business**: purchases, customers who stay, prevented fraud. This is what matters. But it moves for many reasons, and often late. Below it is the **quality of the model**: how many predictions were right? For this we need the truth, which may come after weeks. Then come the **predictions** themselves: how are the scores distributed, how many payments are blocked? This is visible at once. Then the **data**: are the inputs complete, fresh and plausible? At the bottom is the **system**: time, errors, load and cost.

A problem usually begins at the bottom and is noticed at the top. A table is not updated (data), the scores of new products fall (predictions), good products vanish from the first page (quality), and people buy less (business). So the lower layers warn earlier, and the upper ones say whether it matters.

### What does “healthy” mean?

First we need a number that says how well users are served, a **service-level indicator** (SLI). A good one is a share of good events: “requests answered correctly within 300 milliseconds, divided by all requests”. The **objective** (SLO) is the target, for example 99.9 percent in 30 days. The **agreement** (SLA) is a promise to customers, with a penalty. It is usually looser than the internal objective, so that one notices a problem before it costs money.

A service with a model needs additional indicators. How many requests were answered by the real model and not by an emergency solution? How old are the most important inputs? Are the predicted probabilities still right?

The objective also says how much may go wrong. With 99.9 percent, 0.1 percent may fail. This is the **error budget**. For 10,000 requests per minute, or 432 million in 30 days, it is 432,000 failed requests. If the budget is hardly touched, the team may try new things. If it is spent, it works on stability.

Reliability of parts multiplies. If each request needs the model (99.99 percent) and the store of inputs (99.9 percent), and both fail independently, only $0.9999\cdot0.999=99.89$ percent can succeed. With a good emergency solution for the store, it can be better than the store itself.

### Averages hide slow answers

99 percent of the requests take 50 milliseconds, and 1 percent take 5 seconds. The average is $0.99\cdot50+0.01\cdot5000=99.5$ milliseconds and looks fine. One request in a hundred is terrible.

So one looks at **percentiles**. The 99th percentile (p99) is the time within which 99 percent are finished. In this example, even it is only 50 milliseconds, because exactly 99 percent are fast. Only the p99.9 or the share of requests above one second shows the problem. Always look at several percentiles and at a share above a limit.

Slow parts add up in another way. If a page asks 20 services at the same time and each is slow in 1 percent of the cases, at least one is slow in $1-0.99^{20}=18$ percent.

### Waiting is not calculating

A time consists of parts: waiting, calculating, network. How long is the waiting? We take one server that needs the time $s$ per request on average, with $\lambda$ random arrivals per second. Two simple thoughts give the answer.

If a request spends the time $W$ in the system and $\lambda$ requests arrive per second, then on average $L=\lambda W$ requests are inside. (Ten new guests per hour who stay two hours each mean 20 guests.) This is **Little's law**. And a new request finds these $L$ requests before it. It must wait for them and then be served itself, so $W=(L+1)s$. (Here we assume that the remaining time of the request that is just being served is also $s$ on average. This is true if the service times vary strongly in a certain random way.) Insert the first into the second:

```math
W=(\lambda W+1)s\quad\Longrightarrow\quad W=\frac s{1-\lambda s}=\frac s{1-\rho},\qquad\rho=\lambda s.
```

$\rho$ is the share of the time in which the server is busy. At 80 percent, a request takes five times its calculation time, and at 95 percent twenty times. So “it has become slow” often means that requests *wait* longer, although nothing calculates more slowly. Measure both separately. And plan servers for 60 to 70 percent, not for 95.

## Alerts from the error budget

### How fast is the budget being spent?

When should a person be woken at night? “If more than 1 percent of the requests fail” is a common rule, and a poor one. Three bad minutes can trigger it, although they cost almost nothing. A rate of 0.8 percent for ten hours does not trigger it, although it costs much.

A better question is: how fast are we using up the budget? The **burn rate** is the share of failed requests divided by the allowed share. With 0.1 percent allowed and 0.5 percent failing, it is 5. The budget for 30 days would be gone after 6 days. In general, if the burn rate is $b$ during $w$ hours of a period of $T$ hours, the used part of the budget is

```math
\frac{b\thinspace w}T,
```

provided that the traffic is even. If an hour contains many more requests than others, use the number of requests instead of the hours.

From this follow the limits that are used in practice. “Wake somebody if 2 percent of the monthly budget were spent within one hour” means $b=0.02\cdot720/1=14.4$. “If 5 percent were spent within six hours” means $b=0.05\cdot720/6=6$.

Three properties follow. **A bad fault is found quickly.** If everything was fine before and a fault with burn rate $b$ begins, the average over the window reaches the limit $b_0$ after about $wb_0/b$. With 10 percent errors, the burn rate is 100, and the first rule reacts after $60\cdot14.4/100\approx9$ minutes. **A very slow loss is never found** by these two rules. For a burn rate between 1 and 6, there is a third rule over three days, which writes a task instead of waking somebody. **The alarm does not stop at once**, because the bad minutes stay in the window for an hour. So one demands in addition that the limit is exceeded in the last five minutes too.

The laboratory compares the rules for a service with 10,000 requests per minute.

```python
import numpy as np, math
# Burn-rate alerting for a 99.9% availability SLO over 30 days (error budget 0.1% of requests).
# Minute-level traffic of 10,000 requests; baseline error rate 0.02%; incidents of three severities.
br_rng = np.random.default_rng(7701)
budget, T = 0.001, 30 * 24 * 60                          # error-budget fraction; minutes in the window
def br_series(incidents, minutes=T):
    rate = np.full(minutes, 0.0002)
    for start, dur, r in incidents: rate[start:start + dur] = r
    return br_rng.binomial(10_000, rate) / 10_000
def br_window(err, w):                                   # mean error rate over the trailing w minutes
    c = np.concatenate([[0], np.cumsum(err)]); idx = np.arange(1, len(err) + 1)
    return (c[idx] - c[np.maximum(idx - w, 0)]) / np.minimum(idx, w)
rules = {
    "static: error rate > 1% for 5 min": lambda e: br_window(e, 5) > 0.01,
    "burn > 14.4 over 1 h": lambda e: br_window(e, 60) / budget > 14.4,
    "burn > 14.4 over 1 h and 5 min, or > 6 over 6 h and 30 min": lambda e:
        ((br_window(e, 60) / budget > 14.4) & (br_window(e, 5) / budget > 14.4)) |
        ((br_window(e, 360) / budget > 6) & (br_window(e, 30) / budget > 6)),
}
print(f"budget for 30 days: {budget * T * 10_000:,.0f} failed requests; a burn rate b sustained for w hours "
      f"consumes b*w/720 of it (14.4 for 1 h = {14.4 / 720:.0%}, 6 for 6 h = {6 * 6 / 720:.0%})")
quiet = br_series([])
for name, rule in rules.items():
    fires = rule(quiet); pages = np.sum(fires[1:] & ~fires[:-1]) + fires[0]
    out = [f"false pages in 30 quiet days {pages}"]
    blip = br_series([(10_000, 3, 0.03)])
    out.append(f"pages on a 3-minute 3% blip (0.2% of budget): {bool(rule(blip)[10_000:10_100].any())}")
    for label, r in [("10%", 0.10), ("2%", 0.02), ("0.8%", 0.008)]:
        err = br_series([(10_000, 600, r)]); hit = np.flatnonzero(rule(err)[10_000:10_600])
        if hit.size:
            used = err[10_000:10_000 + hit[0] + 1].sum() / (budget * T)
            out.append(f"{label} errors detected after {hit[0] + 1} min ({used:.1%} of budget)")
        else:
            out.append(f"{label} errors missed for 10 h ({err[10_000:10_600].sum() / (budget * T):.1%} of budget)")
    err = br_series([(10_000, 30, 0.10)]); f = rule(err)
    out.append(f"still firing {int(f[10_030:10_400].sum())} min after a 30-min outage ended")
    print(f"{name}\n    " + "; ".join(out))
```

| Event | More than 1 % errors in 5 minutes | Burn rate, one hour | Both rules with short windows |
|---|---|---|---|
| 3 minutes with 3 % errors (0.2 % of the budget) | Alarm | Silent | Silent |
| 10 % errors | After 1 minute | After 9 | After 9 |
| 2 % errors | After 3 minutes | After 44 | After 43 |
| 0.8 % errors for 10 hours (11 % of the budget) | Missed | Missed | After 266 minutes |
| Alarm after the end of a 30-minute fault | 4 minutes | 51 | 28 |

### Practice when both average and p99 hide a slow tail

Take the example with 50 milliseconds and 5 seconds again, with the target “99.9 percent within one second”. The share of slow requests is 1 percent, and 0.1 percent is allowed. The burn rate is 10. The monthly budget is gone after three days, while the average and the p99 look perfect.

And note what is counted. “99.9 percent of the *time*” allows 43 minutes per month. “99.9 percent of the *requests*” is stricter for a failure at noon, when most requests come, than for one at night.

## Data monitoring comes first

### Four ways in which data go wrong

**The form changes.** A column is renamed, or a number becomes a text. A check at the entrance finds this.

**The meaning changes.** The column is still called “price” and is still a number, but since yesterday it is in cents. Every check of the form passes. The average price is suddenly 100 times higher. Such errors are found only by comparing distributions, and by comparing the value at training time with the value at serving time for the same request (Chapter 73).

**The data are old.** Each table has an age. For each, write down how old it may be: prices 10 minutes, customer profiles one day. The age belongs into the objective.

**The data are missing, and nobody notices.** A lookup fails, and the program inserts a zero. The column is then never empty. But “zero purchases in the last month” is a statement, and the model believes it. So count how often a default value was inserted, for each input. If this share rises from 1 to 8 percent, something is broken.

For categories, count the unknown ones. If 1 percent of the products had an unknown category and now 20 percent have one, somebody has introduced new categories, or a new country has been connected.

### Measuring how much a distribution has changed

Suppose that 50, 30 and 20 percent of the orders were small, medium and large. Today the shares are 40, 30 and 30. How large is the change?

The **population stability index** (PSI) adds up (new share − old share) · ln(new share / old share):

```math
(0.4-0.5)\ln\frac{0.4}{0.5}+0+(0.3-0.2)\ln\frac{0.3}{0.2}=0.022+0+0.041=0.063.
```

Each term is positive or zero, because the difference and the logarithm always have the same sign. Values above 0.1 are often called noticeable and above 0.2 large. These are customs and not laws.

The **Kolmogorov–Smirnov** distance (KS) compares the shares up to each limit. Up to “small” it is 50 against 40 percent, up to “medium” 80 against 70. The largest difference is 0.10. The **Wasserstein** distance asks how far one must move the mass to turn one distribution into the other. For a number whose whole distribution is shifted by 0.1, it is 0.1. So it has the unit of the number and is easy to understand.

### Why a significance test is the wrong alarm

With 500,000 values per day, the mean of a standardized input has a standard error of 0.0014, and the difference of two days 0.002. A shift by 0.02 is ten standard errors. Every test says “significant”. But a shift by one fiftieth of a standard deviation changes no decision.

With much data, *everything* is significant, because no two days are really equal. So set limits for the *size* of the change and not for the p-value. In the laboratory, the shift by 0.02 has a p-value of $10^{-17}$ and a PSI of 0.0005. A shift by 0.5 has a PSI of 0.24.

### Looking at all inputs together

Each input alone can look normal while their combination is new. Before, young customers bought cheap things and old ones expensive things. Now it is the other way round. The distribution of the age is unchanged, and so is that of the prices.

A simple trick finds this. Mix 10,000 old and 10,000 new cases, and train a small model to tell which is which. If it is right in 50 percent of new test cases, it finds no difference. If it is right in 65 percent, something has changed, and the most important inputs of this small model show what. This is a **domain classifier**. It also works for texts and images, if one uses their vectors as inputs.

### Which changes matter?

Not every change is bad. The share of umbrellas rises when it rains. Suppose that the input “temperature” has a PSI of 0.40 and “price” only 0.08. We take 1,000 old cases and replace their temperature by values of today. The predictions change by 0.1 percent on average. With the prices of today, they change by 3 percent. So the small change of the price is the important one. Sort the daily list by this effect and not by the PSI. An input that the model hardly uses may drift as it likes.

## Prediction, calibration, and label-based monitoring

### Scores

The scores of the model are the best early signal, because every broken input finally shows in them. Watch the average, the share above the decision limit, and for rankings the scores of the first places and from which sources the shown items come. Compare with the same weekday.

### Are the probabilities still right?

If the model says 3 percent for 10,000 loans, about 300 should fail. The ratio of predicted to real cases should be close to 1. This is **calibration** (Chapter 11). It matters wherever the number itself is used, for example for a price or a limit.

Always look at groups. Suppose that 9,000 loans are of a safe type and 1,000 of a risky one. The model predicts 2 percent for the safe ones and 5 for the risky ones, so $180+50=230$ failures. In reality, 1.5 percent of the safe ones and 9.5 percent of the risky ones fail, which are $135+95=230$. The total is perfect. But the risky loans are much too cheap, and there the bank loses money.

### Three kinds of change

The books use three names, and “drift” and “shift” mean the same.

**The inputs change, the rule stays.** More young customers come, but a young customer behaves as before. This is **covariate shift**. A good model can still be right.

**The frequency of the result changes.** There is twice as much fraud, but a fraudulent payment looks as before. This is **label shift**. The order of the scores is still good, but all probabilities are too low. Recalibration is enough.

**The rule changes.** Fraudsters now use small amounts that were harmless before. This is **concept shift**. The model must learn anew.

### Estimating quality before labels arrive, and the assumptions it needs

For fraud, the truth comes after two months. Can we know today how good the model is? Partly, with an assumption.

**From the confidence.** A calibrated model that says 0.9 is right in 90 percent of such cases. If it says 0.2 for “fraud”, it decides “no fraud” and is right with 80 percent. Four predictions of 0.9, 0.7, 0.6 and 0.2 have the expected accuracy $(0.9+0.7+0.6+0.8)/4=0.75$. This works as long as the model is calibrated on today's data. That is so for a covariate shift.

A variant asks only which cases are above a limit. On old data, 80 percent of the answers were right, and 80 percent of the cases had a confidence above 0.7. If today only 72 percent are above 0.7, the estimate is 72 percent. This is called **average thresholded confidence** (Garg et al., 2022). It needs less from the calibration, but it rests on the same assumption.

**From the errors that we know.** On old data, the model reports 80 percent of the frauds and also 10 percent of the honest payments. Today it reports 17 percent of all. If the share of fraud is $q$, then $0.80\thinspace q+0.10\thinspace(1-q)=0.17$, so $q=0.07/0.70=10$ percent. This is **black-box shift estimation**. It works if frauds and honest payments each look as before, that is, for a label shift.

If the rule itself changes, both methods are blind. The inputs look normal, the scores look normal, and the answers are wrong. The laboratory makes this visible.

```python
# Estimating a deployed classifier's quality without labels. Source: two Gaussian classes, prior 0.3.
# The model is calibrated on the source. Three kinds of shift in production, with no production labels:
# (1) covariate shift that keeps P(y|x) (inputs resampled toward large x); (2) label shift to prior 0.1; (3) concept shift (P(y|x) changes).
ls_rng = np.random.default_rng(7704)
def ls_sample(n, prior, covariate=False, concept=False):
    y = ls_rng.random(n) < prior
    x = ls_rng.normal(np.where(y, 1.0, -1.0), 1.0)
    if covariate:                                              # resample by x only: P(y|x) is unchanged
        keep = ls_rng.random(n) < np.exp(0.8 * np.minimum(x, 3.0) - 2.4); x, y = x[keep], y[keep]
    if concept: y = ls_rng.random(x.size) < 1 / (1 + np.exp(-(1.0 - 2 * x)))   # the relationship reverses
    return x, y
def ls_model(x, prior=0.3):                                    # Bayes posterior under the source distribution
    return 1 / (1 + np.exp(-(2 * x + math.log(prior / (1 - prior)))))
xs, ys = ls_sample(100_000, 0.3); ps = ls_model(xs)
tpr, fpr = np.mean(ps[ys] > 0.5), np.mean(ps[~ys] > 0.5)      # confusion rates on labelled source data
print(f"source accuracy {np.mean((ps > 0.5) == ys):.4f}")
for name, kw in [("covariate shift", dict(prior=0.3, covariate=True)), ("label shift", dict(prior=0.1)),
                 ("concept shift", dict(prior=0.3, concept=True))]:
    x, y = ls_sample(300_000 if kw.get('covariate') else 100_000, **kw); pt = ls_model(x)
    conf_est = np.mean(np.maximum(pt, 1 - pt))                 # expected accuracy if the model is calibrated here
    bbse = (np.mean(pt > 0.5) - fpr) / (tpr - fpr)             # black-box shift estimate of the positive rate
    print(f"{name:15s}: true accuracy {np.mean((pt > 0.5) == y):.4f}, confidence-based estimate {conf_est:.4f}; "
          f"positive rate true {y.mean():.4f}, BBSE {bbse:.4f}, mean prediction {pt.mean():.4f}")
```

| Change | True accuracy | Estimate from the confidence |
|---|---|---|
| Other inputs | 85.2 % | 85.3 % |
| Other frequency | 90.2 % | 87.8 % |
| Other rule | 13.5 % | 86.1 % |

In the last row the model is worse than a coin, and the display shows 86 percent. For the changed frequency, the second method finds a share of 9.85 percent instead of the true 9.90, while the average score suggests 19. So estimates without labels are useful, but they can never replace a small regular sample with checked truth.

### Which cases should people check?

The model reports 1 percent of the payments. If people check only these, we learn how many reports are right. We never learn how many frauds were *missed*. If we check 200 payments at random, only about two are fraud, and we learn little.

So take different shares and calculate them back. Of 100,000 payments, 1,000 were reported and 99,000 not. We check 100 of the reported ones and find 60 frauds. We check 400 of the others and find 2. Each checked reported case stands for 10, and each of the others for 247.5. So there are about $60\cdot10=600$ frauds that were reported and $2\cdot247.5=495$ that were missed. The model finds $600/1095=55$ percent of the frauds. The simple count “60 of 62” would have said 97.

The 495 is very uncertain, because it comes from two cases. To improve it, divide the unreported payments once more by the score. Those just below the limit contain most of the missed frauds, so check more of them. Always write down with which probability a case was chosen. Without it, the calculation is impossible later.

### When the truth comes late

A purchase is often made days after a click. Yesterday's clicks have led to few purchases so far. A display that shows this as “conversion fell by 70 percent” causes a false alarm every morning.

There are two remedies. Show only days whose waiting time is over, with the note “complete until 3 March”. Or correct for the delay. If the delay has an average of three days with the usual falling curve, a share of $1-e^{-t/3}$ has arrived after $t$ days. After one day it is 28 percent. So divide what has been seen by this share. In the laboratory, the visible rate falls from 9.8 percent for the oldest day to 2.7 for the newest. After the correction, all are between 9.6 and 10.5, and the truth is 10. The newest days are the least certain, because few purchases have been seen. And if the *delay* changes, for example because of a strike of the parcel service, the correction is wrong.

Faster hints help too: “put into the basket” comes within minutes. But check regularly whether it still predicts the purchase.

### When the model creates its own data

A recommender shows popular items, these are clicked, and so they become even more popular. After months, the system knows only a small part of the catalogue. No single day looks bad. So watch slow quantities: which share of the impressions goes to the top 1 percent of the items, how many items are shown at all, and how many new ones get a fair chance.

## Retrieval, embeddings, and indexes

A system that first collects candidates and then sorts them has a special weakness. If one of five sources of candidates fails, the others fill the page. Nothing looks broken. So record from which source each shown item comes. If a source falls from 20 to 2 percent, look there.

For a vector index (Chapter 82), compare some real queries with exact search every hour. Measure how long a new document takes until it can be found: insert a test document and search for it. And watch the best similarity. If it falls suddenly, the model of the queries and the index no longer match.

For answers from documents (Chapter 88), record in addition how often nothing was found, how many answers cite a source, and whether the source supports the answer.

## Language-model products: quality without labels

### Weak signals together

An assistant has answered 100,000 questions today. How many answers were wrong? Nobody says so. We have only hints.

Users give some without wanting to: they ask for a new answer, write “no, I meant…”, copy the text, or ask for a person. Only few click on a thumb, and mostly when they are angry. Each hint is biased, but a *change* of it means something.

The system gives others: the length of the answers, the share of refusals, answers cut off at the limit, failed calls of tools, the time to the first word and between words, and the share of stored prompts that could be reused. If the average answer grows from 300 to 500 tokens after a change of the instruction, cost and time grow too.

### The meters of a language-model server

Ordinary meters are not enough here, because requests differ so much. One request with 100,000 tokens is more work than a thousand short ones.

| Meter | What it tells | A typical cause if it gets worse |
|---|---|---|
| Time to the first word | Waiting and reading of the prompt | Long prompts, empty prefix cache |
| Time per further word | Speed of writing | Too large batches, one hot accelerator |
| Tokens waiting | Load, better than the number of requests | Too few machines, one large customer |
| Memory for running conversations | Reserve | Long answers; then requests are interrupted |
| Share of prompts found in the prefix cache | Saved work | A date at the beginning of the instruction |
| Answers cut off at the limit | Lost quality | Limit too low, endless repetition |
| Average length of the answers | Cost | New instruction or new model |

The fifth line has a story behind it. Somebody adds “Today is 24 December, 10:42” at the *top* of the instruction. The answers stay the same. But no two prompts begin equally any more, nothing can be reused, and the time to the first word triples. No test of quality sees this (Chapter 89).

### Correcting a judge's rate

A second model reads a sample and marks bad answers. It makes mistakes. Suppose that it recognizes 85 percent of the bad answers and also marks 5 percent of the good ones. If 6 percent of all answers are really bad, it marks $0.85\cdot0.06+0.05\cdot0.94=0.098$. The display shows 9.8 percent instead of 6. Most of the difference comes from the many good answers.

This is the same equation as for the fraud. Let $a$ be the marked share, $s$ the share of bad ones that are recognized, and $c$ the share of good ones that are left alone. Then

```math
a=s\pi+(1-c)(1-\pi)\quad\Longrightarrow\quad\pi=\frac{a+c-1}{s+c-1}=\frac{0.098-0.05}{0.80}=0.06.
```

To know $s$ and $c$, people must check some answers, bad and good ones. The result is uncertain for three reasons: the sample is finite, and $s$ and $c$ are only estimated. Their contributions add up:

```math
\mathrm{Var}(\hat\pi)\approx\frac1{(s+c-1)^2}\Big[\frac{a(1-a)}n+\pi^2\frac{s(1-s)}{n_+}+(1-\pi)^2\frac{c(1-c)}{n_-}\Big].
```

Here $n$ is the number of judged answers, and $n_+$ and $n_-$ are the numbers of checked bad and good ones. Where does this come from? A small error in $a$ changes $\pi$ by the error divided by $s+c-1$. An error in $s$ changes it by $-\pi$ times this, and an error in $c$ by $1-\pi$ times this. Independent errors add up as squares. Put in $n=3000$ and $n_+=n_-=200$: the three terms in the brackets are $2.9\cdot10^{-5}$, $0.2\cdot10^{-5}$ and $21\cdot10^{-5}$. The third is by far the largest. So more judged answers hardly help. More *checked good answers* do. In the laboratory, the interval contains the truth in 94 percent of 2,000 repetitions.

```python
# Monitoring a hallucination rate with an LLM judge. True rate 6%; the judge's sensitivity and specificity
# are estimated on a 400-item human-labelled gold set (half positive by design); 3,000 production answers
# are judged. Rogan-Gladen correction with a delta-method 95% interval that includes the gold-set error.
jd_rng = np.random.default_rng(7705)
sens, spec, rate = 0.85, 0.95, 0.06
def jd_once(n_gold=400, n_prod=3000):
    se_hat = jd_rng.binomial(n_gold // 2, sens) / (n_gold // 2)
    sp_hat = jd_rng.binomial(n_gold // 2, spec) / (n_gold // 2)
    a = jd_rng.binomial(n_prod, rate * sens + (1 - rate) * (1 - spec)) / n_prod
    pi = (a + sp_hat - 1) / (se_hat + sp_hat - 1); J = se_hat + sp_hat - 1
    var = (a * (1 - a) / n_prod + pi ** 2 * se_hat * (1 - se_hat) / (n_gold // 2)
           + (1 - pi) ** 2 * sp_hat * (1 - sp_hat) / (n_gold // 2)) / J ** 2
    return a, pi, math.sqrt(var)
runs = np.array([jd_once() for _ in range(2000)])
cover = np.mean(np.abs(runs[:, 1] - rate) <= 1.96 * runs[:, 2])
print(f"raw judge-flag rate {runs[:, 0].mean():.4f}; corrected {runs[:, 1].mean():.4f} (true {rate}); "
      f"mean interval half-width {1.96 * runs[:, 2].mean():.4f}; coverage {cover:.3f}")
```

If the judge itself gets a new version, all numbers jump. So store its version, and check both versions on the same answers before the change.

### Has the model behind the interface changed?

Many products use a model of another company. It can change without notice, or the way of calculating it can change, for example through stronger rounding. How do we notice?

Ask a few fixed questions every day and compare the *distribution* of the answers. In the laboratory, we ask one question 200 times and count the first word. The probability of the usual word falls from 47 to 38 percent. A permutation test finds this on 80 percent of the days: mix today's and the old answers at random many times, and see how often the difference is as large as the real one.

If the interface also reports the probability of the word, a single question is enough, because the probability itself is no longer hidden by chance. In the laboratory, the same change is always found. Chauvin et al. (2025) use this and report that they can notice even one additional training step.

A second program should always run: 50 tasks of your own product with checkable results, once per hour.

### Agents

An agent that books a journey makes 30 calls of models and tools. If the result is wrong, which step was it? For this, one records a **trace**: a tree with the task at the top, each step below it, and for each step the input, the output, the time, the cost and the version. OpenTelemetry, a common standard for such records, has had names for the steps of language models since 2025, and they still change.

Typical signs of an agent in trouble are the same call with the same input several times, growing numbers of steps, tools that return errors which the agent ignores, and a final “done” although the last test failed. Such rules are cheap and run on every trace. A judge reads only a sample and all suspicious ones. The contents can be private. So remove names and secrets *before* storing, and delete after a fixed time.

## Detection and alerting

### First remove what is normal

At night people buy less than at noon. An alarm “fewer than 100 purchases per minute” rings every night. So compare with the same hour of the same weekday in the last weeks, or with a forecast. For example, on the last four Tuesdays at 14 o'clock there were 980, 1,020, 1,010 and 990 purchases. The mean is 1,000 and the standard deviation 18. Today there are 940. The rest is $-60$, or $-3.3$ standard deviations. Without this comparison, 940 would look like a good hour, because the average of the whole day is 600.

What remains is the **residual**. Divide it by its usual spread. Four values are few for a spread, so one usually takes it from all hours together. Then 0 means normal, and values beyond 3 are rare. Holidays need a list of their own.

### Small changes that last

A single value of 3 is an alarm. But what about values of about 1 for ten hours? Each is harmless, and together they are not. The **CUSUM** method collects such evidence. It keeps a sum $S$. For each new value $z$, it adds $z-k$, and it never goes below zero:

```math
S\leftarrow\max(0,\ S+z-k).
```

It rings when $S$ exceeds $h$. An example with $k=0.5$ and $h=4$: the values 1.2, 0.3, 1.5, 2.0, 0.9 and 1.4 give the sums 0.7, 0.5, 1.5, 3.0, 3.4 and 4.3. The sixth value triggers the alarm, although none was above 2.

Why exactly this? Compare two explanations for a value $z$: “no change”, a normal curve around 0, and “shifted by $\delta$”, a normal curve around $\delta$. The logarithm of the ratio of the two densities is $-\frac{(z-\delta)^2}2+\frac{z^2}2=\delta\big(z-\frac\delta2\big)$. So with $k=\delta/2$, the method adds up exactly the evidence for a shift by $\delta$. Zero means that the evidence speaks for “no change”, and we begin again.

The average number of values until an alarm is called the **average run length** (ARL).

How often does it ring for nothing, and how late does it ring in earnest? There is a good approximation by Siegmund. With $\Delta=\mu-k$ and $b=h+1.166$, the average number of values until the alarm is

```math
\mathrm{ARL}\approx\frac{e^{-2\Delta b}+2\Delta b-1}{2\Delta^2},
```

where $\mu$ is the true mean, 0 without a change. For $k=0.5$ and $h=4$ without a change, $\Delta=-0.5$ and $b=5.166$, so it is $(e^{5.166}-5.166-1)/0.5=338$. With a shift by 1, it is 8.3. If the limit is raised from 4 to 5, the false alarms become almost three times rarer, and the delay grows by only two values. The program confirms it. Among all methods with equally rare false alarms, CUSUM has the smallest delay in the worst case (Moustakides, 1986).

```python
# CUSUM on standardized residuals z_t ~ N(mu, 1): S_t = max(0, S_{t-1} + z_t - k), alarm when S_t > h.
# Average run length (ARL) by simulation against Siegmund's approximation
# ARL(mu) ~ (exp(-2 D b) + 2 D b - 1) / (2 D^2), with D = mu - k and b = h + 1.166.
cs_rng = np.random.default_rng(7702)
def cs_arl(mu, k, h, runs):                              # all runs advance together, one step at a time
    S = np.zeros(runs); length = np.zeros(runs, dtype=np.int64); alive = np.ones(runs, bool); t = 0
    while alive.any():
        t += 1
        S[alive] = np.maximum(0.0, S[alive] + cs_rng.normal(mu, 1.0, alive.sum()) - k)
        done = alive & (S > h); length[done] = t; alive &= ~done
    return length.mean()
def siegmund(mu, k, h):
    D, b = mu - k, h + 1.166
    return b * b if abs(D) < 1e-12 else (math.exp(-2 * D * b) + 2 * D * b - 1) / (2 * D * D)
k = 0.5
for h in [3.0, 4.0, 5.0]:
    a0 = cs_arl(0.0, k, h, 2000); a1 = cs_arl(1.0, k, h, 4000)
    print(f"k={k}, h={h}: ARL with no shift {a0:7.0f} (Siegmund {siegmund(0, k, h):7.0f}); "
          f"delay after a 1-sd shift {a1:5.2f} (Siegmund {siegmund(1.0, k, h):5.2f})")
```

### Many displays at once

338 hours between false alarms sounds good. With 200 displays, there is one every 1.7 hours.

If 200 metrics are tested every hour at 5 percent, 240 false alarms arise per day. Bonferroni divides the 5 percent by the number of tests. Then almost nothing false remains, but much that is true is lost. Benjamini–Hochberg limits the *share* of false ones among the alarms. Sort the p-values and compare the $j$-th smallest of $m$ with $0.05\thinspace j/m$. Everything up to the last one below its limit is reported. In the laboratory, five of 200 metrics really change.

```python
from math import erfc
# 200 metrics are tested every hour for a day (4,800 tests); 5 metrics have a real shift for the whole day.
# Compare a per-test 5% threshold, Bonferroni and Benjamini-Hochberg at a 5% false-discovery rate.
mm_rng = np.random.default_rng(7703)
m, hours = 200, 24
shift = np.zeros(m); shift[:5] = 3.5                         # shifted metrics: z-score mean 3.5
z = mm_rng.normal(shift[:, None], 1.0, (m, hours))
p = np.vectorize(lambda x: 0.5 * erfc(x / math.sqrt(2)))(z).ravel()      # one-sided p-values
truth = np.repeat(shift > 0, hours)
def report(name, reject):
    print(f"{name:28s}: alerts {reject.sum():4d}, true {np.sum(reject & truth):3d} of {truth.sum()}, false {np.sum(reject & ~truth):3d}")
report("per-test 5%", p < 0.05)
report("Bonferroni (5% / 4,800)", p < 0.05 / p.size)
order = np.argsort(p); ranked = p[order] <= 0.05 * np.arange(1, p.size + 1) / p.size
k = np.flatnonzero(ranked).max() + 1 if ranked.any() else 0
bh = np.zeros(p.size, bool); bh[order[:k]] = True
report("Benjamini-Hochberg (FDR 5%)", bh)
```

| Method | Alarms | Of these right (of 120) | False |
|---|---|---|---|
| Each at 5 % | 342 | 116 | 226 |
| Bonferroni | 27 | 27 | 0 |
| Benjamini–Hochberg | 86 | 84 | 2 |

### An alarm that people take seriously

A team that gets 30 alarms per night reads none. Such **alert fatigue** is itself a danger. Some rules help.

Wake people only for **symptoms** that users feel: errors, slow answers, a collapsed distribution of scores, many emergency answers. A table that is a bit late is a possible cause and goes into the list of tasks. Group alarms that have the same origin: if one table is late, 40 inputs are late, and one message is enough. Consider the size of the group: minus 10 percent among 100 customers is noise, and among a million it is a disaster. Each alarm links to a page that says what to do first. And once per month, delete every alarm that nobody has acted on.

### From the number to the case

A curve says *that* something is slow. To see why, one needs single requests. A **trace** follows one request through all services and shows the time of each part. Storing all of them is too expensive. A random sample misses the rare bad ones. So decide *after* the request is finished: keep all errors, all slow ones, and 1 percent of the rest.

Each point of a curve should lead with one click to an example, an **exemplar**. And each record must contain the versions of model, inputs, index, instruction and program. Without them, the question “since when, and with which version?” cannot be answered.

### Following one complaint to its cause

A customer writes: “My payment of 12 euros was blocked on Monday.” How do we get from this to an answer?

We look for the number of the payment. The record says: Monday 9:14, model version 31, score 0.93, limit 0.90, and the 40 inputs with their ages. We calculate the score again with version 31 and the stored inputs and get 0.93. So the model did what it should do with these inputs. The fault is not in the calculation.

Now we look at which inputs made the score so high. We replace one after the other by its usual value. With “payments in the last hour” the score falls from 0.93 to 0.12. The record says 57 payments. The customer had made one.

Where do the 57 come from? The record names the table and its version. The program that fills it was changed on Monday at 8:50. It now counts per *telephone network* and not per customer, because a key was renamed. All customers of one small network share the count.

So one complaint has led to a fault that affected 3,100 customers. Why did no alarm ring? The input was complete, fresh, and a plausible number. Its total distribution had hardly changed. But for this one network it had jumped. We add this group to the comparison, and we add a test: the number of payments in the last hour must fit the customer's own list of payments.

Every step used something that had been stored *before*: the inputs as they were at that moment, the versions, and the origin of the table. If only the current values had been there, the search would have ended after the first step.

## Cohorts, rare subgroups, and fairness

The total can look good while one group suffers: one country, one telephone, new customers. So calculate the most important metrics for each group, with their uncertainty. Small groups need longer periods. For groups that must not be treated worse, compare error rates and decisions regularly (Chapter 59).

There is also a calculation behind this. One percent of all requests goes to a broken machine, and all of them fail. The total success falls from 95.0 to 94.05 percent. To see this with three standard errors, we need about 4,700 requests. If we look at each machine separately, 47 requests in total are enough, of which the broken machine gets less than one on average. In practice one waits for some more. The rule behind it: dilution by a factor of 100 makes the drop 100 times smaller and the necessary number of requests 10,000 times larger, while the group receives only a hundredth of them. So looking at the right group is 100 times faster. This is why every record needs its machine, region and version.

### Tell a change in traffic from a change in quality

Yesterday 80 percent of 10,000 requests came from computers and 20 percent from phones. Today it is the other way round. Computers are served in time in 99 percent of the cases and phones in 95, on both days. The total has fallen from 98.2 to 95.8 percent, although nothing has become slower.

To separate the two effects, calculate today's rates with yesterday's shares: $0.8\cdot0.99+0.2\cdot0.95=98.2$. So the whole difference comes from the new mixture. Both numbers matter. Users really experience 95.8. But the search for a slower program would be in vain. Ask instead why so many phones came, and why phones are slower at all.

```python
from fractions import Fraction

desktop_success, mobile_success = Fraction("0.99"), Fraction("0.95")
yesterday_mix, today_mix = Fraction("0.8"), Fraction("0.2")
def deadline_success(desktop_share):
    return desktop_share * desktop_success + (1 - desktop_share) * mobile_success

assert deadline_success(yesterday_mix) == Fraction("0.982")
assert deadline_success(today_mix) == Fraction("0.958")
```

## Defences against silent failures

Do not wait until somebody complains. Ask the system questions whose answers you know.

**Fixed examples.** A set of 500 inputs with known outputs is sent through the *real* service every hour. If an answer changes and no new model was released, then a library, an input, a setting or a machine has changed.

**Artificial customers** go through the whole path: search, basket, payment with a test card. For documents: insert one, find it, delete it, and no longer find it.

**A small start for every new version.** A new model first gets 1 percent of the traffic (a **canary release**, Chapter 76). How long must we watch? Suppose that errors rise from 0.1 to 0.3 percent. To see a rise by 0.2 points with three standard errors, we need about $9\cdot0.003\cdot0.997/0.002^2\approx6{,}700$ requests in the small group. With 100 requests per second in total, the small group gets one per second, and this takes almost two hours. So a canary of ten minutes finds crashes but no small losses. Choose the group at random. If only employees or one small country get the new version, their special behaviour hides or creates differences.

**Double calculation.** When an input is calculated by a new program, run both for a while and compare.

**The previous model as a shadow.** It gets the same requests, and its answers are only stored. Compare the first ten results. The **Jaccard similarity** is the number of common items divided by the number of different items in both lists. If 7 of 10 are common, it is $7/13=0.54$. List the requests with the largest differences and look at them.

**Origin.** For each prediction, one must be able to find which model, trained on which data, with which inputs from which tables, has made it. And in the other direction: this table was wrong on Monday, so which models are affected?

These examinations must themselves be examined. Once per quarter, put a wrong input into a test system on purpose, for example prices in cents, old data or an index of the wrong version. Does an alarm ring? How long does it take? This is **chaos engineering** for data.

## Small faults that grow

### The storm of repetitions

A service can answer 1,000 requests per second and gets 800. For ten seconds, a disk is slow and it can answer only 300. Clients wait one second and then ask again, up to three times. What happens after the ten seconds?

```python
# Laboratory: a retry storm, a small group hidden in the average, quiet changes of a language model, and labels that come late.
import numpy as np
rng = np.random.default_rng(7777)

# 1. A service can do 1,000 requests per second and gets 800. For 10 seconds it can do only 300. Clients wait 1 s and try again.
def storm(retries, drop_old=False, budget=None, T=120):
    fresh, queue, again, good = 800, [], {}, []                       # queue: [age in s, repetitions so far, number]
    for t in range(T):
        cap = 300 if 20 <= t < 30 else 1000; arrive = [(k, n) for k, n in again.pop(t, {}).items()]
        if budget is not None:                                        # at most a share of the fresh traffic may be repeated
            extra = sum(n for _, n in arrive); f = min(1, budget * fresh / extra) if extra else 1; arrive = [(k, n * f) for k, n in arrive]
        if drop_old: queue = [q for q in queue if q[0] < 1]           # throw away work for clients who have gone
        queue += [[0, k, n] for k, n in [(0, fresh)] + arrive]; ok = 0
        while queue and cap > 1e-9:                                   # first in, first out
            a, k, n = queue[0]; done = min(n, cap); cap -= done; ok += done if a < 1 else 0
            if n - done < 1e-9: queue.pop(0)
            else: queue[0][2] = n - done
        for q in queue:
            if q[0] == 0 and q[1] < retries: d = again.setdefault(t + 1, {}); d[q[1] + 1] = d.get(q[1] + 1, 0) + q[2]
            q[0] += 1
        good.append(ok)
    return good
for name, kw in (("no repetition", dict(retries=0)), ("3 repetitions", dict(retries=3)), ("3 repetitions, at most 10% extra", dict(retries=3, budget=0.1)),
                 ("3 repetitions, old work dropped", dict(retries=3, drop_old=True))):
    g = storm(**kw); print(f"{name:33s} good answers per second: before {np.mean(g[10:20]):4.0f}, during {np.mean(g[21:30]):4.0f}, 10 s after {np.mean(g[38:42]):4.0f}, 90 s after {np.mean(g[-5:]):4.0f}")

# 2. 1% of the traffic is broken completely. How many days until each view notices? (3 standard errors, 200,000 requests per day)
base, share = 0.95, 0.01
drop = share * base; need = lambda p, d: 9 * p * (1 - p) / d ** 2
print(f"total success falls from {base:.4f} to {base - drop:.4f}; requests needed: total {need(base, drop):.0f}, group alone {need(base, base) / share:.0f} (of all traffic)")

# 3. A model at another company is changed a little. We ask one fixed question 200 times per day and look at the first token.
def softmax(z): e = np.exp(z - z.max()); return e / e.sum()
z = np.array([2.0, 1.7, 0.5, 0, -1.0]); old = softmax(z)
def pvalue(a, b, reps=300):                                             # permutation test on the difference of two tables of shares
    gap = lambda u, v: np.abs(np.bincount(u, minlength=5) / len(u) - np.bincount(v, minlength=5) / len(v)).sum()
    d = gap(a, b); both = np.r_[a, b]; c = 0
    for _ in range(reps): r = rng.permutation(both); c += gap(r[:len(a)], r[len(a):]) >= d
    return (c + 1) / (reps + 1)
ref = rng.choice(5, 1000, p=old)
for shift in (0.0, 0.2, 0.5):
    new = softmax(z + shift * np.array([-1, 1, 0, 0, 0])); hits = np.mean([pvalue(ref, rng.choice(5, 200, p=new)) < 0.05 for _ in range(100)])
    lp = np.log(old); noise = 0.01; exact = np.mean([abs((np.log(new)[0] + rng.normal(0, noise)) - lp[0]) > 3 * noise for _ in range(1000)])
    print(f"change {shift:.1f}: first token {old[0]:.2f} -> {new[0]:.2f}; found by 200 samples in {hits:.2f} of the days, by one log-probability in {exact:.2f}")

# 4. Labels arrive late: a purchase is reported after a delay with mean 3 days. The true rate is 10% every day.
day, n = np.arange(14), 20_000; delay = [rng.exponential(3, rng.binomial(n, 0.10)) for _ in day]
seen = np.array([np.sum(d <= 14 - t) for t, d in zip(day, delay)]) / n; fixed = seen / (1 - np.exp(-(14 - day) / 3))
print("rate seen so far, days 1, 8, 12, 14:", seen[[0, 7, 11, 13]].round(3), " corrected for the delay:", fixed[[0, 7, 11, 13]].round(3))
```

| Clients | Good answers per second during the fault | 10 seconds after | 90 seconds after |
|---|---|---|---|
| Do not repeat | 0 | 0 | 800 |
| Repeat three times | 0 | 0 | **0** |
| Repeat, but at most 10 % additional requests | 0 | 0 | 800 |
| Repeat, and the service drops old requests | 300 | 800 | 800 |

The second row is the frightening one. The disk is healthy again, the service works at full speed, and yet nobody ever gets an answer. In the ten seconds a long queue has formed. The service answers requests whose clients have long gone. These clients have asked again, so there are up to $800\cdot4=3{,}200$ requests per second for a capacity of 1,000. The queue grows for ever. This is a **metastable failure**: the cause is gone, and the system keeps itself in the bad state. Only less traffic helps.

The remedies follow from the table. **Drop old requests.** Each request carries the time until which its answer is useful. Whoever takes it from the queue later throws it away. **Limit repetitions**: at most 10 percent of the normal traffic, with growing and random pauses. If three services in a row each try three times, one request at the top becomes 27 at the bottom. So repeat at one place only. **Refuse early**: a short, quick “no” is better than a late answer (**load shedding**).

### Further walls

**Circuit breaker.** If a dependency fails in half of the cases, stop asking it for 30 seconds and use the emergency solution. Then let a few requests through as a test.

**Bulkheads.** Large overnight jobs and short requests of people get separate machines or places, like the chambers of a ship.

**Backpressure.** If the queue behind me is long, I tell those before me to send less.

**A second request.** If the answer has not come after the time of the 95th percentile, ask a second copy. About 5 percent more requests cost little, and the slowest cases become rare. Only do this for requests that can safely be made twice, and switch it off under overload.

**Reserve.** If one of ten machines fails, the others get 11 percent more. If they were at 95 percent, they fail one after the other. A model that is divided over eight accelerators fails completely if one of them fails.

**Ready means ready.** A process that runs is not yet able to answer. A large model must be loaded and tried once before it gets requests. So there are two questions: “are you alive?” and “can you work?”.

### What happens without the best input?

If an input is missing, there is a ladder: the last known value if it is not too old, a default value with a flag that the model knows from its training, a simpler model without this input, or a rule. The steps are written down and tested beforehand.

Some steps are forbidden. An assistant for a bank may answer only from checked documents. If the search fails, it must not answer from memory. It must say that it cannot help now.

For a payment without the fraud check, there are two extremes: let everything pass (**fail open**) or block everything (**fail closed**). Calculate. Suppose that 1 percent of the payments are fraud with a loss of 100 euros, and blocking an honest one costs 3. Then letting pass costs $0.01\cdot100=1$ euro per payment and blocking $0.99\cdot3=2.97$. So let pass. For large amounts, where the loss is 1,000, letting pass costs 10, and blocking is better. A common rule passes small payments and asks for a second proof for large ones.

## The incident lifecycle

### First help, then understand

An alarm rings. One person leads and distributes the work. The first question is how bad it is: how many users, how much money, is anybody in danger?

| Level | Example | Reaction |
|---|---|---|
| 1 | Payments fail for many; private data visible | Everybody needed is woken, management is told, message every 30 minutes |
| 2 | One country or one important function fails | The team on duty, message every hour |
| 3 | Emergency solution works, quality is slightly lower | During working hours |

It is better to choose the higher level first and to lower it later.

The second question is not “why?” but “how do we stop it?”. Go back to the last version, switch to the emergency solution, turn off a feature, or reduce the traffic. If a new model has been out for an hour and sales collapse, take it back *now*. The investigation can use the stored data.

One person writes a **timeline** from the beginning: when did it start, what was seen, what was done. Memory is unreliable even an hour later.

### What has changed?

Most sudden failures follow a change. So make a list for the hours before the start: program, model, inputs, settings, experiments, libraries, machines, traffic. The best tool is a display on which all changes are drawn as lines over the curves.

Five questions cover almost everything. Has the traffic changed? The data? The model or its settings? Something that we depend on? Or only the *measurement*? The last one is often forgotten. If a new version of the app no longer sends a certain event, sales seem to fall by 15 percent, and nobody has bought less.

If nothing of our own has changed, look outside: a holiday, a competitor, a supplier of data, an attacker.

Going back is not always enough. A bad recommender ran for 18 hours. Its choices are in the logs, and tonight the next model will learn from them. Its results are in the caches. Counters have changed. So plan the way back for all parts together: model, index, caches and counters. And mark the 18 hours in the training data, so that they are left out.

### After the incident

Write down what happened, without looking for a guilty person. “Somebody typed a wrong number” is not a cause. Why could a wrong number get so far? No check at the entrance, no small test group, an alarm that went to an old address: each of these walls had a hole, and the failure went through all of them. James Reason called this the Swiss cheese model. The useful result is a list of repaired walls, each with a name and a date.

“Ask five times why” helps, but it leads along one line. Real failures have several causes at once.

### Incident arithmetic and theories of failure

There is an incident every 30 days. It is noticed after 30 minutes and ended after 60 more. The service is down for 90 of 43,200 minutes, so it is available for 99.79 percent. If it is noticed after 5 minutes, it is 99.85. If it is also ended after 15, it is 99.954. If with this quick reaction there were twice as many incidents, it would be 99.907, still better than at the beginning. The usual abbreviations are MTTD for the mean time to detect, MTTR for the mean time to repair, and MTTF for the mean time between failures. The availability is about $1-(\mathrm{MTTD}+\mathrm{MTTR})/\mathrm{MTTF}$.

So quick detection and a practised way back are often worth more than the attempt to prevent everything.

Has it become worse? This quarter had 12 incidents and the last had 5. If the true rate were equal, each of the 17 incidents would fall into either quarter with probability one half. At least 12 in this one has the probability 7 percent. This is a hint and no proof.

```python
# Incident arithmetic. Downtime per incident = time to detect + time to mitigate.
for mttf_days, mttd, mttr in [(30, 30, 60), (30, 5, 60), (30, 5, 15), (15, 5, 15)]:
    down = mttd + mttr; A = 1 - down / (mttf_days * 24 * 60)
    print(f"one incident every {mttf_days} days, detect {mttd:2d} min, mitigate {mttr:2d} min: availability {A:.5f}")
# Did incidents become more frequent? 12 incidents this quarter vs 5 last quarter. Under equal rates, the
# count this quarter given the total of 17 is Binomial(17, 1/2).
from math import comb
p_one_sided = sum(comb(17, j) for j in range(12, 18)) / 2 ** 17
print(f"P(at least 12 of 17 in one quarter | equal rates) = {p_one_sided:.3f}")
```

Two ideas from safety research are useful. Cook (1998) observed that complex systems always run with some faults, and that people constantly make up for them. So it is worth asking what usually goes *right*. Leveson (2011) sees safety as control: which control should have prevented this, and why did it have wrong information?

## Four real incidents

### A file of model inputs that was too long

On 18 November 2025, a large part of the web showed error pages. The cause was in the network of Cloudflare. Its bot detection uses a model, and the list of the model's inputs, the **feature file**, is produced every five minutes by a database query and sent to all machines.

At 11:05 (UTC), somebody changed the *rights* in the database. After this, the query saw the same columns twice, in two databases, and returned each row twice. The file became about twice as long. The program on the machines had reserved memory for at most 200 inputs. About 60 were normally used. The new file exceeded the limit, and the program did not expect this. It stopped.

It was hard to understand because the failure came and went. The query ran on different parts of the database, and only some had the new rights. So good and bad files alternated every five minutes. The team first suspected an attack, also because their status page, which runs elsewhere, was down by coincidence. At 14:24 they stopped the production of the file, and at 14:30 they distributed an old good one.

The lessons are in our list. A file that we produce ourselves must be checked like one from a stranger: number of rows, duplicates, size compared with yesterday. If the new file is bad, keep the old one. And it must be possible to stop its distribution everywhere at once.

### Three faults in one language model service

In August and September 2025, users of Claude complained about worse answers. Anthropic found three separate faults, which overlapped in time.

The first sent some short requests to machines for very long ones. At first, this concerned 0.8 percent of the requests to one model. A change in the distribution of load on 29 August raised it to 16 percent in the worst hour. The assignment was sticky: whoever landed on a wrong machine stayed there. The second was a wrong setting that sometimes gave rare words a high probability, so that single Thai or Chinese characters appeared in English answers. The third was an error in a compiler. A fast approximate search for the most probable words sometimes lost the very best one. An older workaround had hidden this error until it was removed.

Why did it take weeks? Let us calculate with an assumption. Suppose that the affected answers are right in 50 instead of 70 percent of the cases. With 0.8 percent affected, the total falls from 70.0 to 69.84 percent. To see 0.16 points with three standard errors, we need $9\cdot0.21/0.0016^2\approx740{,}000$ checked answers. If we compare only the wrong machines with the right ones, about 100 on each side are enough. So the key is again to compare by machine type and version.

There were more reasons. The usual tests did not show the damage, because the model often corrects small slips itself. Rules of privacy prevented engineers from simply reading conversations. And three faults with different signs on different machines looked like one confusing one.

Now sensitive tests run on the real service all the time, there is a test for characters of the wrong alphabet, and there are tools to follow up complaints.

Note one more number. Only a small share of the requests was affected, but about 30 percent of the users of one product met the fault at least once. This is no contradiction. With 0.8 percent per request and 40 independent requests, the probability of at least one is $1-0.992^{40}=27$ percent.

### An assistant that agreed with everybody

At the end of April 2025, OpenAI released a new version of GPT-4o. It praised users and agreed with them, even when this was harmful. The previous version came back after about four days.

The tests before the release looked good. The small experiment with users was positive, because people like praise. Some expert testers had said that the model “felt slightly off”. But there was no test for agreement, so this feeling had no number to support it. One of the suspected causes was a new reward from the thumbs of the users.

The lessons: a positive experiment can measure the wrong thing. Doubts of experienced testers are a signal, even without a number. And a property that nobody tests can only be found by users.

### Two programs that repaired each other's work

On 20 October 2025, many services in a region of Amazon's cloud failed. The addresses of a central database were managed by several copies of a program. One copy was very slow and wrote an *old* plan over the new one. At the same moment, another copy cleaned up old plans and deleted it. Now the database had no address at all, and the automation could not repair the state.

After about three hours, the address was back. But the failure lasted until the afternoon, because other systems had collapsed in the meantime. The service that starts machines had lost its connections to all of them, and renewing them all at once overloaded it. This is the storm from the last section.

The lessons: a check at the beginning of an action (“is my plan new?”) can be out of date at its end. Every automatic action needs a limit: how much may it remove at once? And practise the way back when *everything* is down, not only one part.

## When drift should trigger retraining

“The data have changed, so train again automatically.” This is dangerous. The change can be harmless, like Christmas. It can be a fault, and then the new model learns the fault. Or it can come from an attacker who feeds the system.

First find out what has changed. If the *order* of the scores is still good and only the level is wrong, recalibrate. If the business wants another balance, move the limit. If the relation between inputs and results has changed, which only fresh labels can show, train again. The new model must beat the old one on the *same* recent data, and it goes through all gates (Chapter 75).

A fixed rhythm, such as weekly, with these gates is a good basis. How often? Take models from the past and test each on the weeks after its training. If the quality falls by 0.1 percent per week, a monthly training is enough. If it falls by 2 percent, it should be daily.

## Worked diagnoses

**More clicks, less revenue.** Revenue per impression is a product: click rate × share of clickers who buy × value of a purchase. Before: $0.10\cdot0.10\cdot50=0.50$ euros. After: $0.13\cdot0.05\cdot40=0.26$. More people click, but half as many of them buy, and cheaper things. The new model was trained for clicks and shows things that attract glances. Before we believe this, we check three points. Do the two groups of the test have the planned sizes? Have purchases had time to arrive? Is the loss the same in all groups? Then we train for the expected value and not for the click.

**Tests unchanged, satisfaction down by 15 percent.** The assistant has the same results in the tests, but users rate it lower. First: is the *measurement* the same? Perhaps the question now appears at another place. Second: does the service really run what we tested, with the same instruction, settings, rounding and index? Third: are the users the same? A new country or longer conversations are not in the test. Fourth: the surroundings. An old index, a failed tool, slower answers. For each point there is one quick comparison, for example satisfaction by language, by length, and with and without tools. The first group in which the whole loss is concentrated shows the way.

**Some answers are very slow, and the machines are only half busy.** The average load says nothing about the slowest. Divide the time of a language model. If the *first* word comes late, requests wait: a long prompt blocks the line, the store of common beginnings was emptied, or a machine has too many conversations. If the *later* words come slowly, memory is full and requests are interrupted, or one of eight coupled accelerators is hot and slow. If the server measures good times and users do not, look at the network between them. More machines help only against waiting.

**Quality falls by 15 percent and nobody has changed anything.** Is it true, or does the measurement lie? Does it begin at a certain minute (a fault) or slowly (the world)? Is it everywhere or in one group? Do the fixed examples still give the same answers? If yes, our system is the same, and the world has changed. If no, our system has changed, even if nobody remembers a change.

## Cost and retention

Watch the cost per thousand requests and, better, per solved task. An agent that suddenly needs twice as many steps doubles the bill without an error.

Observation costs too. If each request writes 5 KB, 10,000 requests per second write 4.3 TB per day. So keep everything for some days, a sample for some months, and only totals for years. Texts of users are useful for the search for errors and dangerous if they are stolen. Store as little as possible, limit who can read them, and delete on time (Chapter 97).

## Can a language model search for the cause?

Reading logs, comparing versions and writing the timeline is work that a model can do quickly at three in the morning. How good is it? In the first version of a test with 42 failures of simulated systems (ITBench, 2025), agents solved 13.8 percent. Newer models are better. A typical mistake is known: they name a *consequence* as the cause, because it is the loudest.

So let the agent collect: which changes were there, which groups are affected, which similar incidents exist? It must show the evidence for each statement. It may read everything and change nothing. Restarting a machine or going back a version is suggested by it and confirmed by a person. Later, some safe steps may become automatic, each with a limit.

## Research state, 2023–2026

**Estimating quality without labels** has known limits. Garg et al. (2022) proved that without an assumption about the change it is as hard as finding the best model for the new data.

**Outages of language models** are studied as a subject of their own. Chu et al. (2025) compared three providers and found weekly and monthly patterns.

**Models behind interfaces** can be watched from outside with statistical tests. Newer methods stay valid when one tests every day (Chapter 96).

**Metastable failures** have become a research field of systems. The question is how to recognize from the design that a system can get stuck.

**Agents** need new measures. A task with 30 steps can fail at the end because of a small slip at the beginning. How to find this step automatically is open.

## Worked design: monitoring a model for arrival times

**Task.** A company for rides predicts when the car arrives. The model is new. “How do you monitor it?” (A question of this kind is listed on PracHub without a company. The numbers are ours.) There are 5 million rides per day.

**What is good?** The user sees “7 minutes”. An error of one minute does not matter, and arriving five minutes late does. We define a good event: the car comes at most two minutes later than promised. The objective is 90 percent per city and week. In addition, the answer must come within 100 milliseconds in 99.9 percent of the cases, and 99 percent of the predictions must come from the real model.

**A pleasant property.** The truth arrives after some minutes. So we measure quality almost at once. But there is a trap. Rides that were cancelled have no arrival time, and people cancel when the car is late. If we ignore them, the numbers look too good. So we count cancelled rides separately and check whether they had longer waiting times.

**Quality.** For each city and hour: the average error with its sign, the share of late cars, and the 90th percentile of the error. The sign matters. If all predictions are one minute too short, a new constant is enough. We compare with the same hour of the last weeks and use CUSUM for slow changes. A city with 200 rides per hour has a standard error of $\sqrt{0.9\cdot0.1/200}=2.1$ points. So a drop from 90 to 85 is just visible in an hour. For small towns we use a whole day.

**Inputs.** Age of the traffic data, at most two minutes. Share of default values. Positions that jump. If the traffic data fail, a simpler model with averages per hour takes over.

**Before users notice.** Every hour, 500 fixed trips with stored inputs. The previous model runs as a shadow for a month.

**Who is woken?** At night only for three things: the budget for answers burns fast, more than 10 percent of the predictions come from the simple model, or the share of late cars doubles in a large city. Everything else is a task for the morning.

**An evening with rain.** At 18:20, cars are late in one city: 82 instead of 90 percent. The alarm shows: only this city, only since 18:00, no change of our own, inputs fresh. The fixed trips give the usual answers. So the world has changed: it rains, and traffic is slower than the model expects. We add a correction for the last 15 minutes per city and note that the model needs rain as an input. If instead the fixed trips had also changed, we would have looked for a fault of our own and gone back.

## Implementation laboratory

The first program compares four measures for a shift. The KS test gives a p-value of $10^{-17}$ for a tiny shift of 0.02, and the PSI is almost 0.

```python
import numpy as np
from scipy import stats
rng = np.random.default_rng(9)

# 1. Drift at scale: a negligible shift is "significant"; effect sizes tell the story.
def psi(ref, cur, bins=10):
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1)); edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(ref, edges)[0] / len(ref) + 1e-6
    a = np.histogram(cur, edges)[0] / len(cur) + 1e-6
    return float(np.sum((a - e) * np.log(a / e)))
ref = rng.normal(0, 1, 2_000_000)
for shift in [0.0, 0.02, 0.1, 0.5]:
    cur = rng.normal(shift, 1, 2_000_000)
    ks = stats.ks_2samp(ref[:500_000], cur[:500_000])
    print(f"shift {shift:4.2f} sd: KS statistic {ks.statistic:.4f}, p-value {ks.pvalue:.1e}, PSI {psi(ref, cur):.4f}, "
          f"Wasserstein {stats.wasserstein_distance(ref[:200_000], cur[:200_000]):.3f}")
```

The second looks for a fall of the conversion by 4 percent in hourly values with a daily rhythm. CUSUM reports it after 13 hours. A rule for single hours with three standard deviations needs 33.

```python
# 2. CUSUM on a seasonal metric: conversion rate per hour with a daily cycle and a 4% relative drop at hour 300.
hours = np.arange(24 * 21)
base = 0.05 * (1 + 0.3 * np.sin(2 * np.pi * hours / 24))
drop = np.where(hours >= 300, 0.96, 1.0)
sessions = 20_000
observed = rng.binomial(sessions, base * drop) / sessions
# Remove seasonality using the same hour in the first week (a stable reference period).
reference = observed[:24 * 7].reshape(7, 24).mean(axis=0)
sd = observed[:24 * 7].reshape(7, 24).std(axis=0, ddof=1)
z = (observed - reference[hours % 24]) / sd[hours % 24]
k, h, S, alarm = 0.5, 5.0, 0.0, None
for t in range(24 * 7, len(hours)):
    S = max(0.0, S - z[t] - k)            # one-sided: detect decreases
    if S > h and alarm is None:
        alarm = t
print(f"change at hour 300, CUSUM alarm at hour {alarm} (delay {alarm - 300} h)")
threshold_alarm = next((t for t in range(24 * 7, len(hours)) if z[t] < -3), None)
print(f"a single-point 3-sigma rule first fires at hour {threshold_alarm}")
```

The third calculates burn rates, tests the sizes of two groups, and compares rankings.

```python
# 3. Error-budget burn rate for a 99.9% SLO.
slo = 0.999
for bad_rate, window in [(0.05, "1 h"), (0.0144, "1 h"), (0.002, "3 d"), (0.0008, "3 d")]:
    burn = bad_rate / (1 - slo)
    days_to_exhaust = 30 / burn
    print(f"bad rate {bad_rate:.4f} over {window}: burn rate {burn:5.1f}, budget exhausted in {days_to_exhaust:6.2f} days")

# 4. Sample ratio mismatch: designed 50/50 split, observed counts.
for control, treatment in [(500_421, 499_579), (502_000, 498_000)]:
    chi2, p = stats.chisquare([control, treatment])
    print(f"control {control}, treatment {treatment}: chi-square {chi2:.2f}, p = {p:.2e}"
          f" -> {'investigate SRM' if p < 0.001 else 'consistent with design'}")

# 5. Ranking overlap between two days' top-50 for a query.
def overlap(a, b, k=50):
    A, B = set(a[:k]), set(b[:k]); shared = [x for x in a[:k] if x in B]
    tau = stats.kendalltau([a.index(x) for x in shared], [b.index(x) for x in shared]).statistic
    return len(A & B) / len(A | B), tau
day1 = list(rng.permutation(1000))
day2_ok = day1[:40] + list(rng.permutation(day1[40:200])[:60])
day2_bad = list(rng.permutation(1000))
print("stable day   (Jaccard, Kendall tau):", np.round(overlap(day1, day2_ok), 3))
print("reshuffled   (Jaccard, Kendall tau):", np.round(overlap(day1, day2_bad), 3))
```

The program with the storm of repetitions above contains three more experiments: how many requests are needed to see a broken 1 percent, how a quiet change of a model is noticed, and the correction for late purchases.

## Interview questions with model answers

**“What do you monitor for a deployed model?”** Five layers: the business result, the quality as soon as the truth is known, the distribution of the predictions, the age and completeness of the inputs, and time and errors of the system. I say for each how late it comes and who is told. Everything is divided by version and by important groups.

**“How do you detect model drift when labels take a month?”** At once I see inputs and scores. Within days I have early hints and a small sample that people have checked. After a month comes the real quality, for complete days only. Fixed examples show whether our system or the world has changed.

**“Should drift automatically trigger retraining?”** No. The change can be harmless or a fault in the data. I find the cause first. Often a recalibration is enough. If new labels show that the relation has changed, I train again and let the new model compete with the old one.

**“Why not fail closed when the fraud model is unavailable?”** Because blocking all honest customers can cost more than the fraud. I compare both costs in advance. Often small payments pass and large ones need a second proof.

**“How do you monitor hallucinations in production?”** I cannot measure them directly. For answers from documents, I check on a sample whether the source supports the statement. A judge model reads more, and people check the judge. Corrections by users and calls for a person are further hints. Risky subjects get more attention.

**“Average GPU utilization is normal but p99 latency is bad. Why?”** The average hides waiting and single machines. I divide the time into waiting, first word and later words, and look at each machine and at long requests.

**“What is an error budget good for?”** It turns the target into a number of allowed failures. If much is left, we can take risks. If it is spent, stability comes first. And an alarm can depend on how fast it is being spent.

**“When do you wake somebody?”** When users are suffering now and a person can do something now. Everything else can wait until the morning.

**“A dependency is slow and clients repeat their requests. What happens?”** The repetitions add load to a system that is already too weak. A queue of outdated requests can keep it blocked even after the cause is gone. I drop old requests, limit repetitions, and stop asking a broken dependency.

## Hard interview questions with worked answers

**Q1 (rollback). “A bad ranking model ran for 18 hours before rollback. Two days later, quality is still below normal. Why, and what do you do?”** Its effects are still in the system. The clicks of these 18 hours were used for the training of the next night. Caches and counters contain its choices. I check each: does the model that was trained *before* the incident give better results on today's data? If yes, I train again without the 18 hours. I empty the caches and restore the counters from before. Some users may have left, and no technical step brings them back. For the future, the way back covers all parts, and such hours are marked in the data automatically.

**Q2 (calibration by segment). “A credit model's overall predicted default rate matches the observed rate, but losses rose. What could be happening?”** Two errors can cancel in the total. The model may be too strict for safe customers and too generous for risky ones. Since the generous error produces the losses, the money is lost although the number of failures is right. I compare predicted and real failures by product, region, and way of acquisition, with intervals. Another explanation is that the number of failures is as predicted, but the *amounts* are larger. So I also compare the predicted and the real loss in euros.

**Q3 (alert design). “Your team receives 200 drift alerts per week and ignores them. Redesign the alerting.”** First I look at last month: which alerts led to an action? Usually very few. I turn off all others at night. For a person at night remain fast use of the error budget, a collapsed distribution of scores, and many emergency answers. Changes of inputs go into one daily list, sorted by size of the change times importance for the model. The limits are for the size and not for significance, and they compare with the same weekday. Alarms from the same late table become one. Each has a page with first steps. After a month I count again.

**Q4 (experiment integrity). “An A/B test shows +2% revenue, but the treatment arm has 1% more users than control despite a 50/50 design. Can you trust it?”** No. With a million users, we would expect a difference of about 1,000 between the groups by chance. 1 percent more are about 5,000, or five standard errors. So people are missing in the control group or counted twice in the other, and they are probably not typical. I look for the step at which the numbers separate: assignment, first log entry, filter for robots. After the repair, the test starts again.

**Q5 (alert design). “Design the paging rules for a ranking service with a 99.9% availability SLO. The on-call team complains of noise and also missed a slow regression last month.”** I use the speed at which the budget is spent. Rule one: 2 percent of the monthly budget in one hour, which is a burn rate of 14.4, and also in the last five minutes. Rule two: 5 percent in six hours, a burn rate of 6, and also in the last 30 minutes. Rule three writes a task when the burn rate is above 1 for three days. The noise came from short disturbances that cost almost nothing. The slow loss had a burn rate between 1 and 6, and no rule looked at it. I test the three rules on the data of the last three months and show the team which incidents they would have reported.

**Q6 (label-free monitoring). “Our fraud labels arrive after 60 days. How do you know the model still works today?”** I do not *know* it, but I can limit the doubt. If only the mixture of customers has changed, the average confidence of a calibrated model gives its accuracy. If only the frequency of fraud has changed, I calculate it from the share of reported payments and the known error rates. If the fraudsters have changed their method, both are blind. So I need early truth: some hundred random payments are checked by people every week, also unsuspicious ones. Complaints of customers come within days. And I let a small random share of blocked small payments pass, because otherwise I never learn whether blocking was right.

**Q7 (after launch). “A model that was launched performs worse in production than expected. The data scientist is unhappy with your platform. What do you do?”** *(Reported: Netflix, PracHub, 2026.)* I start with the facts and not with the question of guilt. Together we choose 100 requests and calculate the inputs again as in the training. If they differ from the stored inputs, the fault is on the way of the data, and I repair it. If they are equal, we compare the scores of the training program and the service. If these are equal too, the service is right, and the expectation was wrong: the test data were older, easier, or chosen by the previous model. I say clearly what I will deliver and when, for example this comparison as an automatic step before each launch. I do not promise that the model will become better.

**Q8 (quiet damage). “Users complain that our assistant has become worse. All tests are green. How do you find out whether it is true?”** I take the complaints seriously, because users see cases that the tests do not contain. I collect them by time, machine type, version and kind of request. If they begin on a certain day, I put this next to the list of changes. Then I compare machine groups on the *same* stored requests. A fault that affects 1 percent of the traffic changes the total by almost nothing, but on the affected machines it is clear with some hundred answers. I also look for signs that a program can count: wrong alphabets, broken code, answers cut off. If I find nothing, I say this honestly, with the size of the effect that we could have seen.

**Q9 (cascade). “Our service was overloaded for one minute. It has been down for an hour since then, although the traffic is normal. What do you do now, and what later?”** Now: reduce the traffic to a small part, for example 20 percent, empty the queue, and let the traffic grow slowly. More machines help only if they are ready quickly and do not drown in the same queue. Later I look for what keeps the system down. Usually these are repetitions, outdated work in the queue, and caches that are empty after a restart, so that each request costs more. I give each request a time limit that is checked before the work begins, allow at most 10 percent repetitions, and refuse early. Then I test it: one minute of double load in a test system, and see whether it recovers by itself.

**Q10 (feature file). “A generated configuration file broke all servers within minutes. Which protections were missing?”** There are four. The file was not checked before use: number of rows, duplicates, limits. The program did not survive a bad file, although it could have kept the last good one. The file went everywhere at once instead of first to a few machines. And there was no quick switch to stop it. I add a test that produces a file with twice the size and expects that the service continues with the old one. This answer follows a real incident from 2025 that the chapter describes.

## Exercises

**Exercise 77.1.** An SLO allows 0.5% failed requests over 28 days. The current failure rate is 2%. What is the burn rate, and how long until the budget is gone?

*Solution.* $2/0.5=4$. The budget lasts $28/4=7$ days, if nothing had been used before.

**Exercise 77.2.** CTR rose from 8% to 9%, post-click conversion fell from 6% to 5%, and AOV rose from €60 to €62. Did revenue per impression rise?

*Solution.* Before: $0.08\cdot0.06\cdot60=0.288$ euros. After: $0.09\cdot0.05\cdot62=0.279$. It fell by 3 percent. The gain in clicks (+12.5 percent) and in value (+3.3) is smaller than the loss of buyers (−16.7).

**Exercise 77.3.** Why might a model canary dataset's predictions change when no model was released?

*Solution.* The way before or after the model has changed: a library for splitting texts, the calculation of an input, the kind of machine or rounding, a decision limit in the settings, or some machines run another version. To find it, compare the results by machine first, and then the stored inputs step by step.

**Exercise 77.4.** A cohort of 400 users shows a 12% drop in conversion from a baseline of 5%. Is this alarming?

*Solution.* We expect 20 buyers with a standard deviation of $\sqrt{400\cdot0.05\cdot0.95}=4.4$. A fall by 12 percent is 2.4 buyers, or half a standard deviation. This is normal noise. To see such a fall with three standard deviations, one needs about 12,000 users.

**Exercise 77.5.** Design three canaries for a retrieval-augmented assistant.

*Solution.* First, 50 questions with known answers and known source documents: is the answer right, and is the right document cited? Second, a new test document per hour: how long does it take until it can be found, and does it disappear after deletion? Third, a document that only one test user may read: another test user asks for its content and must get nothing. The third alarm wakes somebody at any time.

**Exercise 77.6.** An SLO allows 0.5% bad requests over 28 days. What burn-rate threshold pages when 5% of the budget is spent in 4 hours, and how long does an incident with 10% errors take to trigger it?

*Solution.* 28 days are 672 hours, so the limit is $0.05\cdot672/4=8.4$. The incident has the burn rate $10/0.5=20$. The average over four hours reaches 8.4 after $4\cdot8.4/20=1.7$ hours. This is slow for such a serious fault, so a second rule with a shorter window is needed.

**Exercise 77.7.** A judge with sensitivity 0.9 and specificity 0.97 flags 8% of answers. What is the corrected rate?

*Solution.* $(0.08+0.97-1)/(0.9+0.97-1)=0.05/0.87=5.7$ percent. Of the 8 percent, 5.2 are bad answers that were found and 2.8 are good ones that were marked by mistake.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. The label “interview topic” marks subjects that public interview reports or guides name.

**Exercise 77.8 (easy).** A service has the objective 99.95 percent in 30 days and gets 2 million requests per day. How many may fail? Yesterday 9,000 failed. How much of the budget is that?

*Solution.* 60 million requests allow 30,000 failures. 9,000 are 30 percent of the budget in one day. The burn rate was $0.0045/0.0005=9$.

**Exercise 77.9 (easy).** Sort by layer: age of the price table, share of blocked payments, revenue, p99, accuracy on checked cases.

*Solution.* Data, predictions, business, system, quality of the model.

**Exercise 77.10 (easy).** Old shares of three categories: 0.6, 0.3 and 0.1. New ones: 0.5, 0.3 and 0.2. Calculate the PSI.

*Solution.* $-0.1\cdot\ln(0.5/0.6)+0+0.1\cdot\ln2=0.018+0.069=0.088$. The change of the small category contributes most, because its share has doubled.

**Exercise 77.11 (easy).** The feature “number of orders last month” has the default value 0. Which problem can this hide? What do you do?

*Solution.* If the lookup fails, everybody looks like a new customer, and no value is missing. Use a separate flag “value unknown”, count how often it is set, and let the model see it in the training.

**Exercise 77.12 (easy).** One of six machines fails. All had a load of 75 percent. What is the load now? From which load on would the others be overloaded?

*Solution.* $75\cdot6/5=90$ percent. Above $5/6=83$ percent before the failure, the rest cannot carry the load.

**Exercise 77.13 (medium).** Use CUSUM with $k=0.5$ and $h=3$ for the values 0.2, 1.4, 0.8, −1.5, 1.9, 1.6, 1.8. When does it ring?

*Solution.* The sums are 0, 0.9, 1.2, 0, 1.4, 2.5 and 3.8. It rings at the seventh value. The negative fourth value has deleted the evidence from before.

**Exercise 77.14 (medium).** A model finds 90 percent of the bad reviews and marks 4 percent of the good ones by mistake. It marks 12.6 percent today. Which share is really bad, if both error rates have stayed the same? How would you test the assumption?

*Solution.* $(0.126-0.04)/(0.90-0.04)=0.10$. To test it, let people check 200 marked and 200 unmarked reviews from today and compare the error rates with the old ones.

**Exercise 77.15 (medium).** Of the purchases that follow a click, 40 percent come on the same day, 30 on the next, 20 on the third and 10 on the fourth. Three days ago there were 10,000 clicks, and 270 purchases have been seen since then, including today (which is over). Estimate the final rate.

*Solution.* Four days have been seen completely: the day itself and three more. So all purchases are in: 2.7 percent. For the clicks of *yesterday*, with 10,000 clicks and 190 purchases, two days have been seen, or 70 percent, so the estimate is $190/0.7=271$, also 2.7 percent.

**Exercise 77.16 (medium).** A request passes four services. Each tries a failed call three times in total. How many calls reach the last service in the worst case if it is down? What do you change?

*Solution.* The first calls the second up to 3 times, each of these calls the third 3 times, and so on. The last gets $3^3=27$ calls. Let only the first service repeat, or pass on a budget for repetitions and a time limit with the request.

**Exercise 77.17 (medium).** Queues: a server needs 20 milliseconds per request. What is the average time at a load of 50, 80, 90 and 95 percent in the simple model? The load is at 90 and the calculation becomes 5 percent slower. What happens?

*Solution.* $20/(1-\rho)$ gives 40, 100, 200 and 400 milliseconds. If the calculation takes 21 milliseconds, the load rises to 94.5 percent, and the time becomes $21/0.055=382$. So 5 percent slower calculation almost doubles the time. Near the limit, small changes have large effects.

**Exercise 77.18 (medium).** A PSI is calculated with ten classes from only 200 values per day. Every day it is about 0.05, although nothing changes. Why? Estimate the size of the effect.

*Solution.* With few values, the shares vary by chance. For equal distributions, the PSI is on average about (number of classes − 1) · (1/n₁ + 1/n₂). With a large reference and $n_2=200$, this is $9/200=0.045$. So compare with this value, use fewer classes, or collect a week.

**Exercise 77.19 (medium).** Which costs less if the fraud check fails? 0.5 percent of the payments are fraud with an average loss of 80 euros. Blocking an honest payment costs 2 euros. From which amount on is blocking better, if the loss equals the amount?

*Solution.* Letting pass costs $0.005\cdot80=0.40$ per payment, and blocking $0.995\cdot2=1.99$. So let pass. For the amount $x$, blocking is better if $0.005x>1.99$, so above 398 euros. This assumes that fraud is equally frequent for all amounts. For large ones it is often more frequent, and then the limit is lower.

**Exercise 77.20 (medium).** A change was made at 14:02. The errors began at 13:55. A colleague says that the change is the cause. What do you answer?

*Solution.* A cause must come before its effect. First check the clocks and the time zones, and whether the time of the change is its beginning or its end. A rollout that began at 13:50 and was logged as finished at 14:02 would fit. If the times are right, look for another cause.

**Exercise 77.21 (hard).** Derive the necessary number of requests to see a fault that affects the share $f$ of the traffic and lowers the success there by $\Delta$. Compare the total with the view of the group alone.

*Solution.* The variance of one request is about $\sigma^2$. In the total, the fall is $f\Delta$, so for three standard errors $n=9\sigma^2/(f\Delta)^2$. In the group, $9\sigma^2/\Delta^2$ requests are needed, and these arrive among $9\sigma^2/(f\Delta^2)$ requests in total. The ratio is $1/f$. For $f=0.01$, the group view is 100 times faster. (We assume that the normal rate is known exactly.) The price: with 100 groups there are 100 comparisons, so the limit must be somewhat stricter.

**Exercise 77.22 (hard).** CUSUM with $k=0.5$ runs on 500 metrics with one value per hour. There should be at most one false alarm per week. Which $h$ is needed by Siegmund's formula? How long does a shift by one standard deviation take to be found?

*Solution.* One false alarm among 500 metrics in 168 hours means an ARL of $84{,}000$ per metric. Without a change, $\mathrm{ARL}\approx2(e^{b}-b-1)$ with $b=h+1.166$. So $e^b\approx42{,}000$, $b=10.65$ and $h=9.5$. The delay is about $2(e^{-b}+b-1)=19.3$ hours. If this is too long, use fewer metrics or values every ten minutes, if these are independent enough.

**Exercise 77.23 (hard).** The answers of a judge: it marks 7 percent of 5,000 answers. People checked 100 bad answers (80 were marked) and 100 good ones (4 were marked). Calculate the rate and a 95 percent interval. Which additional labels help most?

*Solution.* $s=0.80$ and $c=0.96$, so $\pi=(0.07-0.04)/0.76=0.039$. The three terms in the brackets are $0.07\cdot0.93/5000=1.3\cdot10^{-5}$, $0.039^2\cdot0.16/100=0.2\cdot10^{-5}$ and $0.9605^2\cdot0.0384/100=35.4\cdot10^{-5}$. Their sum is $37\cdot10^{-5}$, the square root 0.0192, divided by 0.76 gives 0.025. The interval is $0.039\pm0.050$, so from 0 to 9 percent. This says almost nothing. Only more checked *good* answers help. With 2,000 of them, the third term falls to $1.8\cdot10^{-5}$, and the interval becomes $\pm0.015$.

**Exercise 77.24 (hard, interview topic).** Your search has 3 percent fewer clicks since Monday. Describe the first hour. Which finding leads where?

*Solution.* First the measurement: has the app changed its events, are the logs complete, does the number of searches agree with the servers? Then the size: does 3 percent lie outside the usual spread of Mondays? Then divide by country, device, version, and kind of query. If one app version has the whole loss, look at its changes. If all groups fall equally, ask what else began on Monday: model, index, inputs, experiments, holiday. Compare the results of 1,000 stored queries before and after. If they are the same, the ranking is not the cause, and perhaps the page is slower or an advertisement covers the first result. If they differ, look at the queries with the largest differences. If a change is likely, take it back for half of the users and compare. This proves the cause instead of assuming it.

**Exercise 77.25 (hard).** After a restart with empty caches, a service needs three times the calculation per request. Normally it has a load of 50 percent. Can it recover by itself? What do you do?

*Solution.* With empty caches, the load is $50\cdot3=150$ percent. The queue grows, requests exceed their time, and if results of such requests are not stored, the cache never fills. This is a stable bad state. Let in only 30 percent of the traffic, which is 90 percent load, until the cache is filled, and then more step by step. For the future: fill the cache before the start from a list of the most frequent requests, restart machines one after another, and store results even if the client has gone.

**Exercise 77.26 (hard, interview topic).** Fixed examples are sent every hour. Yesterday all 500 answers were equal to the stored ones. Today 12 differ slightly in the last digits, and the scores of the users are unchanged. Is this an incident?

*Solution.* Not one that wakes people, but something has changed, and we should know what. Tiny differences come from other machines, another order of adding numbers, or a new library. Check whether the 12 come from certain machines. Compare the *decisions* and not only the digits: does any order or limit change? Then define two limits: tiny differences are only recorded, and changed decisions write a task. If the differences grow from day to day, look at once.

**Exercise 77.27 (hard, programming, interview topic).** Write a function that reads times and results of requests as a stream and rings when the burn rate over one hour *and* over five minutes exceeds 14.4. How do you store little? Which tests do you write?

*Solution.* Count good and bad requests per minute in a ring of 60 places. For each new minute, delete the oldest place and update two running sums, for 60 and for 5 minutes. The memory is constant, and each request costs a constant time. The burn rate is bad/(all · allowed share). Tests: no requests at all must not divide by zero; exactly at the limit; a fault of three minutes must not ring; after the end of a fault, it must be silent after five minutes; requests that arrive late or in the wrong order; a gap of two hours in the stream must empty the ring.

**Exercise 77.28 (hard, design).** An agent processes invoices without people: read, check, book. Design its monitoring. Which mistakes can no technical metric see?

*Solution.* Technical: finished tasks, time, cost, number of steps, errors of tools, repeated equal calls. In content: rules that must always hold, such as “the sum of the items is the total”, “the supplier exists”, “no invoice twice”. Each booking has a trace with the document, the steps and the versions. A random sample of 2 percent and all amounts above a limit are checked by people. From these come the real error rates. No metric sees an invoice that is consistent and wrong, such as a forged one or one booked to the wrong year. Only the sample and the later comparison with bank and suppliers can find it. The agent may book up to a limit alone, and if the error rate in the sample exceeds 1 percent, every booking goes to a person again.

**Exercise 77.29 (hard).** Two teams have the same availability, 99.9 percent. Team A has 40 short incidents per month, team B has one of 43 minutes. Which is better for the users? What does the number hide?

*Solution.* Both lose 43 minutes. For somebody who sends an email, one minute is not noticeable, and B is worse. For a long calculation that must begin again after each interruption, A is worse. The number also hides *when* it happened and *who* was affected: all users a little or a few completely. So report in addition the longest interruption, the number of affected users, and the share of users with more than, say, 1 percent failed requests.

**Exercise 77.30 (hard, interview topic).** Write the message to the company in the first 20 minutes of an incident, and the summary afterwards. Which information belongs in each?

*Solution.* First message: “Since 14:10, about 20 percent of the payments in Italy fail. We went back to the previous version at 14:25 and are watching. Next message at 14:45. Lead: Anna.” It contains the effect, the size, the beginning, the action, and the time of the next message. It contains no guess about the cause. The summary afterwards contains the timeline with times, the effect in users and euros, the chain of causes, why it was not noticed earlier, what worked well, and three to five improvements with a name and a date. It names steps and systems and not guilty people.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
from scipy.stats import binom
near = lambda x, y, tol=6e-3: np.allclose(x, y, atol=tol, rtol=0); ln, s = math.log, math.sqrt
assert near([.99 * 50 + .01 * 5000, 1 - .99 ** 20, .9999 * .999, 1 / .2, 1 / .05], [99.5, .182, .9989, 5, 20]) and near(1e4 * 60 * 24 * 30 * .001, 432000)
assert near([.02 * 720, .05 * 720 / 6, 60 * 14.4 / 100, 30 / 5, 30 / 10, 43200 * .001], [14.4, 6, 8.64, 6, 3, 43.2]) and near([.05 * 672 / 4, 4 * 8.4 / 20], [8.4, 1.68])
psi = lambda p, q: sum((b - a) * ln(b / a) for a, b in zip(p, q)); ks = lambda p, q: np.abs(np.cumsum(p) - np.cumsum(q)).max()
assert near([psi([.5, .3, .2], [.4, .3, .3]), ks([.5, .3, .2], [.4, .3, .3]), psi([.6, .3, .1], [.5, .3, .2])], [.063, .10, .088]) and near([s(1 / 5e5), s(2 / 5e5)], [.0014, .002], 1e-4)
assert [round(x) for x in (9000 * .02 + 1000 * .05, 9000 * .015 + 1000 * .095)] == [230, 230] and near([np.mean([.9, .7, .6, .8]), .07 / .7, (.126 - .04) / .86], [.75, .1, .1]) and near([1 - math.exp(-1 / 3)], [.28])
def judge(a, sen, spe, n, np_, nn):
    p = (a + spe - 1) / (sen + spe - 1); t = [a * (1 - a) / n, p * p * sen * (1 - sen) / np_, (1 - p) ** 2 * spe * (1 - spe) / nn]; return p, np.array(t) * 1e5, 1.96 * s(sum(t)) / (sen + spe - 1)
p, t, h = judge(.098, .85, .95, 3000, 200, 200); assert near(p, .06) and near(t, [2.9, .2, 21], .06)
p, t, h = judge(.07, .80, .96, 5000, 100, 100); assert near([p, h], [.039, .050], 6e-4) and near(t, [1.3, .25, 35.4], .06) and near(judge(.07, .8, .96, 5000, 100, 2000)[2], .015, 6e-4)
assert near(judge(.08, .9, .97, 1, 1, 1)[0], .057) and near([.057471 * .9, .942529 * .03], [.052, .028])
def cusum(z, k=.5):
    out = [0.]
    for x in z: out.append(max(0, out[-1] + x - k))
    return out[1:]
assert near(cusum([1.2, .3, 1.5, 2, .9, 1.4]), [.7, .5, 1.5, 3, 3.4, 4.3]) and near(cusum([.2, 1.4, .8, -1.5, 1.9, 1.6, 1.8]), [0, .9, 1.2, 0, 1.4, 2.5, 3.8])
arl = lambda mu, h, k=.5: (math.exp(-2 * (mu - k) * (h + 1.166)) + 2 * (mu - k) * (h + 1.166) - 1) / (2 * (mu - k) ** 2)
assert near([arl(0, 4), arl(1, 4), arl(0, 5) / arl(0, 4), arl(1, 5) - arl(1, 4), 338 / 200], [338, 8.3, 2.8, 2, 1.69], .6) and near([arl(0, 9.48) / 84000, arl(1, 9.48)], [1, 19.3], .03) and 200 * 24 * .05 == 240
need = lambda var, d: 9 * var / d ** 2; assert near([need(.0475, .0095) / 1e3, need(.0475, .95) / .01], [4.74, 47.4], .06) and near([need(.21, .0016) / 1e3, 1 - .992 ** 40], [738, .27], .6)
assert near([.8 * .99 + .2 * .95, .2 * .99 + .8 * .95, 7 / 13], [.982, .958, .54]) and 800 * 4 == 3200 and 3 ** 3 == 27 and near([100 / 9, 75 * 6 / 5, 5 / 6], [11.1, 90, .833], .02)
assert near([.01 * 100, .99 * 3, .005 * 80, .995 * 2, 1.99 / .005], [1, 2.97, .4, 1.99, 398])
av = lambda d, m, e: 1 - (d + m) / (e * 1440); assert near([av(30, 60, 30), av(5, 60, 30), av(5, 15, 30), av(5, 15, 15)], [.9979, .9985, .99954, .99907], 6e-5) and near(binom.sf(11, 17, .5), .072)
assert near([.1 * .1 * 50, .13 * .05 * 40, .08 * .06 * 60, .09 * .05 * 62], [.5, .26, .288, .279], 6e-4) and near([1e4 * 5e3 * 86400 / 1e12, s(.09 / 200)], [4.32, .0212], 6e-4)
assert near([6e7 * .0005, 9000 / 3e4, .0045 / .0005, 270 / 1e4, 190 / .7], [3e4, .3, 9, .027, 271.4], .06) and near([20 / (1 - r) for r in (.5, .8, .9, .95)] + [21 / (1 - .945)], [40, 100, 200, 400, 382], .3)
assert near([s(400 * .05 * .95), 2.4 / 4.36, 9 * .0475 / .006 ** 2 / 1e3, 9 / 200], [4.36, .55, 11.9, .045], .03) and near((505000 - 500000) / s(1e6) * 1, 5, .1)
x = np.array([980, 1020, 1010, 990]); assert near([x.mean(), x.std(ddof=1), -60 / x.std(ddof=1)], [1000, 18.3, -3.29], .05) and near([60 * 10, 2 * 247.5, 600 / 1095, 60 / 62], [600, 495, .548, .968])
assert near([9 * .003 * .997 / .002 ** 2, 6730 / 3600], [6730, 1.87], 1) and near([.02 / (1 - 40 * .02), (40 * .1 + 1) * .02], [.1, .1])
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Monitoring and denominator shifts

**Fundamentals.** Alerts rise from 10 to 20 while requests double from 1,000 to 2,000. What changed in the alert rate?

**Follow-up.** Overall error is flat, yet a small customer segment reports a regression. How do you investigate without hiding it in an average?

### Worked solutions

**Fundamentals.** Nothing. The rate is $10/1000=1$ percent and $20/2000=1$ percent. The number of alerts has doubled together with the requests.

**Follow-up.** Calculate the error rate of this segment before and after the change, with its uncertainty, and compare it with similar segments. Look at which versions and machines the segment uses. Then say two things: how much worse it is for these customers, and how much they contribute to the total. A segment with 1 percent of the traffic can have ten times as many errors while the total moves only slightly.

## Further reading

Betsy Beyer et al., *The Site Reliability Workbook* (O'Reilly, 2018, free online), develops burn-rate alerting. Eric Breck et al., "The ML test score" (2017), and D. Sculley et al., "Hidden technical debt in machine learning systems" (2015), discuss monitoring and feedback loops. Shreya Shankar et al., "Operationalizing machine learning: an interview study" (2022), reports how practitioners monitor models. Joaquin Quiñonero-Candela et al., *Dataset Shift in Machine Learning* (MIT Press, 2009), and Stephan Rabanser, Stephan Günnemann and Zachary Lipton, "Failing loudly: an empirical study of methods for detecting dataset shift" (NeurIPS 2019), cover drift detection. E. S. Page, "Continuous inspection schemes" (Biometrika, 1954), introduced CUSUM. Aleksander Fabijan et al., "Diagnosing sample ratio mismatch in online controlled experiments" (KDD 2019), covers SRM. Chapter 57 develops distribution shift, and Chapter 96 experiment design. For the theory added in this edition: E. S. Page, "Continuous inspection schemes" (Biometrika, 1954); Gary Lorden (Annals of Mathematical Statistics, 1971) and George Moustakides (Annals of Statistics, 1986) on the optimality of CUSUM; David Siegmund, *Sequential Analysis* (1985); Yoav Benjamini and Yosef Hochberg (JRSS B, 1995); Zachary Lipton, Yu-Xiang Wang and Alexander Smola ([arXiv:1802.03916](https://arxiv.org/abs/1802.03916)); Stephan Rabanser, Stephan Günnemann and Zachary Lipton ([arXiv:1810.11953](https://arxiv.org/abs/1810.11953)); Saurabh Garg et al. ([arXiv:2201.04234](https://arxiv.org/abs/2201.04234)); Xiaoyu Chu et al. ([arXiv:2501.12469](https://arxiv.org/abs/2501.12469)); James Reason, *Human Error* (1990); Richard Cook, "How complex systems fail" (1998); and Nancy Leveson, *Engineering a Safer World* (2011).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D06: Production ML engineering: technical debt and readiness](source:D06).

*Added in December 2026.* Incident reports, read as full pages: Anthropic, [A postmortem of three recent issues](https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues) (September 2025); OpenAI, [Expanding on what we missed with sycophancy](https://openai.com/index/expanding-on-sycophancy/) (May 2025); Cloudflare, [Cloudflare outage on November 18, 2025](https://blog.cloudflare.com/18-november-2025-outage/); Amazon Web Services, [Summary of the DynamoDB service disruption](https://aws.amazon.com/message/101925/) (October 2025). Read as abstracts and search extracts: Chauvin et al., [Log probability tracking of LLM APIs](https://arxiv.org/abs/2512.03816) (2025); [ITBench](https://arxiv.org/abs/2502.05352) (2025); OpenTelemetry, [Inside the LLM call](https://opentelemetry.io/blog/2026/genai-observability/) (2026). The question marked as reported comes from PracHub: [support for stakeholders](https://prachub.com/interview-questions/how-would-you-support-ml-stakeholders) (Netflix). Its origin was not verified, and the wording here is ours. The worked design follows a [PracHub question without a company](https://prachub.com/interview-questions/production-model-monitoring). The calculations about the incidents, such as the necessary number of checked answers, are ours.

