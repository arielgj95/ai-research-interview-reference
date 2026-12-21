# Monitoring, reliability, and production failure analysis

A ranking service returns the same number of successful responses as yesterday, but shoppers stop buying. The model may have changed, a feature may have stopped updating, or the outcome logging may be late. A dashboard that only counts successful requests cannot distinguish those cases.

Start by reconstructing what selected requests saw and comparing the affected group with a group that still works. Then work backward through the data, model, infrastructure and outcome signals until one explanation predicts the timing and scope of the change.

## Layers of signals

Monitoring is organized as a hierarchy, from what the business cares about to what the machines are doing. **Business and product metrics** (revenue per session, conversion, retention, fraud losses, task completion, satisfaction) are what ultimately matter, but they are noisy, delayed, and influenced by many factors other than the model. **Model-quality metrics** (accuracy, calibration, ranking quality, recall) need labels, which may arrive late. **Prediction metrics** (distributions of scores, the fraction of positive decisions, the mix of candidate sources, output lengths) are available immediately and detect many problems before labels arrive. **Data metrics** (schema, volume, freshness, missingness, feature distributions) catch upstream breakage at its source. **System metrics** (latency percentiles, throughput, errors, saturation, fallback rates, cost) describe the service. A complete answer to "what do you monitor?" names signals at each layer, says which are available immediately and which are delayed, and explains which alerts page someone and which open tickets.

Service-level indicators and objectives (Chapter 69) apply to all layers. Beyond availability and latency, machine-learning services should have SLIs such as the fraction of requests served by the primary model rather than a fallback, the freshness of critical features and indexes, and, where labels permit, calibration within bounds. **Burn-rate alerting** makes SLO alerts actionable: instead of alerting whenever a metric crosses a threshold, it measures how fast the error budget is being consumed. If the SLO allows 0.1% bad requests over 30 days and the current bad rate is 5%, the budget burns 50 times faster than sustainable and will be exhausted in under a day. A common scheme pages on fast burns (for example, a burn rate above 14.4 sustained over both the last hour and the last five minutes, which consumes 2% of a 30-day budget in an hour) and opens tickets for slow burns (a rate above 1 over several days), so that both outages and chronic regressions are caught without alerting on brief blips.

### Where the burn-rate thresholds come from

Burn-rate rules are derived from one identity. Let the SLO allow a fraction $\epsilon$ of bad events over a window of $T$ hours (for 99.9% over 30 days, $\epsilon=0.001$ and $T=720$). The **burn rate** of a period is its bad-event fraction divided by $\epsilon$; burning at rate $b$ for $w$ hours consumes the fraction

```math
\frac{b\thinspace w}{T}
```

of the whole budget **if traffic is constant**. For a request-count SLO with variable traffic, let $N_w$ be requests in this period and $N_T$ requests in the full budget window. Then the fraction spent is $bN_w/N_T$. For example, an hour containing one tenth of the month’s requests consumes twice the budget at burn rate 20, even if an hour at average monthly traffic would consume only $`20/720\approx2.8\%`$. To forecast depletion when the full window has yet to elapse, state the traffic forecast as well as the current error rate. [Google SRE Workbook, Alerting on SLOs](https://sre.google/workbook/alerting-on-slos/). A rule is designed by choosing what fraction of the budget should trigger a page and over what window: "page when 2% of the monthly budget has been spent in one hour" gives $b=0.02\times720/1=14.4$, and "page when 5% has been spent in six hours" gives $b=0.05\times720/6=6$. Three properties of such rules follow from the same arithmetic. **Detection time**: a sustained incident with burn rate $b$ starting from a full clean window at constant traffic crosses a threshold $b^\ast$ averaged over $w$ after about $w\thinspace b^\ast/b$, so severe incidents are detected fast and moderate ones slowly, in proportion to how fast they spend the budget. **Missed incidents**: an incident whose burn rate is below every threshold is never paged on, however long it lasts, which is why a slow-burn rule over a long window (or a ticket on a burn rate above 1 over days) accompanies the fast rule. **Reset time**: a single long window keeps firing after the incident is over, until the bad period leaves the window; requiring the rule to hold over a short window as well (5 minutes for the one-hour rule, 30 minutes for the six-hour rule) makes the alert stop soon after the problem does. Static error-rate thresholds have none of these guarantees: they page on brief blips that cost little budget and ignore slow regressions that cost a lot.

The laboratory simulates a service with 10,000 requests per minute, a baseline error rate of 0.02% and an error budget of 432,000 failed requests per 30 days. None of the three rules pages in 30 quiet days. A static rule (error rate above 1% over 5 minutes) pages on a three-minute 3% blip that costs 0.2% of the budget, detects 10% and 2% error rates within 1 and 3 minutes, but misses a 0.8% error rate for ten hours while it spends 11.1% of the budget. A single one-hour burn-rate rule ignores the blip, detects 10% errors after 9 minutes and 2% after 44 minutes (2.1% and 2.0% of the budget, as designed), also misses the 0.8% incident, and keeps firing for 51 minutes after a 30-minute outage ends. The multiwindow pair of rules behaves like the single rule on severe incidents, detects the 0.8% incident after 266 minutes at 5.0% of the budget (the slow rule's design point), and stops firing 28 minutes after the outage, when the slow rule's 30-minute window clears.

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

### Practice when both average and p99 hide a slow tail

Exactly 99% of requests finish in 50 ms and the remaining 1% in 5 seconds. The mean is $0.99(50)+0.01(5000)=99.5$ ms. It may look acceptable for a service that promises most answers within 100 ms. With the population definition $q_{0.99}=\inf\lbrace t:P(T\le t)\ge0.99\rbrace$, even the p99 is only 50 ms. The slow group is visible in the rate above a threshold, such as $`P(T>1000~\mathrm{ms})=0.01`$, or by looking beyond p99. Sample percentile interpolation can give a different number near a boundary, so state the estimator when comparing dashboards.

For availability, a time-based target of 99.9% over 30 days allows $30\cdot24\cdot60\cdot0.001=43.2$ minutes of unavailability. If your objective counts failed requests instead, a failure minute during peak traffic can use much more budget than the same minute overnight. The denominator for that objective is all eligible requests in the window, not the number of minutes.

## Data monitoring comes first

Most silent model failures originate in data, and data problems are cheaper to detect than their consequences. **Schema drift** (a field renamed, retyped or removed) is caught by schema validation at ingestion. **Semantic drift without schema drift** is harder: the field's type is unchanged but its meaning is not, as when a client starts sending prices in cents, a timestamp switches time zones, or a category taxonomy is reorganized. Distribution monitoring and parity checks against logged serving values catch these (Chapter 73). **Freshness** monitors the age of each feature and dataset against its requirement. **Missingness** monitors the fraction of missing values per feature; a dangerous variant is **default-value masking**, where a failing lookup silently substitutes a default, so the feature is never "missing" but is wrong for a large fraction of requests; the rate at which defaults are served should be tracked explicitly. **Cardinality** and the **out-of-vocabulary rate** of categorical features reveal new categories, client changes and bot traffic.

**Distribution drift** compares the current distribution of a feature with a reference (training data or a recent stable period). Common measures are the population stability index (Chapter 72), the Kolmogorov–Smirnov statistic, the Wasserstein distance, and, for categorical features, the Jensen–Shannon divergence or a chi-square statistic. At production volumes, any hypothesis test becomes significant for negligible shifts, because with millions of samples even a tiny difference is statistically detectable; the laboratory shows a KS test rejecting with $p<10^{-10}$ for a shift of 0.02 standard deviations. Drift monitoring should therefore use effect sizes with thresholds tuned to what matters, not p-values. Drift is also not always harmful: the distribution of hour-of-day changes every hour, the item catalogue changes every day. Weighting drift by feature importance (or, better, by the model's sensitivity to the feature) focuses attention on drift that can change predictions, and the ultimate test is whether prediction quality changes.

## Prediction, calibration, and label-based monitoring

**Prediction drift**, a change in the distribution of model outputs, is available immediately and catches many problems: a broken feature usually shifts scores. For classifiers, the mean predicted probability and the fraction above each decision threshold are simple and sensitive; for rankers, the distribution of scores of the top-ranked items and the mix of candidate sources in final slates. **Calibration drift**, the ratio of predicted to observed positives, requires labels but can be computed as soon as fast labels arrive (clicks within minutes, purchases within hours) and is essential when predictions feed auctions, thresholds or forecasts. It should be computed by segment, because calibration errors in opposite directions cancel in aggregate.

The kinds of drift (Chapter 72) call for different responses. **Covariate drift** (inputs change, the relationship does not) may require nothing if the model generalizes, or recalibration of thresholds. **Label drift** (the base rate changes) shifts calibration and the optimal thresholds. **Concept drift** (the relationship between inputs and outcomes changes, as when fraudsters change tactics) degrades the model and requires retraining on recent data.

### Estimating quality before labels arrive, and the assumptions it needs

Two label-free estimators are common in production, and each is correct under exactly one kind of shift. **Confidence-based estimation** predicts accuracy as the mean of the model's confidence, $\frac1n\sum_i\max\big(\hat p(x_i),1-\hat p(x_i)\big)$, and the positive rate as the mean prediction. It is unbiased when the model is calibrated on the production distribution, which holds under pure **covariate shift**: if $P(y\mid x)$ is unchanged and the model was calibrated, it stays calibrated wherever the inputs move. Garg et al. (2022) refine the idea with a threshold on confidence learned on source data (average thresholded confidence). **Black-box shift estimation** (Lipton, Wang and Smola, 2018) assumes instead **label shift**, that $P(x\mid y)$ is unchanged while the class priors move. Then the distribution of the model's predictions on production data is the source confusion matrix applied to the new priors, $\mu_{\hat y}=C\thinspace q$, with $C_{ij}=P(\hat y=i\mid y=j)$ measured on labelled source data, so $q=C^{-1}\mu_{\hat y}$; for a binary classifier this is the Rogan–Gladen formula with the classifier's true- and false-positive rates in place of a test's sensitivity and specificity. Under label shift, mean confidence is biased because the model's prior is wrong, and under covariate shift the inversion is biased because $P(x\mid y)$ moved. Under **concept shift**, where $P(y\mid x)$ itself changes, neither estimator can see anything: the inputs and the model's outputs may look exactly as before while every prediction is wrong. Unlabelled monitoring therefore narrows the possibilities but cannot replace labels; it must be paired with a stream of labelled audits, even a small one, that tests the assumption it relies on.

The laboratory trains a calibrated classifier on two Gaussian classes with a positive rate of 0.3 (source accuracy 0.8614) and applies three shifts. Under covariate shift (inputs resampled toward the positive class with $P(y\mid x)$ fixed), the confidence-based accuracy estimate is 0.8529 against a true 0.8516 and the mean prediction 0.6708 against a true positive rate of 0.6688, while BBSE gives 0.9694. Under label shift to a positive rate of 0.10, BBSE gives 0.0985 against a true 0.0990, while the confidence estimate gives 0.8783 against a true accuracy of 0.9023 and the mean prediction is 0.1937. Under concept shift the true accuracy falls to 0.1350 while the confidence estimate still reads 0.8606 and the predicted positive rate 0.3002 against a true 0.7155.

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

**Delayed labels** complicate quality monitoring. If purchases arrive within a week and chargebacks within months, quality on recent traffic is unknown. Two practices help. Report quality only for **mature** cohorts, those whose label window has closed, and display the maturity date explicitly so that nobody reads an immature cohort's low conversion rate as a regression. Use **proxy metrics** with short delays that are known to correlate with the delayed outcome (add-to-cart for purchase, early dispute signals for chargebacks), and, where possible, survival-style estimates of the eventual rate from partially observed cohorts (Chapter 72).

**Feedback loops** need their own monitors, because they degrade systems slowly. Popularity concentration (the share of impressions going to the top 1% of items), catalogue coverage, the share of new items reaching a minimum exposure, and the diversity of candidate sources track whether a recommender is narrowing its own training distribution. These are guardrails for long-term health that short experiments do not capture (Chapter 96).

## Retrieval, embeddings, and indexes

Retrieval systems fail silently when their components fall out of sync. **Candidate-source drift**, a change in the share of final results coming from each retriever, often signals that one retriever broke or that its index is stale. **Index freshness** (the lag between an item's creation or update and its presence in the index) and **index recall** need probes: periodically run a sample of queries against both the approximate index and an exact search over the same data, and track recall at $K$ of the approximate results; a drop indicates misconfiguration, a degraded shard, or a distribution shift that the index's clustering no longer fits (Chapter 82). **Embedding drift** between model versions, or between the query encoder and the index, shows up as falling similarity scores of top results and collapsing overlap with previous results. For retrieval-augmented generation, monitoring adds the fraction of answers that cite retrieved sources, the rate of "no relevant document" outcomes, the freshness of the corpus, and, with sampled judging, whether answers are supported by their citations (Chapter 88).

## Language-model products: quality without labels

Language-model products have the hardest monitoring problem: almost no interaction comes with a quality label, and failures (a confident wrong answer, an unhelpful refusal, a subtle policy violation) are not visible in system metrics. Monitoring combines several imperfect signals. **Implicit user signals** include regeneration (the user asks for another answer), follow-up corrections ("that's wrong", "no, I meant"), abandonment, copying or accepting the output, explicit thumbs, escalation to a human, and task completion in agentic settings. Each is biased (most users never give feedback, and dissatisfied ones are overrepresented among those who do) but changes in them are informative. **Automated judges** score sampled conversations for correctness, helpfulness, groundedness and policy compliance; they scale but have their own biases and drift (a judge model upgrade changes the metric), so they are calibrated against **sampled human audits** and monitored for agreement with humans over time (Chapter 95). **Operational signals** specific to language models include output length distributions (a verbosity regression after a model update), refusal rates (over-refusal after a safety change), context-limit failures and truncation rates, tool-call failure rates, time to first token and time per output token, prefix-cache hit rates, and the share of traffic routed to each model. A combination of these is how hallucination is monitored in practice: sampled judging of groundedness for retrieval-backed answers, user correction rates, and targeted audits of high-risk domains.

**Correcting a judge's rate.** An automated judge is a classifier with errors, and a rate it reports is biased unless its errors are corrected. If the judge flags a truly bad answer with probability $s$ (sensitivity) and a good answer with probability $1-c$ (one minus specificity), the flag rate is $a=s\pi+(1-c)(1-\pi)$ for a true bad-answer rate $\pi$, and the Rogan–Gladen estimator $\hat\pi=(\hat a+\hat c-1)/(\hat s+\hat c-1)$ removes the bias (Chapter 72). Its uncertainty has two sources, the production sample that estimates $a$ and the human-labelled gold set that estimates $s$ and $c$, and the delta method combines them:

```math
\mathrm{Var}(\hat\pi)\approx\frac{1}{(s+c-1)^2}\left[\frac{a(1-a)}{n}+\pi^2\frac{s(1-s)}{n_+}+(1-\pi)^2\frac{c(1-c)}{n_-}\right],
```

with $n$ production items judged and $n_+$, $n_-$ gold items that are truly bad and truly good. At a low base rate the false-positive term dominates the raw rate, so a judge with 95% specificity can double a 5% rate, and the gold set, not the production sample, often limits precision; the formula tells how to split the labelling budget between them. The gold set must also be refreshed when the judge or the production distribution changes, because $s$ and $c$ are properties of the pair. The laboratory uses a true rate of 6%, a judge with sensitivity 0.85 and specificity 0.95, a gold set of 400 items (half bad) and 3,000 judged production answers. Over 2,000 repetitions, the raw flag rate averages 0.0981, the corrected estimate 0.0599, and the 95% interval, with an average half-width of 0.0380, covers the true rate in 94.1% of repetitions.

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

## Detection and alerting

Detecting a regression in a noisy, seasonal metric is a statistical problem. **Seasonality** (daily and weekly cycles, holidays) must be removed before comparing: compare with the same hour of the same weekday in previous weeks, or with a forecast from a seasonal model, and alert on the residual. **Change-point detection** finds the moment a metric's level shifted. The CUSUM procedure accumulates evidence of a shift: with standardized residuals $z_t$ and an allowance $k$, it tracks $S_t=\max(0,S_{t-1}+z_t-k)$ and alarms when $S_t$ exceeds a threshold $h$; it detects small persistent shifts that threshold alerts miss, with a tunable trade-off between detection delay and false-alarm rate. The laboratory applies it to a seasonal metric.

### The statistics of change detection

**CUSUM and its run lengths.** CUSUM is the log-likelihood-ratio test of Chapter 76 run continuously and restarted at zero whenever the evidence turns against a change. For standardized residuals that are $\mathcal N(0,1)$ before a change and $\mathcal N(\delta,1)$ after it, the log-likelihood ratio of one observation is $\delta(z_t-\delta/2)$, so the recursion with allowance $k=\delta/2$ accumulates exactly that evidence (scaled by $\delta$), and the threshold $h$ trades false alarms against delay. The two operating characteristics are **average run lengths**: $`\mathrm{ARL}_0`$, the mean time between false alarms when nothing changes, and $`\mathrm{ARL}_1`$, the mean delay to detect a change of size $\delta$. Lorden (1971) and Moustakides (1986) proved that CUSUM minimizes the worst-case detection delay among all procedures with the same false-alarm rate, which is why it is the default for a shift of known size. Siegmund's approximation gives both run lengths for Gaussian data:

```math
\mathrm{ARL}(\mu)\approx\frac{e^{-2\Delta b}+2\Delta b-1}{2\Delta^2},\qquad\Delta=\mu-k,\quad b=h+1.166,
```

with $\mu=0$ for $`\mathrm{ARL}_0`$ and $\mu=\delta$ for $`\mathrm{ARL}_1`$. $`\mathrm{ARL}_0`$ grows exponentially in $h$ while $`\mathrm{ARL}_1`$ grows only linearly, so a modest increase of the threshold buys many fewer false alarms at a small cost in delay. Applied to hourly data, an $`\mathrm{ARL}_0`$ of about 340 hours means a false alarm every two weeks per monitored series, which is the number to multiply by the number of series. The laboratory checks the approximation with $k=0.5$: for $h=3$, 4 and 5 the simulated $`\mathrm{ARL}_0`$ is 121, 337 and 916 (approximation 119, 338 and 938) and the delay after a one-standard-deviation shift is 6.48, 8.40 and 10.46 observations (6.36, 8.34 and 10.34).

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

**Many metrics at once.** A monitoring system tests many series repeatedly, and per-test error rates multiply. With $m$ independent tests at level $\alpha$, about $m\alpha$ fire by chance in each round: 200 metrics checked hourly at 5% produce about 240 false alerts a day. Controlling the **family-wise** error rate with Bonferroni's $\alpha/m$ removes nearly all of them and also most of the real alerts. The **false discovery rate**, the expected share of alerts that are false, is the more useful target for alerting, and the Benjamini–Hochberg procedure controls it: sort the $m$ p-values, find the largest $j$ with $p_{(j)}\le j\alpha/m$, and alert on the $j$ smallest. It adapts to how many real changes there are: when many metrics have truly shifted, it lets more through. Correlated metrics, which are the rule when one root cause moves many of them, are handled by grouping metrics before testing, and the procedure remains valid under positive dependence. The laboratory tests 200 metrics hourly for a day, 5 of which have a real shift: a per-test 5% level raises 342 alerts, 226 of them false; Bonferroni raises 27, all true, but finds only 27 of the 120 shifted metric-hours; Benjamini–Hochberg at 5% raises 86, of which 84 are true and 2 false.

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

**Alert fatigue** destroys monitoring: an on-call engineer who receives dozens of false alarms per week stops reading them. Principles that keep alerts actionable are to page only on **symptoms** that affect users or objectives (SLO burn, prediction-distribution collapse, a fallback-rate spike), and to route **causes** (a feature's drift, a pipeline's delay) to dashboards and tickets; to group **correlated metrics**, since one root cause triggers many alerts; and to make thresholds **scale-aware**, since a 10% change in a cohort with a hundred events is noise and in a cohort with a million is a disaster. Every alert should link to a runbook.

**Distributed tracing** with sampled traces and **request exemplars** (stored examples of slow or failed requests attached to metrics) let engineers move from an aggregate anomaly to concrete requests. Every log line and trace should carry the **model, feature, index and configuration versions** that served the request, so that a regression can be attributed to a version.

## Cohorts, rare subgroups, and fairness

Aggregate metrics hide localized failures. A model can improve on average while failing badly for a country, a language, a device type, a new-user cohort, or a demographic group. Monitoring by **cohort** computes key metrics per segment, with confidence intervals so that small segments are not over-interpreted. **Rare subgroups** need special care: their metrics are noisy, so monitoring uses longer windows, pooled estimates, or targeted audits. **Fairness monitoring** tracks error rates, calibration and outcome rates across groups relevant to the application (Chapter 59), and **drift by subgroup** detects populations whose inputs changed even if the aggregate did not.

### Tell a change in traffic from a change in quality

Yesterday, 80% of 10,000 requests came from desktop and 20% from mobile. Today the shares are reversed. Desktop meets the response deadline on 99% of requests on both days, and mobile meets it on 95% on both days. Did the service get slower?

On the first day there are $8{,}000(0.99)+2{,}000(0.95)=9{,}820$ successes. On the second there are $2{,}000(0.99)+8{,}000(0.95)=9{,}580$. The total drops from 98.2% to 95.8%, even though both cohort rates stayed the same. The user-facing drop is real. To check for deterioration within the cohorts, recompute today's rates with yesterday's traffic weights. This gives $`0.8(0.99)+0.2(0.95)=98.2\%`$, which matches yesterday's number.

Check both views. The observed traffic mix is the one users experienced and should count toward the service objective. The fixed mix helps diagnose the change. It can miss a regression inside a cohort if the cohort is too broad. In this example, inspect what changed mobile traffic, check whether a client release changed request timing or its reporting, and look at queue and network time within the mobile cohort.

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

Silent failures are worse than crashes, so systems include active probes that do not wait for users to notice. **Model canary datasets** are fixed sets of inputs with known expected outputs (or known outputs of the previous model) that are scored by the production system every hour; a change in their predictions without a model release indicates a change in preprocessing, features or runtime. **Synthetic and end-to-end canaries** send artificial requests through the full path, including feature fetch and post-processing, and check the results. **Canary features** inject known values into a pipeline and verify that they arrive unchanged at serving. **Shadow predictions** from the previous model on live traffic, compared with the current model's, show which requests changed; **ranking-overlap** metrics (the Jaccard similarity of top-$`K`$ sets, rank correlation of shared items) between consecutive days or versions flag sudden reorderings. **Prediction-diff tooling**, which lists the inputs whose predictions changed most between versions along with their features, makes changes inspectable; feature attributions of those differences are suggestive but not proof of cause.

**Lineage and provenance** (Chapter 72) make it possible to answer "what changed?" quickly: which data snapshot, code version and configuration produced the serving model, which upstream sources feed each feature, and which models consume a given source.

## The incident lifecycle

An incident proceeds through detection, triage, mitigation, resolution and learning. **Triage** establishes severity (user impact, financial impact, safety impact, number of users affected) and assigns an incident commander. **Mitigation comes before root cause**: roll back the suspected change, switch to a fallback, disable a feature, or shed load first, then investigate; a correct diagnosis two days later does not help users affected now. A **timeline** records when symptoms began, which changes preceded them, and what was done.

**Change correlation** is the most productive first step: list everything that changed shortly before the symptoms started, across code deployments, model releases, feature-definition changes, data pipeline changes, configuration and experiment changes, dependency releases, infrastructure changes and traffic shifts (a marketing campaign, a new client version). Many incidents are explained by one of them. **No-change incidents**, where nothing internal changed, point to external causes: a shift in user behaviour, a holiday, an upstream data provider, an adversary adapting.

**Rollback may not restore the previous behaviour immediately.** A bad model that ran for a day wrote its decisions into logs that the next training run will consume (feedback contamination), filled caches with its outputs, updated online-learned parameters, and changed users' behaviour (users shown poor recommendations may have left). Rollback must therefore be **coupled**: revert the model together with its caches, online parameters and any state it wrote, and mark the incident window so that its data is excluded or down-weighted in training (**incident-aware training data**). Otherwise the next retrained model inherits the incident.

**Root-cause analysis** should look for the chain of conditions that allowed the failure, not a single culprit, and should produce changes that prevent recurrence: a missing validation check, a missing canary, a missing alert, a too-permissive rollout. "Five whys" is useful when applied carefully, since asking "why" repeatedly can lead to a single linear story when the real cause is a combination of factors. Blameless postmortems keep the focus on systems.

### Incident arithmetic and theories of failure

Two calculations make reliability work prioritizable. Each incident costs its **time to detect** plus its **time to mitigate** (MTTD plus MTTR), so with incidents every MTTF on average, availability is about $1-(\mathrm{MTTD}+\mathrm{MTTR})/\mathrm{MTTF}$, and the three levers trade one for one: with one incident a month, cutting detection from 30 to 5 minutes raises availability from 0.99792 to 0.99850, and cutting mitigation from 60 to 15 minutes raises it to 0.99954, better than the 0.99907 of having incidents twice as often with the same fast response. This is the quantitative case for burn-rate alerts (detection) and practised rollbacks and fallbacks (mitigation) over trying to prevent every failure. The second calculation asks whether incidents became more frequent. Incident counts are small, so comparisons need exact tests: if 12 incidents occurred this quarter and 5 the previous one, then under equal rates the share falling in this quarter is binomial with 17 trials and probability one half, and at least 12 of 17 has probability 0.072, suggestive but not conclusive.

Theories of how failures happen guide what postmortems look for. Reason's model of **latent conditions** (the "Swiss cheese" picture) holds that accidents need several defences to fail together, each because of conditions created long before (a missing validation, an untested fallback, an alert routed nowhere), so the useful output of an analysis is the set of defences that failed, not the operator who acted last. Cook's "How complex systems fail" (1998) observes that complex systems run in a degraded mode all the time and that failures need multiple contributors, which is the argument against single root causes. Leveson's STAMP (2011) treats safety as a control problem: incidents happen when the controls that constrain a system's behaviour are missing, inadequate or acting on wrong information. For machine-learning systems the controls are the gates, monitors and contracts of Chapters 72–77, and an incident review asks which of them should have constrained the failure and why it did not.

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

### Research on monitoring and incidents

Label-free performance estimation and shift detection have a substantial literature: Rabanser, Günnemann and Lipton (2018) compared shift-detection methods empirically and found that two-sample tests on representations from a pretrained classifier, used for dimensionality reduction, performed best across the shifts they studied; Lipton et al. (2018) introduced black-box shift estimation; Garg et al. (2022) proposed average thresholded confidence for predicting accuracy on shifted data and proved that, in general, identifying the accuracy on a shifted distribution is as hard as identifying the optimal predictor there, so every such method rests on an assumption about the shift. On incidents of machine-learning services, Chu et al. (2025) characterized outages of public LLM services across three providers, reporting differences in failure frequency, recovery time and failure isolation between providers and weekly and monthly periodicity in failures.

## When drift should trigger retraining

Automatic retraining on detected drift is tempting and dangerous. Drift may be harmless (seasonal), may be caused by a data bug (retraining would learn the bug), or may be adversarial (retraining on poisoned data). Retraining should therefore be **scheduled** with gates (Chapter 75), with drift raising alerts that a human or a validated policy acts on. Lighter responses are often more appropriate. **Recalibration** fixes probability mapping when the base rate or score distribution shifted but the ranking is still good. **Threshold adjustment** restores an operating point (a review-queue size, a precision target). Retraining is needed when the relationship between inputs and outcomes changed, which is established by quality on recent labelled data, not by input drift alone. **Champion–challenger** evaluation of the retrained model against the current one on the same recent data decides whether to release it.

## Worked diagnoses

**Click-through rate rose but revenue fell after a ranking launch.** This is not contradictory, because CTR is a proxy. Revenue per impression decomposes as

```math
\text{RPI}=\text{CTR}\times\text{CVR}_{\text{post-click}}\times\text{AOV},
```

with post-click conversion rate CVR and average order value AOV. If CTR rose from 10% to 13% while post-click conversion fell from 10% to 5% and order value from €50 to €40, revenue per impression fell from €0.50 to €0.26. The first hypothesis is objective mismatch: the ranker optimized clicks and promoted clickable, cheap or misleading items. Then verify **experiment integrity**: a **sample ratio mismatch**, where the observed split of users between arms differs from the designed split by more than chance, indicates a broken assignment or logging bug and invalidates the comparison; it is tested with a chi-square test (the laboratory shows one). Then decompose by segment (new and returning users, categories, devices), check the candidate distribution (did a new retriever supply cheaper items?), account for delayed conversions (purchases lag clicks, so early revenue comparisons are biased against the arm that shifted clicks later), and consider long-term effects. The fix is to rank by an estimate of value: a multi-task model of click, purchase given click, and value, combined in the ranking score, with revenue and returns as guardrails.

**Offline evaluation unchanged, but customer satisfaction with an assistant dropped 15%.** Work from the outside in. Confirm the **production model identity**: is the deployed bundle the one that was evaluated, with the same system prompt, sampling parameters, tokenizer and safety configuration? Check for **prompt or sampling mismatch** between evaluation and production. Check **traffic shift**: a new client, market or use case can bring requests the evaluation set does not cover. Check conversation-level issues: longer conversations hitting **context truncation**, losing earlier instructions. Check **retrieval degradation** (a stale index, a broken connector) and **tool failures**, which evaluation with mocked tools would not reveal. Check **latency**, since slower responses lower satisfaction independently of content, **output length** shifts, and **over-refusal** after a safety update. Finally, check whether the **satisfaction measurement** itself changed (a new survey prompt, a different sampling of who is asked). Each hypothesis has a quick test using logged conversations, sampled judgments and per-segment metrics.

**A 100-billion-parameter model's p99 latency spikes while average accelerator utilization looks normal.** Averages hide the tail. Split latency into time to first token and time per output token. If **TTFT spikes but TPOT is stable**, the problem is in admission and prefill: queueing behind long prompts, prefill batches delaying new requests, prefix-cache miss bursts (after a cache eviction or a system-prompt change), or front-end connection issues. If **TPOT spikes**, look at decode: KV-cache pressure forcing preemption and recomputation, batches grown so large that each step is slow, a straggler device in a tensor-parallel group, collective-communication tails, or a kernel falling back to a slow path for certain shapes (for example, a quantized kernel not supporting a sequence length). Check load imbalance across replicas from session affinity, and CPU-side bottlenecks in tokenization or scheduling. Per-replica and per-request traces with these breakdowns localize the cause; adding replicas fixes only queueing.

**A feature service is down.** The response depends on the feature's role. For optional features of a recommender, serve with defaults (the model was trained with feature dropout) or switch to a fallback model trained without them, and alert. For critical features of a high-stakes decision (fraud velocity features), the choice between **fail open** (approve, protecting customer experience and revenue) and **fail closed** (decline or challenge, protecting against fraud) is a business decision made in advance from the costs: failing closed on all payments during an outage can cost more than the fraud it prevents, so a common policy is to fail open below an amount threshold and challenge above it. The fallback's frequency and cost are monitored, and the outage is excluded from training data or labelled as such.

**A 15% drop in production quality with no recent release.** Establish whether the metric is real (a logging or label-pipeline change, an immature label cohort, a dashboard bug) by checking it against independent sources. Localize by segment and time: when did it start, and is it concentrated in a region, platform, or category? Check data freshness and parity of key features, retrieval recall probes, and canary-dataset predictions, which distinguish a change in the system from a change in the world. If the system is unchanged and the world changed (a competitor's launch, a seasonal shift, adversarial adaptation), quality on recent labels will confirm concept drift, and retraining or recalibration with recent data follows.

## Cost and retention

Cost is monitored like any other metric: cost per thousand requests, per model, per tenant, and per unit of value (cost per successful task for agents, per million tokens for language models), with alerts for unexpected growth, such as an output-length regression that doubles generation cost. Energy use and its carbon intensity can be material at large scale. Monitoring data has its own retention policy: detailed request logs and conversation content are valuable for debugging and harmful if retained too long or accessed too widely, so they are sampled, access-controlled, minimized, and deleted on schedule, in tension with debugging needs (Chapter 97).

## Implementation laboratory

The laboratory shows that drift tests at scale need effect sizes, detects a change point in a seasonal metric with CUSUM, computes burn rates, tests for sample ratio mismatch, and measures ranking overlap.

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

The first block shows the scale problem: with half a million samples per side, a shift of 0.02 standard deviations, which would change almost no predictions, has a vanishing p-value, while the PSI stays near zero; the PSI exceeds the conventional 0.2 threshold only for the large shift. The CUSUM detects a 4% relative drop in a strongly seasonal conversion rate 13 hours after it begins, while a rule that alarms on a single hour three standard deviations below normal fires only after 33 hours, because the drop is small relative to hourly noise and only accumulated evidence reveals it. The burn rates show that a 5% bad rate exhausts a month's budget in about 14 hours and that a 0.08% bad rate is sustainable. The sample-ratio test flags a 0.4-percentage-point imbalance on a million users as almost certainly a bug, while the smaller imbalance is consistent with chance. The overlap metrics separate a stable ranking from a reshuffled one.

## Interview questions with model answers

**"What do you monitor for a deployed model?"** Business metrics with their delays; model quality on mature labelled cohorts and fast proxies; prediction distributions and calibration by segment; data freshness, schema, missingness, default rates and drift for important features; retrieval recall probes and index freshness; system latency, errors, saturation, fallback rate and cost; all tagged with versions, with burn-rate alerts on symptoms and tickets for causes.

**"How do you detect model drift when labels take a month?"** Monitor inputs and predictions immediately, fast proxy labels and early outcome signals within days, and quality on mature cohorts once labels arrive; estimate eventual rates for immature cohorts with delay models; use canary datasets to separate system changes from world changes.

**"Should drift automatically trigger retraining?"** No; drift can be harmless, caused by bugs, or adversarial. Drift alerts lead to diagnosis; recalibration or threshold changes handle base-rate shifts; retraining on a gated schedule handles concept drift confirmed by labels.

**"Why not fail closed when the fraud model is unavailable?"** Because declining all payments during an outage can cost more than the fraud prevented and harms customers; the policy should be chosen from costs in advance, often failing open for small amounts and challenging large ones.

**"How do you monitor hallucinations in production?"** Sample conversations for automated judging of groundedness and correctness, calibrated against human audits; track user corrections, regenerations and escalations; audit high-risk domains more heavily; for retrieval-backed answers, check that claims are supported by cited sources.

**"Average GPU utilization is normal but p99 latency is bad. Why?"** Averages hide tails: look at TTFT versus TPOT, queueing, long-context requests, KV pressure and preemption, stragglers in tensor-parallel groups, prefix-cache misses, kernel fallbacks, and imbalance across replicas.

## Hard interview questions with worked answers

**Q1 (rollback). "A bad ranking model ran for 18 hours before rollback. Two days later, quality is still below normal. Why, and what do you do?"** The bad model's effects persist through state it influenced: its impressions and outcomes entered the training logs, so the next daily retraining learned from a distorted distribution; caches held its rankings; online-updated embeddings and counters absorbed its exposure pattern; and some users' behaviour changed. Exclude or down-weight the incident window in training data and retrain from a snapshot before it; flush caches and restore online parameters to pre-incident checkpoints; and monitor recovery of popularity-concentration and coverage metrics. Add a coupled-rollback runbook so that model, caches and online state revert together.

**Q2 (calibration by segment). "A credit model's overall predicted default rate matches the observed rate, but losses rose. What could be happening?"** Aggregate calibration can hide segment miscalibration in opposite directions: overpredicting risk in a large low-risk segment and underpredicting it in a smaller high-risk one cancel in aggregate, while decisions in the high-risk segment approve too many risky loans. Compute calibration by segment (product, region, income band, acquisition channel), and recalibrate per segment or add segment features. Monitor calibration by segment with confidence intervals going forward.

**Q3 (alert design). "Your team receives 200 drift alerts per week and ignores them. Redesign the alerting."** Page only on symptoms tied to objectives: SLO burn rates, prediction-distribution shifts beyond tuned effect sizes, fallback-rate spikes, calibration ratio outside bounds for major segments. Route feature drift to a daily digest ranked by importance-weighted effect size. Use seasonal baselines and change-point methods instead of fixed thresholds. Group alerts sharing a root cause (a pipeline delay affecting many features produces one alert with the list). Require runbooks for every page, and review each week which alerts led to action, deleting those that never do.

**Q4 (experiment integrity). "An A/B test shows +2% revenue, but the treatment arm has 1% more users than control despite a 50/50 design. Can you trust it?"** No, not until the mismatch is explained. With millions of users, a 1% imbalance is far beyond chance (a chi-square test gives a tiny p-value), so assignment or logging is broken: perhaps the treatment crashed less often for some clients, a redirect dropped users in one arm, or bot filtering differed. The users missing from one arm are not random, so the comparison is biased in an unknown direction. Find and fix the cause, then rerun.

**Q5 (alert design). "Design the paging rules for a ranking service with a 99.9% availability SLO. The on-call team complains of noise and also missed a slow regression last month."** Page on error-budget burn rate, not on raw thresholds. Choose what share of the 30-day budget justifies waking someone, and over what window: 2% in one hour gives a burn-rate threshold of 14.4, 5% in six hours gives 6. Require each long-window condition to hold over a short window too (5 and 30 minutes), so alerts stop soon after recovery. An incident with burn rate $b$ is then detected after about $w\thinspace b^\ast/b$, so severe outages page in minutes and the slow regression that was missed (burn rate between 1 and 6) is caught by a ticket rule on a burn rate above 1 over three days. For the noise, measure the false-page rate per rule from history; for the quality signals that are not SLOs (feature drift, prediction shift), route them to tickets and control the false-discovery rate across them rather than paging per metric.

**Q6 (label-free monitoring). "Our fraud labels arrive after 60 days. How do you know the model still works today?"** With unlabelled estimates whose assumptions you state and test. If the shift is mostly in who transacts (covariate shift with an unchanged relationship), a calibrated model's mean confidence estimates its accuracy and its mean score estimates the fraud rate. If the shift is mostly in the base rate (label shift), black-box shift estimation from the model's prediction rates and its source confusion matrix estimates the new rate, and calibration should be adjusted accordingly. Neither can see concept shift, when fraudsters change what fraud looks like: the inputs and scores can look normal while precision collapses. So add early labels: chargeback proxies within days, manual review of a random sample of approved transactions, and exploration that approves a small random share of borderline declines, all at known sampling rates so that their estimates can be reweighted (Chapter 72).

## Exercises

**Exercise 77.1.** An SLO allows 0.5% failed requests over 28 days. The current failure rate is 2%. What is the burn rate, and how long until the budget is gone?

*Solution.* Burn rate $0.02/0.005=4$; the budget lasts $28/4=7$ days.

**Exercise 77.2.** CTR rose from 8% to 9%, post-click conversion fell from 6% to 5%, and AOV rose from €60 to €62. Did revenue per impression rise?

*Solution.* Before: $0.08\times0.06\times60=0.288$ EUR. After: $0.09\times0.05\times62=0.279$ EUR. It fell by about 3%.

**Exercise 77.3.** Why might a model canary dataset's predictions change when no model was released?

*Solution.* A change in preprocessing or tokenization libraries, feature computation (for features computed at serving time), runtime or kernels (numerical differences, quantization fallbacks), hardware, configuration (thresholds, calibration maps), or a bundle mismatch in some replicas.

**Exercise 77.4.** A cohort of 400 users shows a 12% drop in conversion from a baseline of 5%. Is this alarming?

*Solution.* The expected number of conversions is $np=20$, with a binomial standard deviation of $\sqrt{np(1-p)}\approx4.4$, so a drop to about 17.6 conversions is about half a standard deviation: noise. Small cohorts need longer windows or pooling before conclusions.

**Exercise 77.5.** Design three canaries for a retrieval-augmented assistant.

*Solution.* A fixed set of questions with known answers and known source documents, checked for answer correctness and citation of the right documents; an end-to-end synthetic request through the full path with a document inserted at a known time, checking that it becomes retrievable within the freshness SLO; and a permission canary, a document restricted to one test user, verifying that other test users cannot retrieve it.

**Exercise 77.6.** An SLO allows 0.5% bad requests over 28 days. What burn-rate threshold pages when 5% of the budget is spent in 4 hours, and how long does an incident with 10% errors take to trigger it?

*Solution.* $b=0.05\times672/4=8.4$. The incident burns at $0.10/0.005=20$, so it crosses the four-hour average threshold after about $4\times8.4/20\approx1.7$ hours.

**Exercise 77.7.** A judge with sensitivity 0.9 and specificity 0.97 flags 8% of answers. What is the corrected rate?

*Solution.* $(0.08+0.97-1)/(0.9+0.97-1)=0.05/0.87\approx0.057$.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "Monitoring, Reliability, and Production Failure Analysis" contained 40 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Start with SLIs, SLOs, and business objectives.** Before deciding what to monitor, define what “healthy” means. An SLI is a measured quantity: p99 latency, availability, retrieval recall proxy, error rate.
An SLO is the target: p99<150ms, availability>99.95%.
The SLA is an external commitment, often stricter operationally because violations may have contractual consequences. For ML systems, you need both systems SLOs and model/product objectives. A recommender can be perfectly available while recommending terrible products.

**Four classes of production signals.** A useful decomposition is:

**system health**

**data health**

**model behavior**

**business outcomes.**

System health answers: Is inference infrastructure functioning? Data health answers: Are model inputs semantically valid? Model behavior answers: Are predictions behaving as expected? Business outcomes answer: Is the system actually creating value? Monitoring only one layer is insufficient.

**Mean latency is dangerous.** Suppose 99% of requests take: 50ms but: 1% take: 5s. Mean: $0.99(50)+0.01(5000) \approx99.5\mathrm{ms}$. The average looks acceptable. But one in one hundred users experiences five seconds. This is why: p95,p99,p99.9 matter. Tail latency often determines perceived reliability.

**Tail amplification through dependency fanout.** Suppose a request contacts: 20 services in parallel. Each dependency has 1% chance of being slow. Probability at least one is slow: $`1-0.99^{20} \approx18.2\%`$. A small per-service tail becomes a large end-to-end tail. This is why feature-service fanout and microservice proliferation can destroy latency.

**Queueing is often the hidden bottleneck.** Observed latency:

```math
T_{\text{request}} = T_{\text{queue}} + T_{\text{compute}} + T_{\text{network}}
```

When utilization approaches saturation: $T_{\text{queue}}$ can explode even if compute time is unchanged. Therefore if p99 rises, first determine whether requests became slower to execute or simply waited longer before execution. These require different fixes.

**OOV rate.** For categorical vocabulary:

```math
\mathrm{OOV} = \frac{ \text{no. } \mathrm{unknown}~\mathrm{category}~\mathrm{values} }{ \text{no. } \mathrm{observations} }
```

If OOV grows from $`1\%\rightarrow20\%`$, the model may degrade even while infrastructure remains healthy. New product categories, locales, or identifiers can cause this.

**Survival/censoring issue.** A user with no purchase after one hour is not necessarily negative if attribution window is seven days. Calling them negative creates bias. Production monitoring should compare cohorts with consistent label maturity.

**Business metrics close the loop.** Ultimately monitor outcomes such as: revenue, retention, successful task completion, fraud loss, support resolution. Model-quality metrics are intermediate. AUC can improve while revenue falls. That is not contradictory. The model may optimize wrong objective.

**LLM production quality is hard because labels are sparse.** For open-ended generations, immediate correctness labels often do not exist. Therefore combine signals: user feedback, regeneration, conversation abandonment, human escalations, tool failures, judge-model scores, sampled human review. Each is noisy. No single proxy is sufficient.

**False alerts create monitoring fatigue.** If every small drift pages an engineer, alerts get ignored. Separate: dashboard metrics, warning alerts, paging alerts. Page only when immediate action is required. An alert should answer: What should the on-call engineer do?

**Canary cohort selection.** Random canary is good statistically. But high-risk users may be excluded initially. Could start with internal traffic or low-risk region. Be careful: nonrepresentative canary can miss distribution-specific regressions. Eventually test representative cohort before full rollout.

**Drift-triggered retraining versus recalibration.** If ranking still good but probabilities drift, full retraining may be unnecessary. Recalibrate: Platt scaling, isotonic regression, temperature scaling. Always diagnose what changed before expensive retrain.

**CTR increased but revenue fell — first-principles diagnosis.** Suppose recommendation launch yields $\mathrm{CTR}\uparrow$ but: $\mathrm{Revenue}\downarrow$. This is not inherently contradictory. CTR is a proxy. Revenue depends on:

```math
P(\mathrm{click}) \times P(\mathrm{purchase}|\mathrm{click}) \times \mathrm{value}
```

For item i:

```math
E[\mathrm{Revenue}_i] = P(\mathrm{click}_i) P(\mathrm{purchase}_i|\mathrm{click}_i) E[\mathrm{value}_i|\mathrm{purchase}]
```

Model may have optimized clickable but low-value items.

**Offline eval unchanged, LLM CSAT drops 15%.** This is a classic production-only regression. The immediate inference is not: “Benchmark is wrong.” You need determine what changed between offline evaluation and actual production. Think in four categories: distribution, system configuration, dependencies, measurement.

**CSAT measurement bug.** Before making model changes, validate: rating UI, event logging, denominator. A product telemetry change can create apparent 15% drop. Observability itself can fail. Always include measurement integrity in diagnosis.

**Strong diagnostic sequence for CSAT drop.** I would first verify experiment/logging integrity and deployed config. Then segment the drop by request type, language, conversation length, RAG/tool usage, and latency. I would compare production input/output distributions with the offline suite. Finally, sample low-CSAT sessions for human root-cause labeling. That gives actionable attribution rather than guessing.

**100B serving p99 spikes while average GPU utilization normal.** This is another key interview question. Average GPU utilization being normal does not rule out serious serving issues. p99 is about tails. Start by decomposing: TTFT and TPOT. Are spikes before first token or during generation? This immediately narrows causes.

**If TTFT spikes but TPOT remains stable.** Likely: queueing, long prefill, scheduler, cold cache, tokenization, request routing. Check: queue wait, prompt-length distribution, prefill batch size, prefix-cache hit rate. Maybe a burst of 128K prompts entered fleet. Average GPU utilization can remain normal.

**KV cache fragmentation/pressure.** Paged cache reduces fragmentation but not all pressure. High occupancy can trigger: preemption, recompute, reduced batch packing. Monitor: KV utilization, allocation failures, page churn, preemption count. Average GPU utilization may look healthy while p99 suffers from cache contention.

**Connection/network front-end issue.** Streaming connections may encounter packet loss or proxy buffering. GPU generates tokens normally. User receives them late. Server-side TPOT metric may look healthy while client-visible TPOT degrades. Monitor at multiple layers. Client latency is what user experiences.

**Correct diagnosis framework for LLM p99.** Classify tail into:

```math
\mathrm{queue}, \mathrm{prefill}, \mathrm{decode}, \mathrm{communication}, \mathrm{KV}/\mathrm{memory}, \mathrm{CPU}/\mathrm{network}
```

Then stratify by: request length, replica, hardware, model version. This is much stronger than “add more GPUs.”

**Availability is conditional on dependency graph.** Suppose model service availability: 99.99%. Feature service: 99.9%. If every request requires both independently:

```math
A_{\text{end}} \approx 0.9999\times0.999 \approx99.89\text{ percent}
```

System availability is lower than strongest component. Fallbacks improve effective availability.

**Reliability through redundancy.** Multiple serving replicas. Load balancer removes unhealthy instances. For inference, replicas provide live failover. For training, checkpoint/restart is more economical. We discussed this distinction in Step 14.

**Warmup before readiness.** Run representative dummy inference. Initialize kernels. Allocate memory. Then mark ready. Otherwise first real customers pay cold-start penalty. This matters especially for large models.

**Chaos engineering.** Intentionally fail: feature service, retrieval index, GPU worker, network link. Observe whether system follows intended fallback. Reliability architecture untested under failure is speculative. Chaos tests can be staged safely.

**ML-specific chaos.** Return stale features. Corrupt one categorical field. Serve wrong index version. Delay labels. These are silent ML failures that ordinary infrastructure chaos tests may miss. Test semantic failure modes.

**Feature attribution caveat.** SHAP/importance can help diagnose. But attribution is not causal explanation. Correlated features can shift attribution arbitrarily. Use primarily for debugging, not definitive causal claims.

**Five-whys carefully.** Repeated “why” can reveal deeper causes. But complex systems often have multiple contributing factors rather than one linear root cause. Use causal graph thinking. For example: feature bug + insufficient validation + no canary + weak alerting. All contributed.

**Data drift by subgroup.** Overall distribution may remain stable while one region shifts. Monitor high-risk features by cohort. This is especially important for multilingual models and international products.

**LLM token-length monitoring.** Track: input tokens, output tokens, context truncation. A prompt update can double output length. Consequences: cost, TPOT, queueing, user satisfaction. Token distributions are core production metrics.

**Carbon/energy can matter.** At large scale, energy per token/request may be monitored. Especially for edge robotics and huge inference fleets. Efficiency is an engineering objective beyond cloud bill.

**Strong answer to “Should drift automatically trigger retraining?”.** No. Because drift can be benign or seasonal. First establish whether important model or business metrics degraded. Sometimes recalibration or threshold change is enough. Automatic retraining should still pass data/evaluation/canary gates.

**Strong answer to “How do you monitor LLM hallucinations in production?”.** “There is no perfect online hallucination metric. I would use task-specific proxies—grounding and citation checks for RAG, deterministic verification for tools/code/math, sampled judge-model scoring, user corrections, and periodic human audits. I would monitor trends and stratify by request type rather than trust one universal hallucination classifier.” Precisely the right answer.

**Strong answer to “A feature service is down—what happens?”.** “The serving path should have a defined degradation hierarchy: cached feature if still within semantic freshness bound, otherwise explicit default/missing indicator and perhaps a fallback model trained to tolerate missing features, then nonpersonalized fallback if critical data is unavailable. I would not synchronously fan out to underlying databases under load because that can turn one outage into several.” This demonstrates reliability maturity.

**Strong answer to “How do you debug a 15% production quality drop?”.** A disciplined ordering is: verify measurement, verify deployed configuration, check recent changes, check system health, check data health, segment affected traffic, sample failures, compare against control. Do not jump directly to retraining. Production debugging begins with falsifying simple operational explanations.

**Strong answer to “Average GPU utilization is normal, but p99 is bad.”.** “That is not contradictory because average utilization hides tail and per-replica imbalance. I would decompose p99 into queue, prefill, and decode, then stratify by prompt length and replica. I would inspect long-context requests, KV occupancy, per-replica queue depth, collective p99, cache-hit rate, and straggler devices. A small subset of long requests or one degraded TP group can hurt p99 without moving fleet-average utilization materially.” This is exactly the kind of answer expected.

**Strong answer to “CTR up, revenue down.”.** “I would treat it as an objective/funnel problem until proven otherwise. I would decompose revenue per impression into CTR × post-click conversion × order value, verify experiment integrity and label maturity, then inspect whether the ranker shifted exposure toward lower-value or lower-converting inventory. CTR is a proxy, so an improvement can absolutely reduce revenue.” Again, concise and correct.

**Strong answer to “Offline eval unchanged, CSAT down.”.** “I would first verify that production is actually running the evaluated configuration—same weights, prompt, decoding, quantization, tools, and retrieval index. Then I would segment the CSAT drop by traffic type, conversation length, RAG/tool usage, language, and latency. If offline still looks healthy, I would compare the production request distribution against the eval set and manually label low-CSAT examples. That separates distribution mismatch, dependency failure, and measurement problems from model regression.” That is a strong senior-level debugging answer.

**A production ML incident checklist.** For every incident, mentally walk through:

**Did traffic change?**

**Did data change?**

**Did the model/config change?**

**Did dependencies change?**

**Did measurement change?**

This simple decomposition is surprisingly powerful.

**The key equations to remember.** End-to-end latency:

```math
T = T_{\text{queue}} + T_{\text{compute}} + T_{\text{network/dependencies}}
```

Little's Law:

```math
L=\lambda W
```

Feature age:

```math
A_f=t_{\text{request}}-t_{\text{feature}}
```

Covariate drift:

```math
P_{\text{train}}(X) \neq P_{\text{prod}}(X)
```

Concept drift:

```math
P_{\text{train}}(Y|X) \neq P_{\text{prod}}(Y|X)
```

Revenue decomposition:

```math
E[R/\mathrm{impression}] = P(\mathrm{click}) P(\mathrm{purchase}|\mathrm{click}) E[\mathrm{value}|\mathrm{purchase}]
```

These equations are simple, but they organize a large amount of production reasoning.

## Fundamentals and follow-up

### Monitoring and denominator shifts

**Fundamentals.** Alerts rise from 10 to 20 while requests double from 1,000 to 2,000. What changed in the alert rate?

**Follow-up.** Overall error is flat, yet a small customer segment reports a regression. How do you investigate without hiding it in an average?

### Worked solutions

**Fundamentals.** Both rates are 1%. The alert count doubled with the request count.

**Follow-up.** Compare same-segment error rates, volume and outcome definitions before and after the change. Examine routing and version exposure and compare with unaffected segments. Report both the segment's uncertainty and its contribution to total errors. A small population can show a large rate change with little movement in the global mean.

## Further reading

Betsy Beyer et al., *The Site Reliability Workbook* (O'Reilly, 2018, free online), develops burn-rate alerting. Eric Breck et al., "The ML test score" (2017), and D. Sculley et al., "Hidden technical debt in machine learning systems" (2015), discuss monitoring and feedback loops. Shreya Shankar et al., "Operationalizing machine learning: an interview study" (2022), reports how practitioners monitor models. Joaquin Quiñonero-Candela et al., *Dataset Shift in Machine Learning* (MIT Press, 2009), and Stephan Rabanser, Stephan Günnemann and Zachary Lipton, "Failing loudly: an empirical study of methods for detecting dataset shift" (NeurIPS 2019), cover drift detection. E. S. Page, "Continuous inspection schemes" (Biometrika, 1954), introduced CUSUM. Aleksander Fabijan et al., "Diagnosing sample ratio mismatch in online controlled experiments" (KDD 2019), covers SRM. Chapter 57 develops distribution shift, and Chapter 96 experiment design. For the theory added in this edition: E. S. Page, "Continuous inspection schemes" (Biometrika, 1954); Gary Lorden (Annals of Mathematical Statistics, 1971) and George Moustakides (Annals of Statistics, 1986) on the optimality of CUSUM; David Siegmund, *Sequential Analysis* (1985); Yoav Benjamini and Yosef Hochberg (JRSS B, 1995); Zachary Lipton, Yu-Xiang Wang and Alexander Smola ([arXiv:1802.03916](https://arxiv.org/abs/1802.03916)); Stephan Rabanser, Stephan Günnemann and Zachary Lipton ([arXiv:1810.11953](https://arxiv.org/abs/1810.11953)); Saurabh Garg et al. ([arXiv:2201.04234](https://arxiv.org/abs/2201.04234)); Xiaoyu Chu et al. ([arXiv:2501.12469](https://arxiv.org/abs/2501.12469)); James Reason, *Human Error* (1990); Richard Cook, "How complex systems fail" (1998); and Nancy Leveson, *Engineering a Safer World* (2011).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D06: Production ML engineering: technical debt and readiness](source:D06).
