# Data architecture, logging, and training-data construction

A shopper sees the same product on Monday and Wednesday, then buys it on Thursday. The order event arrives on Saturday. Which impression gets credit, and when can either impression be labelled? The answer depends on the product's attribution rule and on which events the training pipeline can see at a given cutoff.

Start by defining one training row. Then follow it from the decision log through the feature lookup and the outcome window. If the source sends an event twice or a purchase arrives a day late, you should be able to say exactly which row changes and which dataset version contains the change.

## Start from the data-generating process

Before using a dataset, ask how each row came to exist. In a recommendation system, an impression exists because a request arrived, retrieval returned the item, the ranker scored it high enough, the re-ranker kept it, and the client rendered it. A click exists only for impressions that were rendered and examined. A purchase can arrive through several routes, including a later visit without a tracked click. The label definition determines which purchases are attributed back to impressions. In a fraud system, a transaction's label exists only if it was approved (declined transactions never produce chargebacks) and only after the chargeback window. In a moderation system, a label exists for content that a classifier or user flagged and a reviewer examined. Every step of this process is a filter, and most filters were chosen by an earlier version of the system.

Writing the process down explicitly, as a chain of conditional probabilities, clarifies what a model trained on the data estimates. A click-through model trained on logged impressions estimates

```math
P(\text{click}\mid x,\ \text{shown at position } k \text{ by policy } \pi_{\text{old}}),
```

not the user's preference for the item in the abstract. A fraud model trained on approved transactions estimates fraud risk among transactions the old policy approved, which may differ sharply from risk among those it declined. Four questions catch most problems: how is each event generated, and what did the old system influence (collection); exactly what does the label mean, and when is it final (semantics); could any input contain information from after the prediction time (temporal correctness); and does the training population match the population the model will serve (representativeness)?

## Logging architecture

Training data for decision systems should be built from **decision logs**: a record, written at serving time, of each decision the system made and the context in which it made it. For a ranking request, the record includes a unique request identifier, the timestamp, the user or session identifier, the context (device, locale, query, surface), the candidates considered with their retrieval sources, the scores and the model and feature versions that produced them, the final slate with positions, and, if the policy was stochastic, the probability with which each item was chosen. Outcomes (clicks, purchases, dwell, hides) are logged separately as events carrying the request identifier, so that they can be joined back to the decision. Logging what the model saw at decision time, including feature values, is the most reliable protection against training–serving skew (Chapter 73), because the training example then contains exactly the inputs that serving used.

Several properties make logs usable. **Unique event identifiers**, assigned once at the source, allow pipelines to deduplicate the duplicates that at-least-once delivery produces (Chapter 70). **Event time** (when the event happened) is recorded alongside **ingestion time** (when the pipeline received it); joins and windows use event time, and the difference measures lateness. **Late events** are expected: mobile clients batch events while offline and send them hours later, so pipelines must define how long they wait and how they treat events that arrive after a dataset is materialized. **Schemas** are explicit and versioned (Protocol Buffers, Avro, or table schemas with a registry), and changes are compatible: fields are added as optional, never repurposed, and units are part of the field's name or type. **Validation at ingestion** checks types, ranges, required fields and volume against expectations, and quarantines bad records instead of letting them flow into training. **Lineage** records which raw sources, code versions and parameters produced each derived table and model, so that when a source is found to be corrupted, every affected dataset and model can be identified.

## Constructing labels

A label is a function of events after the prediction time. If $t$ is the prediction time and $\Delta$ the outcome window,

```math
y_t = h\big(\lbrace e_\tau : t< \tau\le t+\Delta\rbrace\big),
```

for example "purchase within seven days of the impression". The window is a design choice with consequences: a short window gives fresh labels and misses slow conversions; a long window captures them and delays training.

**Explicit and implicit feedback.** Explicit feedback (ratings, thumbs, reports) states preference directly but is sparse and given by a self-selected minority. Implicit feedback (clicks, watch time, purchases, skips, dwell) is abundant and ambiguous. A non-click is not a dislike: the item may not have been examined (it was below the fold, shown for 100 ms, or the user was distracted). A click is not a like: titles can mislead. Dwell time depends on content length. Robust labels often combine signals, for example a click followed by at least 30 seconds of dwell, or a purchase not returned within the return window.

**Multiple outcomes.** Most products care about several outcomes with very different frequencies. Clicks might occur on 5% of impressions and purchases on 0.5%. Purchases are closer to the objective, but ten times sparser and delayed by hours or days; clicks are dense but noisy. Neither label is better in general. A common solution is multi-task learning: predict $P(\text{click})$ and $P(\text{purchase}\mid\text{click})$ with shared representations (or several engagement types), and combine them in the value function (Chapter 78). The dense task regularizes the representation, and the sparse task points it at the objective. When predicting a conditional quantity, the training population must match the condition: a model of $P(\text{purchase}\mid\text{click})$ trained on clicked impressions only cannot be applied to unclicked ones without care, a selection problem that the entire-space multi-task model (ESMM) addresses by training $P(\text{click})$ and $P(\text{click and purchase})$ over all impressions and deriving the conditional as their ratio.

## Delayed and censored labels

If the outcome window is seven days, an impression from yesterday whose purchase has not yet happened is not a negative; it may convert on day four. Training on immature examples as if their labels were final biases the model toward predicting too few conversions, and the bias is strongest for the newest data, which the model most needs for freshness. Three approaches are common.

**Maturity windows.** For a seven-day outcome, wait at least seven days and allow for the time events take to reach the pipeline. A completeness signal or an explicit late-event policy tells you when to finalize labels. This costs freshness when the distribution changes quickly.

**Modelling the delay.** Chapelle (2014) models conversion and delay jointly. Let $p(x)=P(C=1\mid x)$ be the probability of eventual conversion and let the delay $D$ given conversion follow an exponential distribution with rate $\lambda(x)$. An example observed $e$ time units after the impression has observed label $Y=1$ if it converted with delay $d\le e$ and $Y=0$ otherwise. The likelihood of the observations is

```math
P(Y=1, D=d\mid x) = p(x)\thinspace\lambda(x)e^{-\lambda(x)d},\qquad
P(Y=0\mid x, e) = 1-p(x)+p(x)e^{-\lambda(x)e},
```

where the second term says that an unconverted example either will never convert or will convert after the elapsed time. Maximizing this likelihood over both models uses fresh examples without treating them as negatives. The laboratory shows that naively labelling immature examples as negative underestimates the conversion rate, while maximum likelihood under the delay model recovers it.

**Importance weighting.** Other approaches ingest an example immediately as a negative and again as a positive when it converts, and reweight the losses to correct the resulting bias (Ktena et al., 2019). They keep the training stream simple at the cost of more variance.

### Rebuild a purchase label from two snapshots

Make one training row for every time the page shows a product to a shopper. A purchase can credit at most one such impression. Choose the most recent impression for the same shopper and product, provided it happened strictly before the purchase and within the previous seven days. Use all known impressions to decide which one gets credit. An impression can receive credit even if its own observation window is still open. Wait until seven days plus a two-day ingestion allowance have passed before writing its training label.

Count days from the first impression. The shopper saw the product on days 0 and 4, bought it on day 6, and the order reached the pipeline on day 8. The same order arrived twice with one event ID. The day-9 snapshot can write a label for day 0 because its seven-day window and two-day allowance have ended. Its label is 0. The order belongs to day 4, which cannot emit a training row yet. On day 13, day 4 can emit its label of 1. If we discarded day 4 before assigning credit, the day-9 build would wrongly give the order to day 0.

```python
def attributed_labels(impressions, purchases, cutoff):
    # One shopper and product. IDs are unique, except for exact order replays.
    credited = set()
    for _, bought_at, arrived_at in set(purchases):
        if arrived_at > cutoff:
            continue
        eligible = [(shown_at, impression_id)
                    for impression_id, shown_at in impressions
                    if shown_at < bought_at <= shown_at + 7]
        if eligible:
            _, impression_id = max(eligible)
            credited.add(impression_id)
    return {impression_id: int(impression_id in credited)
            for impression_id, shown_at in impressions
            if shown_at + 7 + 2 <= cutoff}

impressions = [("early", 0), ("later", 4)]
purchase = ("order17", 6, 8)
assert attributed_labels(impressions, [purchase, purchase], 9) == {"early": 0}
assert attributed_labels(impressions, [purchase, purchase], 13) == {"early": 0, "later": 1}

# A purchase at the outcome deadline counts. One after it does not.
single = [("only", 4)]
assert attributed_labels(single, [("order18", 11, 13)], 13) == {"only": 1}
assert attributed_labels(single, [("order18", 12, 12)], 13) == {"only": 0}
assert attributed_labels(single, [("order18", 11, 14)], 13) == {"only": 0}
assert attributed_labels(single, [("order18", 11, 14)], 14) == {"only": 1}
```

The example assumes the impression history is complete at each cutoff and uses the impression ID to break same-time ties. It models order redelivery as an exact duplicate. If two records share an ID but have different facts, define which revision takes precedence and keep conflicts visible. The final two assertions show a purchase that occurred in the window but reached the pipeline after the ingestion allowance. A later dataset can correct the label if it uses a new immutable snapshot. The day-13 snapshot should still reproduce exactly as it was built. If the product requires strictly final labels, use a completeness guarantee from the source or route late events to an explicit reconciliation process. [Apache Beam programming guide on watermarks and late data](https://beam.apache.org/documentation/programming-guide/#watermarks-and-late-data)

### The bias of immature labels and the choice of a maturity window

The size of the problem follows from one line. Let $p$ be an example's eventual conversion probability and $F$ the distribution function of the delay between the decision and the conversion. An example observed $e$ time units after its decision shows a positive label with probability

```math
\mathbb E[\hat y]=p\thinspace F(e),
```

so labelling it negative when nothing has arrived yet biases it by $-p\thinspace\big(1-F(e)\big)$. The bias is largest for the newest examples, exactly where a model wants fresh data. The two classical remedies trade bias of different kinds. A **maturity window** $w$ uses only examples at least $w$ old: the censoring bias shrinks to $-p\thinspace(1-F(w))$, but the data now describe the world $w$ days ago, a **staleness bias** that grows with the drift rate times $w$. The total error is U-shaped in $w$, and the best window balances the tail of the delay distribution against the drift. A **censoring correction** uses all recent examples and divides by the probability that a conversion would already have been seen: with the delay distribution known (or estimated from mature data), $\hat p=\sum_iy_i\big/\sum_iF(e_i)$ is a ratio estimator of the rate that removes most of the censoring bias at the cost of variance from the youngest examples, whose $F(e_i)$ is small. The Chapelle model above does the same inside a classifier, learning $p(x)$ and the delay distribution jointly; Horvitz–Thompson weighting of each observed positive by $1/F(e_i)$ is the unbiased but noisier alternative. The correction assumes that the delay is independent of the outcome's other determinants given the features, which fails if, for example, high-value purchases take longer to decide.

The laboratory estimates the conversion rate of the last seven days of impressions (target 0.06920) when the rate rises by 2% a day and delays are exponential with a three-day mean, over 100 replications of 20,000 impressions a day. Treating immature examples as negatives gives a bias of $-0.02713$, about 40% of the rate. Maturity windows of 3, 7 and 14 days give biases of $-0.01210$, $-0.00798$ and $-0.01141$: the window first removes censoring and then adds staleness, with the best of the four at seven days. The censoring-corrected estimate on the most recent week has a bias of $-0.00057$ and a root-mean-square error of $0.00109$, seven times smaller than the best window; its small remaining bias arises because the ratio estimator gives older examples, which have lower rates under the upward drift, more weight.

```python
import numpy as np, math
# Estimating the conversion rate of the last 7 days of impressions when conversions arrive with an
# exponential delay (mean 3 days) and the rate drifts upward by 2% (relative) per day.
dl_rng = np.random.default_rng(7201)
dl_T, dl_per_day, dl_mean_delay = 40, 20_000, 3.0
def dl_p(day): return 0.04 * (1 + 0.02 * day)
def dl_once(w):
    days = np.arange(dl_T)
    est = {}
    target = dl_p(np.arange(dl_T - 7, dl_T) + 0.5).mean()
    pool = lambda lo, hi: np.concatenate([d + dl_rng.random(dl_per_day) for d in range(lo, hi)])
    # mature window: impressions from [T-w-7, T-w), labels observed by now treated as final
    t = pool(dl_T - w - 7, dl_T - w); conv = dl_rng.random(t.size) < dl_p(t)
    seen = conv & (t + dl_rng.exponential(dl_mean_delay, t.size) <= dl_T)
    est['mature'] = seen.mean()
    # most recent 7 days: naive (immature labels as negatives) and censoring-corrected
    t = pool(dl_T - 7, dl_T); conv = dl_rng.random(t.size) < dl_p(t)
    seen = conv & (t + dl_rng.exponential(dl_mean_delay, t.size) <= dl_T)
    F = -np.expm1(-(dl_T - t) / dl_mean_delay)           # P(delay <= elapsed time)
    est['naive'] = seen.mean(); est['corrected'] = seen.sum() / F.sum()
    return est, target
print(f"target: mean conversion rate of the last 7 days = {dl_once(0)[1]:.5f}")
for w in [0, 3, 7, 14]:
    runs = [dl_once(w) for _ in range(100)]
    e = np.array([r[0]['mature'] for r in runs]); tgt = runs[0][1]
    print(f"mature window w={w:2d} days: bias {e.mean() - tgt:+.5f}, rmse {np.sqrt(((e - tgt) ** 2).mean()):.5f}")
runs = [dl_once(0) for _ in range(100)]
for k in ['naive', 'corrected']:
    e = np.array([r[0][k] for r in runs]); tgt = runs[0][1]
    print(f"last 7 days, {k:9s}: bias {e.mean() - tgt:+.5f}, rmse {np.sqrt(((e - tgt) ** 2).mean()):.5f}")
```

**Censoring by the system.** A different problem arises when the system's own decision prevents the label from ever being observed. Declined transactions never reveal fraud; loans not granted never reveal default; items out of stock never reveal demand (observed sales are censored demand). These are **selective labels**. They cannot be fixed by waiting. They require exploration (approving a small random fraction of borderline cases, at a known cost), outcome proxies (the declined customer's later behaviour), or explicit censored models (Chapter 84 for demand). Evaluation is also affected: a new model that would approve transactions the old one declined cannot be evaluated on them, because their outcomes are unknown.

### What can be learned from selectively labelled data

Selective labels are a missing-data problem, and missing-data theory says precisely what is identified. Let $D=1$ if the outcome $Y\in\lbrace0,1\rbrace$ is observed (the transaction was approved) and suppose we want $\mathbb E[Y]$, the fraud rate a more permissive policy would face. Decompose

```math
\mathbb E[Y]=\mathbb E[Y\mid D=1]\thinspace P(D=1)+\mathbb E[Y\mid D=0]\thinspace P(D=0).
```

Everything is observed except $\mathbb E[Y\mid D=0]$. **Without assumptions**, it can be anything in $[0,1]$, which gives the bounds of Manski (1989): $\mathbb E[Y]$ lies in an interval of width $P(D=0)$, the share of cases with no outcome. Three assumptions narrow the interval, and each corresponds to a design decision. **Missing at random given logged features**: if the decision depended only on features $x$ that are logged, then $Y$ is independent of $D$ given $x$ and $\mathbb E[Y\mid x]$ can be learned where $P(D=1\mid x)>0$. This **positivity** condition is the catch: a deterministic threshold policy never approves above its threshold, so the risk there can only be extrapolated from a functional form fitted elsewhere. **Exploration with known propensities**: if the policy approves each would-be decline with probability $\epsilon$ and logs it, positivity holds everywhere and the inverse-propensity estimate $\frac1n\sum_iD_iY_i/P(D_i=1\mid x_i)$ is unbiased, with variance growing like $1/\epsilon$ in the region that was formerly declined; the cost of exploration is the fraud let through, $\epsilon\thinspace P(D=0)$ of transactions. **Proxies or later outcomes**: declined customers' later behaviour, or outcomes from a different channel, can stand in for $Y$ with their own validity assumptions. Lakkaraju et al. (2017) studied the same problem for judicial decisions and proposed evaluating a new policy only on cases where it is stricter than the old one, which is identified without exploration.

The laboratory uses a policy that declines the 11.4% of transactions with the highest observed risk feature, where an unobserved factor also affects fraud. The true fraud rate is 0.0566; the approved-only estimate is 0.0342, and the assumption-free bounds are 0.0303 to 0.1443. With exploration rates of 1%, 5% and 20% of would-be declines, the inverse-propensity estimates average 0.0577, 0.0578 and 0.0574 against true rates of 0.0575 to 0.0576 averaged over the same runs, with standard deviations of 0.0035, 0.0015 and 0.0010, for an exploration cost of 0.11%, 0.57% and 2.3% of all transactions approved against the policy. Here the decision depends only on the logged feature, so the data are missing at random given $x$, and a logistic model fitted on approved data and extrapolated to the declined region still predicts a fraud rate of 0.2501 there against a true 0.2321: missing at random identifies the answer only where the policy has support, and beyond it the result depends on the functional form.

```python
# Selective labels. A deployed fraud policy declines transactions whose score exceeds a threshold, so
# fraud outcomes exist only for approved ones. Goal: the fraud rate over ALL transactions, which a new,
# more permissive policy would face. Exploration approves a random fraction eps of would-be declines.
sl_rng = np.random.default_rng(7202)
def sl_once(eps, n=200_000):
    x = sl_rng.normal(0, 1, n)                                # risk feature seen by the model
    u = sl_rng.normal(0, 1, n)                                # risk the model does not see
    p = 1 / (1 + np.exp(-(-4.0 + 1.5 * x + 1.0 * u)))         # true fraud probability
    y = sl_rng.random(n) < p
    declined = x > 1.2                                        # deployed policy
    explored = declined & (sl_rng.random(n) < eps)
    approved = ~declined | explored
    w = np.where(declined, 1 / max(eps, 1e-12), 1.0)          # inverse propensity of being approved
    naive = y[~declined].mean()
    lo = y[~declined].sum() / n                               # Manski: declined all legitimate ...
    hi = (y[~declined].sum() + declined.sum()) / n            # ... or all fraudulent
    ipw = (w * y * approved).sum() / n if eps > 0 else float('nan')
    return y.mean(), naive, lo, hi, ipw, declined.mean()
truth, naive, lo, hi, _, dec = sl_once(0.0)
print(f"declined share {dec:.3f}; true fraud rate {truth:.4f}; naive (approved only) {naive:.4f}; "
      f"bounds without assumptions [{lo:.4f}, {hi:.4f}]")
for eps in [0.01, 0.05, 0.2]:
    runs = np.array([sl_once(eps) for _ in range(50)]); est = runs[:, 4]
    print(f"exploration eps={eps:4.2f}: IPW estimate mean {est.mean():.4f} (true rate averaged over runs {runs[:, 0].mean():.4f}), "
          f"std {est.std():.4f}; "
          f"cost: {eps * dec:.4f} of all transactions approved despite a decline decision")
# Missing at random given x? Fit the fraud rate as a function of x on approved data and extrapolate.
x = sl_rng.normal(0, 1, 200_000); u = sl_rng.normal(0, 1, 200_000)
y = sl_rng.random(x.size) < 1 / (1 + np.exp(-(-4.0 + 1.5 * x + u)))
m = x <= 1.2
A = np.c_[np.ones(m.sum()), x[m]]; beta = np.zeros(2)
for _ in range(50):                                            # logistic regression by Newton's method
    q = 1 / (1 + np.exp(-A @ beta)); H = A.T @ (A * (q * (1 - q))[:, None])
    beta += np.linalg.solve(H, A.T @ (y[m] - q))
pred = 1 / (1 + np.exp(-(beta[0] + beta[1] * x)))
print(f"model fitted on approved data, extrapolated to declined: predicted fraud rate there {pred[~m].mean():.4f}, "
      f"true {y[~m].mean():.4f}")
```

## Biases introduced by the system's own decisions

**Exposure bias.** Items that were never shown have no outcomes. A model trained on logs learns nothing about them except through generalization from features, and it inherits the old policy's choices of what to show.

**Position bias.** Items shown higher receive more attention regardless of relevance. Under the **examination hypothesis**, a click requires examination and relevance, $P(\text{click}\mid i,k)=\theta_k\thinspace\gamma_i$, where $\theta_k$ is the probability of examining position $k$ and $\gamma_i$ the item's relevance. An item at position 5 with click rate 0.06 and $\theta_5=0.3$ is more relevant than an item at position 1 with click rate 0.1 and $\theta_1=1$. Position propensities are estimated from randomized swaps or interleavings (Chapter 54), and training reweights each clicked example by $1/\theta_k$ (inverse propensity scoring) or includes position as a training feature that is set to a fixed value at serving.

**Selection bias** is the general case: the sample is not representative because inclusion depends on variables related to the outcome. Fraud reviews are performed on transactions flagged by an earlier rule; a model trained on reviewed transactions learns the distribution of suspicious-looking transactions, not of all transactions. **Survivorship bias** is the special case where only surviving units are observed: users who churned leave no further data, so models of long-term engagement trained on active users overstate it.

**Propensities and exploration.** If the serving policy chooses action $a$ with probability $\mu(a\mid x)$ and logs it, an inverse-propensity-weighted estimate of the value of a new policy $\pi$,

```math
\hat V_{\text{IPS}}(\pi)=\frac1n\sum_{i=1}^n\frac{\pi(a_i\mid x_i)}{\mu(a_i\mid x_i)}\thinspace r_i,
```

is unbiased when $\mu(a\mid x)>0$ wherever $\pi(a\mid x)>0$ (Chapter 31). A deterministic policy logs propensities of 0 or 1 and supports no such estimate, which is why production systems reserve a small amount of randomized exploration and log its probabilities. Clipping or self-normalizing the weights reduces variance at the cost of bias (Chapter 96).

## Negative examples and negative sampling

For retrieval and ranking, positives are interactions, and negatives must be chosen. The choice defines what the model learns to discriminate.

**Random negatives** (uniform over the catalogue) are easy: most items are obviously irrelevant, so the model learns coarse distinctions and has trouble ordering plausible candidates. **Hard negatives** are items the current model scores highly but that are not positives, for "wireless gaming mouse", a wired gaming mouse rather than a kitchen chair. They teach fine distinctions, but some hard negatives are actually relevant items the user simply did not choose (false negatives), and training on them penalizes correct behaviour; mining hard negatives from a slightly older model, excluding the very top-scored items, or filtering with a stronger model reduces this. **In-batch negatives** use the other positives in a training batch as negatives for each example, which is computationally free and yields the contrastive loss

```math
\mathcal L_i=-\log\frac{\exp\big(s(u_i,v_i)/\tau\big)}{\sum_j\exp\big(s(u_i,v_j)/\tau\big)},
```

with temperature $\tau$. Because items appear in batches in proportion to their popularity, in-batch negatives over-penalize popular items, which the logQ correction removes by subtracting $\log Q(j)$, the item's sampling probability, from its logit (Chapter 54 derives this). A batch may also contain a duplicate of the positive, or another positive of the same user, which becomes a false negative unless masked. **Impression negatives** (shown but not engaged) are realistic for ranking, since the ranker operates on shown-like candidates, but carry position bias.

The negatives also define the distribution a stage is trained on. A ranker scores the few hundred candidates retrieval returns, so its training negatives should look like retrieved candidates (impressions and retrieved-but-not-shown items), not random catalogue items. A retriever must distinguish relevant items from the whole catalogue, so its negatives should include random and in-batch items. Training each stage on the distribution it sees at serving time is a recurring principle.

## Class imbalance and the calibration correction

Many problems have rare positives: fraud at 0.1%, conversion at 0.5%, a policy violation at 0.01%. Training on all negatives is expensive and redundant, since most negatives carry little gradient signal once the model is reasonable. Two remedies are common, and both change the training prior.

**Negative downsampling.** Keep each negative with probability $w$ and all positives. If $p$ is the true probability of a positive for some input, the model trained on the sampled data estimates

```math
q=\frac{p}{p+w(1-p)},
```

which exceeds $p$. Ranking by $q$ preserves the ordering of $p$, so ranking metrics are unaffected, but anything that consumes probabilities is not. Inverting gives the correction

```math
p=\frac{wq}{1-q+wq},
```

or, equivalently, add $\log w$ to the logit. With $w=0.01$, a model output of $q=0.5$ means $p\approx0.0099$. Chapter 7 derives the same correction from the logistic model. Downsampling also inflates the variance of the corrected estimate in the low-probability region, where few negatives were kept.

**Reweighting and focal loss.** Instead of sampling, the loss can weight classes, which changes the effective prior in the same way. Focal loss, $-(1-p_t)^\gamma\log p_t$ with $p_t$ the predicted probability of the true class, down-weights easy examples and focuses training on hard ones; it was introduced for dense object detection, where background examples vastly outnumber objects. It also distorts calibration and requires recalibration if probabilities matter.

**Oversampling** positives (duplicating them, or synthesizing them with methods such as SMOTE) changes the prior the other way and risks overfitting to duplicated examples. In all cases, if downstream decisions use probabilities, either apply the analytic correction or recalibrate on a held-out sample drawn from the deployment distribution (Chapter 11), and verify calibration by segment.

## Human annotation and weak supervision

When behavioural signals do not define the label (policy violations, relevance judgments, medical findings, preference between two model responses), labels come from people. Annotation is a production system with its own design.

**Guidelines** define the task precisely, with examples of edge cases, and are versioned, because labels produced under different guidelines are different labels. **Agreement** between annotators measures whether the task is well defined. Raw agreement overstates it when one class dominates, so chance-corrected statistics are used. For two annotators, Cohen's kappa is

```math
\kappa=\frac{p_o-p_e}{1-p_e},
```

where $p_o$ is the observed agreement and $p_e$ the agreement expected by chance from each annotator's label frequencies. Low agreement means the labels are noisy or the task is ambiguous; it bounds the measurable accuracy of any model trained or evaluated on them, and it should trigger guideline revision rather than more labels. **Aggregation** combines multiple annotators by majority vote or by models that estimate each annotator's confusion matrix (Dawid and Skene, 1979). **Gold questions**, items with known answers mixed into the stream, monitor annotator quality. **Adjudication** by experts resolves disagreements on important items.

### Aggregating annotators, and correcting rates measured with noisy labels

Majority vote treats every annotator as equally reliable. The **Dawid–Skene model** (1979) estimates each annotator's reliability from the data. Let item $i$ have an unobserved true class $z_i$ with prior $\rho_k=P(z_i=k)$, and let annotator $j$ report label $l$ with probability $\pi_j(k,l)$ when the truth is $k$ (a confusion matrix per annotator). If annotators err independently given the true class, the likelihood of the observed labels $L_{ij}$ is

```math
\prod_i\sum_k\rho_k\prod_j\pi_j(k,L_{ij}),
```

a mixture model that expectation–maximization fits. The E-step computes each item's posterior $q_{ik}\propto\rho_k\prod_j\pi_j(k,L_{ij})$; the M-step sets $\rho_k$ to the mean posterior and $\pi_j(k,l)$ to the posterior-weighted fraction of item labels from annotator $j$ that equal $l$. Reliable annotators then count for more, near-random ones for almost nothing, and systematically inverted ones are flipped. The model needs at least three annotators per item who are better than chance to be identified (otherwise the classes can be swapped), and its independence assumption fails when annotators share a misreading of the guidelines, in which case agreement overstates accuracy.

Two corrections follow from the same confusion-matrix view. A prevalence measured by an annotator (or a classifier, or an LLM judge) with sensitivity $s$ and specificity $c$ is biased: the observed positive rate is $a=s\pi+(1-c)(1-\pi)$, which inverts to the **Rogan–Gladen estimator**

```math
\hat\pi=\frac{a+c-1}{s+c-1},
```

valid when $s+c>1$, with variance inflated by $1/(s+c-1)^2$, and with $s$ and $c$ estimated on a gold set. And a model evaluated against noisy labels has its accuracy distorted: if the labels are wrong with probability $\varepsilon$ independently of the model's errors, a binary model with true accuracy $\alpha$ agrees with them with probability $\alpha(1-\varepsilon)+(1-\alpha)\varepsilon$, so measured accuracy cannot exceed $1-\varepsilon$ and differences between models shrink by the factor $1-2\varepsilon$. Low inter-annotator agreement therefore caps every offline metric computed on those labels, which is why it should trigger guideline work before more labelling.

The laboratory simulates 5,000 items with prevalence 0.2 and five annotators, two of them near random. Majority vote is 92.44% accurate and Dawid–Skene 97.10%; the vote overstates the prevalence (0.2342 against a true 0.1990), while the model estimates 0.1949 and recovers each annotator's sensitivity and specificity within about 0.03. A single annotator with sensitivity 0.80 and specificity 0.85 reports a positive rate of 0.2826; corrected with sensitivity and specificity measured on a 300-item gold set, the Rogan–Gladen estimate is 0.2086.

```python
# Aggregating five annotators on a binary task (prevalence 0.2) with the Dawid-Skene model, fitted by EM.
ds_rng = np.random.default_rng(7203)
ds_n = 5000
ds_truth = ds_rng.random(ds_n) < 0.2
ds_sens = np.array([0.90, 0.85, 0.80, 0.60, 0.55])         # P(says 1 | truth 1)
ds_spec = np.array([0.95, 0.90, 0.85, 0.60, 0.50])         # P(says 0 | truth 0); the last two are near-random
L = np.where(ds_truth[:, None], ds_rng.random((ds_n, 5)) < ds_sens, ds_rng.random((ds_n, 5)) >= ds_spec).astype(float)
def dawid_skene(L, iters=100):
    q = L.mean(axis=1)                                       # start from the vote share
    for _ in range(iters):
        pi = q.mean()
        se = (q[:, None] * L).sum(0) / q.sum()               # M-step: sensitivity and specificity
        sp = ((1 - q)[:, None] * (1 - L)).sum(0) / (1 - q).sum()
        l1 = np.log(pi) + (L * np.log(se) + (1 - L) * np.log(1 - se)).sum(1)       # E-step
        l0 = np.log(1 - pi) + ((1 - L) * np.log(sp) + L * np.log(1 - sp)).sum(1)
        q = 1 / (1 + np.exp(l0 - l1))
    return q, pi, se, sp
q, pi, se, sp = dawid_skene(L)
vote = L.mean(axis=1) > 0.5
print(f"majority vote accuracy {np.mean(vote == ds_truth):.4f}; Dawid-Skene accuracy {np.mean((q > 0.5) == ds_truth):.4f}")
print(f"prevalence: truth {ds_truth.mean():.4f}, vote share {vote.mean():.4f}, Dawid-Skene {pi:.4f}")
print("estimated sensitivity", np.round(se, 3), "specificity", np.round(sp, 3))
# Rogan-Gladen: one annotator labels everything; correct its positive rate with sensitivity and specificity
# measured on a 300-item gold set.
gold = ds_rng.choice(ds_n, 300, replace=False)
a = 2                                                        # annotator with sens 0.80, spec 0.85
se_g = L[gold, a][ds_truth[gold]].mean(); sp_g = 1 - L[gold, a][~ds_truth[gold]].mean()
raw = L[:, a].mean()
print(f"annotator {a}: raw positive rate {raw:.4f}; Rogan-Gladen corrected {(raw + sp_g - 1) / (se_g + sp_g - 1):.4f} "
      f"(gold-set sens {se_g:.3f}, spec {sp_g:.3f}); truth {ds_truth.mean():.4f}")
```

**Gold-standard evaluation sets** are carefully labelled, held-out sets used to evaluate models and to calibrate cheaper labels. Their size follows from the precision needed: estimating a proportion near $p$ to within $\pm m$ at 95% confidence requires about $n=1.96^2p(1-p)/m^2$ items, which is 2,401 for $p=0.5$ and $m=0.02$, and many more for rare classes measured by recall. Rare-class evaluation therefore uses stratified sampling, oversampling likely positives and reweighting estimates by the sampling probabilities.

**Active learning** selects the items whose labels are most valuable, for example those where the model is most uncertain or where models disagree, which reduces labelling cost but biases the labelled set toward hard cases; evaluation sets must therefore be sampled separately and randomly. **Weak supervision** combines many noisy labelling functions (heuristics, keyword rules, distant supervision from knowledge bases, outputs of other models) with a label model that estimates their accuracies and correlations without ground truth, and trains on the resulting probabilistic labels (Snorkel). **Model-generated labels**, from a large language model acting as annotator, are now common for text tasks; they are cheap and consistent but share the model's biases, so they need a human-labelled audit sample and, ideally, disagreement-targeted human review (Chapter 95).

## Leakage

Leakage occurs when training data contains information that will not be available at prediction time, or when evaluation data are not independent of training data. Leaky models look excellent offline and fail in production.

**Temporal leakage** uses future information in features: a product's conversion rate computed over all of history, including days after the impression; a user's "number of chargebacks", computed at training time, for a transaction that preceded them; a seller's current rating for an old order. The rule is that a feature for an example at time $t$ may only use events before $t$:

```math
x_t=g\big(\lbrace e_\tau:\tau< t\rbrace\big),
```

and, more strictly, only events that were *available* to the serving system at $t$, which excludes events that occurred before $t$ but arrived later. Chapter 65 calls these the two clocks of a point-in-time join: event time and availability time.

**Label leakage through aggregates** is a subtle variant: an aggregate feature that includes the example's own label (a user's purchase rate including the current impression's purchase), or labels of examples in the evaluation period. **Point-in-time correct joins** prevent temporal leakage. For each training example with prediction time $t$ and entity $k$, keep feature records for that entity whose event time is at most $t$ and whose availability time is at most $t$. Then apply the same version ordering and tie-breaking rules as the serving system. For example, a store that overwrites by logical event time chooses the largest event time among records available by the prediction. A store keyed by the latest revision must reproduce that revision policy instead. A one-column as-of join suffices only when its key already represents the complete serving-visible history under those rules.

**Practice.** For one product, the price was 10 at event time 8 and reached the feature store at time 9. A revision to 12 has event time 9 and availability time 11. A prediction was served at time 10. Which value belongs in its training row?

**Solution.** Both events occurred before prediction, but only the first was available. Use 10. If an outcome window ends at time 13 and the source has been observed only through time 12, an absent conversion is still unknown. A conversion already recorded at time 12 can establish a positive outcome for an “any conversion by 13” label if records cannot be revoked. For a fixed fully mature training cohort, wait until the window and delivery lag are covered before including either class. Save the source snapshot versions, watermark and join rules so rebuilding the row later cannot quietly use price 12.

**Split leakage.** A random split of time-ordered data lets training see the future relative to some test examples, so offline metrics overstate performance on the actual task, predicting the future. Use temporal splits: train on data before a cut-off, validate and test after it, and, for systems with delayed labels, leave a gap the length of the label window between them. If the model must generalize to new users, items or sellers, also evaluate on entities held out entirely (**entity-level splits**), since a random split lets the model memorize entity identifiers. **Duplicates** across splits (the same document crawled twice, the same transaction retried, near-identical images) inflate test metrics; deduplicate before splitting, using exact hashes and near-duplicate detection (Chapter 71). For foundation models, contamination of evaluation benchmarks by training data is the same problem at web scale (Chapter 95). Cross-validation for temporal systems uses rolling or expanding windows rather than random folds.

## Data quality

Data quality has several dimensions: **completeness** (are all expected records present?), **validity** (do values satisfy types, ranges and formats?), **consistency** (do related fields agree, do counts match across systems?), **timeliness** (is the data fresh?), **uniqueness** (are there duplicates?), and **accuracy** (does the data reflect reality?). Each can be measured and monitored.

**Missing values** need a policy that is the same in training and serving. Missingness is often informative (a new user has no history; a field is missing because a client version does not send it), so a missing-value indicator alongside an imputed value lets the model learn the difference. Imputation statistics (means, medians) are computed on training data and frozen. Tree models handle missing values natively by learning a default direction at each split.

**Outliers** may be errors (a price of $10^9$ USD) or genuine extremes (a whale customer); clipping or log-transforming heavy-tailed features stabilizes training, but outlier removal should not erase the rare cases the system exists to detect, as in fraud.

**Unseen categories** appear at serving time: new products, new countries, new app versions. Categorical features need an out-of-vocabulary bucket, hashing into a fixed number of buckets, or content-derived representations, and the training data should include some examples of the unseen bucket (by masking rare categories) so that the model learns what to do with it.

## Reproducibility, versioning, and backfills

A model is reproducible only if its training data is. **Dataset versioning** records, for each training run, the exact data used: an immutable snapshot (a table-format snapshot identifier with time travel, or a manifest of content-hashed files), the code version of the pipeline that produced it, and its parameters. **Reproducibility is more than random seeds**: it also requires pinned data, pinned feature definitions, pinned dependencies, and recorded hardware and non-deterministic kernels (Chapter 75).

**Backfills** recompute features or labels over historical data, when a new feature is introduced or a bug is fixed. A backfill must compute exactly what the online system would have computed at each historical time, which is often impossible if the online computation depended on state that was never logged (the inventory at that moment, the user's session). This asymmetry is a strong reason to log feature values at serving time. Backfills should run against snapshots of inputs, be idempotent, and be validated by comparing recomputed values with logged online values for a sample.

## Sampling, weighting, and mixing

**Recency weighting** emphasizes recent data when the distribution drifts. An exponential weight with half-life $h$,

```math
w(\Delta t)=e^{-\lambda\Delta t},\qquad\lambda=\frac{\ln2}{h},
```

halves an example's weight every $h$ days. The half-life trades responsiveness against the variance of training on less effective data, and is tuned on temporally held-out data.

**Replay windows.** Training only on recent data risks forgetting rare but important patterns (seasonal behaviour, rare fraud types) and amplifying feedback loops. Mixing a sample of older data, or keeping a fixed set of anchor examples, retains them.

**Balancing sources and populations.** When data comes from several sources (countries, products, platforms) of very different sizes, training on the natural mixture lets the largest source dominate. Sampling each source with probability proportional to $n_s^\alpha$ for some $\alpha<1$ (temperature sampling, used for multilingual training) upweights small sources; per-source evaluation shows whether this helps or hurts each. Geographic and demographic coverage should be measured explicitly, because a model can be accurate on average and poor for underrepresented groups (Chapter 59).

## The training dataset as an assembled product

A training dataset for a decision system is assembled from three separately computed parts, joined by keys and timestamps (Figure 72.1). The **spine** is the set of examples: one row per decision (impression, transaction, request), with its key, timestamp and decision context, taken from decision logs. **Labels** are computed from outcome events within each example's window, after the window matures, keyed by the request identifier. **Features** are retrieved point-in-time for each example's entities and timestamp, from logged serving values where available and from the offline feature store otherwise. Building labels and features separately, rather than in one monolithic query, makes each auditable, lets label definitions change without recomputing features, and keeps the point-in-time logic in one place.

![Figure 72.1. Assembling a training dataset. The spine comes from decision logs, labels from outcome events after the window matures, and features from a point-in-time join against values available before each decision. The result is an immutable, versioned snapshot.](../diagrams/sd-dataset-assembly.pdf)

Two further hazards arise from the assembly. **Model upgrades can break downstream training data**: if a new ranker changes what is shown, the distribution of impressions, and therefore of training data for every model that learns from impressions, changes, which can degrade other models that were not changed. **Dataset feedback loops** arise when model outputs become inputs to training data, for example a model's predicted category used as a feature for another model, or a classifier's decisions used as labels; errors then reinforce themselves. Lineage that records model outputs as sources, and periodic retraining from ground truth, contain these loops.

## Data contracts, ownership, and monitoring

A **data contract** is an agreement between a data producer and its consumers specifying schema, semantics, units, freshness, volume expectations and change procedures, enforced by automated checks at the producer's boundary. Contracts move data quality upstream: the team that changes a logging client learns at review time that a training pipeline depends on the field it is about to repurpose. Each dataset and feature has an **owner** responsible for its correctness and on call for its incidents.

**Monitoring** watches each dataset for **volume** (row counts per partition and source, compared with history), **freshness** (the age of the newest partition), **schema** changes, **missingness** and **validity** rates per field, **label prevalence** (a sudden change in the positive rate usually means a pipeline bug, not a change in the world), and **distribution shifts** in key features. A common measure of distribution shift between a reference distribution with bin proportions $e_i$ and a current one with proportions $a_i$ is the **population stability index**, $\text{PSI}=\sum_i(a_i-e_i)\ln(a_i/e_i)$, a symmetrized Kullback–Leibler divergence; values above about 0.2 are conventionally treated as a significant shift. For continuous features, Kolmogorov–Smirnov or Wasserstein distances serve similarly. Drift is categorized as **covariate drift** (the input distribution $P(x)$ changes), **label or prior drift** ($P(y)$ changes), and **concept drift** ($P(y\mid x)$ changes); only the last necessarily invalidates the model, but all three affect calibration and thresholds (Chapter 77).

### What a PSI value means

The conventional PSI thresholds (0.1 for a moderate shift, 0.2 for a significant one) are effect sizes, and whether they are informative depends on the sample sizes. With bin proportions $a_i$ and $e_i$ estimated from samples of sizes $n$ and $m$ drawn from the **same** distribution with true proportions $p_i$, write $a_i=p_i+\delta_i$ and $e_i=p_i+\varepsilon_i$. A first-order expansion of the logarithm gives

```math
\mathrm{PSI}=\sum_i(a_i-e_i)\ln\frac{a_i}{e_i}\approx\sum_i\frac{(\delta_i-\varepsilon_i)^2}{p_i},
```

which is the two-sample chi-square statistic divided by $nm/(n+m)$. Since $\mathrm{Var}(\delta_i-\varepsilon_i)=p_i(1-p_i)(1/n+1/m)$, the expected PSI under no change is

```math
\mathbb E[\mathrm{PSI}]\approx(B-1)\Big(\frac1n+\frac1m\Big),
```

for $B$ bins, and $\mathrm{PSI}\cdot nm/(n+m)$ is approximately chi-square with $B-1$ degrees of freedom. Two consequences matter for monitoring. On a small segment the noise alone exceeds the conventional thresholds: with ten bins and 100 samples on each side the expected PSI under no change is 0.18. On a large population, any detectable shift is far below them: with a million samples, a shift that is highly significant can have a PSI of 0.01. A threshold should therefore be set as the larger of an effect size that matters for the model (calibrated by how much predictions or calibration change) and a noise floor computed from the sample sizes, for example the 99th percentile of the chi-square approximation.

The laboratory compares the formula with simulation for ten equal-probability bins. With 100 samples per side the mean PSI under no shift is 0.197 (formula 0.180) and its 99th percentile 0.432 (0.433); 87% of no-change comparisons exceed 0.1 and 43% exceed 0.2. With 1,000 samples the mean is 0.0174 (0.0180) and with 10,000 it is 0.00181 (0.00180). A mean shift of a tenth of a standard deviation, measured on a million samples per side, gives a PSI of 0.0094.

```python
# PSI between two samples drawn from the SAME distribution, with B = 10 equal-probability bins.
# Theory: PSI * n*m/(n+m) is approximately chi-square with B-1 degrees of freedom, so
# E[PSI] ~ (B-1)(1/n + 1/m) and the 99th percentile is ~ chi2_{0.99, B-1} (1/n + 1/m).
ps_rng = np.random.default_rng(7204)
edges = np.quantile(ps_rng.normal(size=1_000_000), np.linspace(0, 1, 11)[1:-1])
def psi(a, b):
    pa = np.bincount(np.searchsorted(edges, a), minlength=10) / len(a)
    pb = np.bincount(np.searchsorted(edges, b), minlength=10) / len(b)
    pa, pb = np.maximum(pa, 1e-6), np.maximum(pb, 1e-6)
    return np.sum((pa - pb) * np.log(pa / pb))
chi2_99 = 21.67                                             # 99th percentile of chi-square with 9 df
for n in [100, 1000, 10_000, 1_000_000]:
    vals = np.array([psi(ps_rng.normal(size=n), ps_rng.normal(size=n)) for _ in range(300 if n < 1e6 else 30)])
    print(f"n=m={n:>9,}: no shift, mean PSI {vals.mean():.5f} (theory {9 * 2 / n:.5f}), 99th percentile "
          f"{np.quantile(vals, 0.99):.5f} (theory {chi2_99 * 2 / n:.5f}); P(PSI > 0.1) {np.mean(vals > 0.1):.2f}, P(PSI > 0.2) {np.mean(vals > 0.2):.2f}")
big = ps_rng.normal(size=1_000_000)
print(f"a 0.1-standard-deviation mean shift with n=m=1,000,000: PSI {psi(big, ps_rng.normal(0.1, 1, 1_000_000)):.4f}")
```

### Research on delayed, selective and noisy labels

Delayed feedback has an active literature in advertising: after Chapelle (2014), Ktena et al. (2019) compared five loss functions for continuous training under delayed labels, including importance-weighted ones, Yasui et al. (2020) proposed a feedback-shift correction, and Yang et al. (2020) sampled by elapsed time; these are cited from their abstracts. Selective labels in consequential decisions were formalized by Lakkaraju et al. (2017), and partial identification by Manski (1989). Annotation models have grown from Dawid and Skene to models with item difficulty and annotator features, and LLM judges are now treated as annotators whose confusion matrices must be measured on gold data before their rates are trusted (Chapters 77 and 95). Production data validation, schema and distribution checks with alert thresholds, is described by Breck et al. (2019) for TFX.

**Pipeline failure modes** include silent partial failures (one upstream partition missing, so a day of data contains only some countries), duplicated partitions after retries, schema drift, timezone errors that shift event times, join explosions from duplicate keys, and late data processed into the wrong partition. **Defences** are layered: unit tests for transformation logic with small fixtures; **data tests** (assertions on outputs, such as uniqueness of keys, non-null rates, value ranges, and reconciliation of counts against the source); end-to-end tests that run the pipeline on a sampled day and compare with a known-good output; and **canarying** a changed pipeline by running it alongside the old one and comparing outputs before switching consumers. A training job should refuse to start on a dataset that fails its checks, because a model trained on a broken dataset will pass offline evaluation computed on the same broken data.

## A worked interview example: training data for e-commerce search ranking

The prompt is "Design the training data for a search ranking model in an online store." A strong answer constructs examples from **search impressions**, not from arbitrary query–product pairs, because only shown results could have been clicked. Each impression record carries the request identifier, the query and its normalized form, the user or anonymous session, the product, its position, its retrieval source, the scores and model versions, the timestamp, and the context. Labels are graded: a purchase not returned within the return window is the strongest positive, an add-to-cart weaker, a click with meaningful dwell weaker still; unclicked results above the lowest clicked position are reasonable negatives (they were probably examined), while unclicked results far below are uncertain and are down-weighted or excluded. Position bias is corrected with propensities estimated from a small randomized-swap experiment, logged with each impression.

Features are point-in-time: the product's historical conversion rate for an impression at time $t$ uses only purchases before $t$, and its price and stock are those served at $t$, ideally read from the logged serving features. The purchase label needs a maturity window (purchases can follow a search by days), so the newest training data either waits or uses a delayed-feedback model. Splits are temporal, with an additional evaluation on queries never seen in training, and on new products, because generalization to the tail is a separate goal. The dataset is a versioned snapshot built from immutable logs, with monitors on impression volume by country and platform, label prevalence, missingness and freshness, and training refuses to run when they fail.

The follow-ups are predictable. "Why not train on purchases only?" Because they are sparse and delayed; use multi-task learning with clicks. "Should we downsample negatives?" Yes, for cost, with the prior correction or recalibration if probabilities are consumed. "Why not a random split?" Because deployment predicts the future, and random splits leak it. "What if the data is too large?" Find the bottleneck first: if additional examples have diminishing returns, sample (preferably the easy negatives); if reading is the bottleneck, fix the input pipeline; if duplicates dominate, deduplicate.

## Implementation laboratory

The laboratory checks the downsampling correction, the delayed-feedback likelihood, the effect of a leaky join, and the annotation statistics.

```python
import numpy as np, pandas as pd
from scipy.optimize import minimize
rng = np.random.default_rng(4)

# 1. Negative downsampling and the prior correction p = wq / (1 - q + wq).
n = 400_000
x = rng.normal(size=n)
p_true = 1 / (1 + np.exp(-(-6.0 + 1.5 * x)))           # rare positives, about 0.5%
y = rng.random(n) < p_true
w = 0.02
keep = y | (rng.random(n) < w)
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(C=1e6, max_iter=1000).fit(x[keep, None], y[keep])
q = model.predict_proba(x[:, None])[:, 1]
p_corrected = w * q / (1 - q + w * q)
print(f"base rate {y.mean():.4f}; mean prediction: downsampled {q.mean():.4f}, corrected {p_corrected.mean():.4f}")
print(f"intercept {model.intercept_[0]:.2f} vs true -6.00 + ln(1/w) = {-6 + np.log(1/w):.2f}")
assert abs(p_corrected.mean() - y.mean()) < 0.1 * y.mean()
```

```python
# 2. Delayed feedback: conversions arrive with exponential delays (mean 3 days).
# At training time, example i has been observed for e_i days (0 to 14).
n = 200_000
p_conv, mean_delay = 0.08, 3.0
converts = rng.random(n) < p_conv
delay = rng.exponential(mean_delay, n)
elapsed = rng.uniform(0, 14, n)
observed_pos = converts & (delay <= elapsed)
naive = observed_pos.mean()

def nll(params):
    p = 1 / (1 + np.exp(-params[0])); lam = np.exp(params[1])
    ll_pos = np.log(p) + np.log(lam) - lam * delay[observed_pos]
    e = elapsed[~observed_pos]
    ll_neg = np.log(1 - p + p * np.exp(-lam * e))
    return -(ll_pos.sum() + ll_neg.sum())
fit = minimize(nll, x0=[0.0, 0.0], method="Nelder-Mead")
p_hat = 1 / (1 + np.exp(-fit.x[0])); delay_hat = 1 / np.exp(fit.x[1])
print(f"true p={p_conv}; naive (immature = negative) {naive:.4f}; delayed-feedback MLE {p_hat:.4f}, mean delay {delay_hat:.2f} days")
assert abs(p_hat - p_conv) < 0.005 and naive < p_conv - 0.01
```

```python
# 3. Point-in-time join versus a leaky join. Each user has a fraud chargeback history;
# the feature "prior chargebacks" must use only chargebacks known before the transaction.
users = 2_000
tx = pd.DataFrame({"user": rng.integers(0, users, 30_000),
                   "t": rng.uniform(0, 365, 30_000)}).sort_values("t").reset_index(drop=True)
risky = rng.random(users) < 0.05
tx["fraud"] = rng.random(len(tx)) < np.where(risky[tx.user], 0.3, 0.005)
# a chargeback becomes known 30 days after the fraudulent transaction
cb = tx[tx.fraud][["user", "t"]].assign(known_at=lambda d: d.t + 30)
cb = cb.sort_values("known_at")
cb["prior_cb"] = cb.groupby("user").cumcount() + 1
pit = pd.merge_asof(tx, cb[["user", "known_at", "prior_cb"]], left_on="t", right_on="known_at",
                    by="user", direction="backward", allow_exact_matches=False)
tx["feature_pit"] = pit["prior_cb"].fillna(0).values
tx["feature_leaky"] = tx.user.map(cb.groupby("user").size()).fillna(0)   # all chargebacks, ever
from sklearn.metrics import roc_auc_score
train, test = tx[tx.t < 250], tx[tx.t >= 250]
for name in ["feature_pit", "feature_leaky"]:
    m = LogisticRegression().fit(np.log1p(train[[name]]), train.fraud)
    auc = roc_auc_score(test.fraud, m.predict_proba(np.log1p(test[[name]]))[:, 1])
    print(f"{name:14s} offline AUC {auc:.3f}")
```

```python
# 4. Annotation statistics: Cohen's kappa and gold-set sizes.
def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = np.mean(a == b)
    pe = sum(np.mean(a == c) * np.mean(b == c) for c in np.union1d(a, b))
    return (po - pe) / (1 - pe)
truth = rng.random(5_000) < 0.05                     # 5% violations
ann1 = np.where(rng.random(5_000) < 0.9, truth, rng.random(5_000) < 0.05)
ann2 = np.where(rng.random(5_000) < 0.9, truth, rng.random(5_000) < 0.05)
print(f"raw agreement {np.mean(ann1 == ann2):.3f}, Cohen's kappa {cohen_kappa(ann1, ann2):.3f}")
from sklearn.metrics import cohen_kappa_score
assert abs(cohen_kappa(ann1, ann2) - cohen_kappa_score(ann1, ann2)) < 1e-12
for p, m in [(0.5, 0.02), (0.9, 0.02), (0.05, 0.01)]:
    print(f"estimate p~{p} within +/-{m}: n = {int(np.ceil(1.96**2 * p * (1 - p) / m**2))}")
```

In the first block, training with 2% of negatives inflates the mean prediction about 25-fold (0.18 against a base rate of 0.007), the intercept shifts by $\ln(1/w)\approx3.9$ as the theory predicts, and the correction restores the base rate. In the second, labelling immature examples as negatives estimates a conversion rate of 6.3% against the true 8%, while the delayed-feedback likelihood recovers both the rate (7.97%) and the mean delay (3.01 days). In the third, the leaky feature, which counts chargebacks that were not yet known at transaction time, yields an offline AUC of 0.97 against 0.85 for the point-in-time feature; the gap is entirely leakage, and the leaky model would disappoint in production. In the fourth, two annotators who agree on 98.5% of items have a kappa of 0.83, because much of their agreement is on the dominant negative class and would occur by chance.

## Interview questions with model answers

**"How do you choose negatives for a retrieval model?"** Mix in-batch negatives (cheap, with a logQ correction for popularity), random catalogue negatives (to cover the whole space), and some hard negatives mined from an earlier model, while filtering likely false negatives. The ranker, by contrast, trains on impression-like negatives from retrieved candidates.

**"Labels arrive seven days late. How do you keep the model fresh?"** Either wait for maturity and accept staleness, model the delay jointly with conversion so fresh examples contribute without being treated as negatives, or use importance-weighted fake-negative schemes. Fresh behaviour also enters through real-time features, which do not need labels.

**"Why did your offline AUC drop after you fixed a bug in a feature?"** The bug probably leaked future information, inflating the old AUC. The lower number is the honest one. Confirm by comparing the logged online feature values with the recomputed ones.

**"How do you know if annotators are reliable?"** Chance-corrected agreement on overlapping items, accuracy on embedded gold questions, and consistency over time; disagreement concentrated on particular item types signals unclear guidelines.

**"What do you log at serving time to make training data trustworthy?"** Request identifiers, timestamps, context, candidates with sources, scores, model and feature versions, positions, propensities for stochastic choices, and the feature values used. Outcomes are logged separately with the request identifier.

## Hard interview questions with worked answers

**Q1 (selection bias). "A fraud model is retrained on transactions with known outcomes. Approval rates rise after each retraining, and fraud losses rise six months later. Explain."** Only approved transactions produce outcome labels, so declined transactions, which the old model judged risky, never appear as positives. Each retraining sees a population depleted of the riskiest patterns and learns that those patterns are rarer than they are, so it approves more of them; their fraud is confirmed only after chargebacks arrive months later. The fix is an exploration budget: approve a small random fraction of transactions the model would decline, with known propensities, so that the declined region retains labels and can be reweighted; also evaluate candidate models with off-policy estimators that use these propensities, and monitor the outcome of the exploration slice as an early indicator.

**Q2 (downsampling). "Your ads click model was trained with 1% negative downsampling and its predicted CTRs are fed into an auction. Advertisers complain of overcharging. What happened, and what is the fix?"** Downsampling negatives by $w=0.01$ inflates predicted probabilities: a true CTR of 1% is predicted as about $0.01/(0.01+0.01\times0.99)\approx0.50$. If the correction was omitted or applied with the wrong $w$ after a sampling-rate change, expected values $b\times\text{pCTR}$ are inflated, inflating prices that depend on them. Apply $p=wq/(1-q+wq)$ with the $w$ recorded in the dataset's metadata (never a constant in code), then recalibrate on unsampled recent traffic, and monitor the ratio of predicted to observed clicks by segment as a guardrail.

**Q3 (leakage). "A churn model has AUC 0.95 offline and 0.70 in production. List the checks in order."** First, temporal leakage: features computed after the prediction date (support tickets filed after cancellation, account status flags updated at churn). Second, split leakage: random splits mixing future periods, or the same users in train and test. Third, label definition: churn defined with information that reveals itself (a "days since last login" feature against a churn label defined by inactivity). Fourth, training–serving skew in feature computation. Fifth, population shift between the training period and deployment. Each is tested by recomputing features strictly as of the prediction date from logs and comparing distributions with what serving used.

**Q4 (annotation). "Two annotators label content for a rare policy violation with 97% raw agreement. Is the label reliable?"** Not necessarily. With a 3% prevalence, two annotators who always answer "no" agree 94% of the time with no skill. Compute kappa, and look at agreement on items either annotator labelled positive; if positive agreement is low, the labels are unreliable exactly where they matter. Improve guidelines with examples of borderline cases, add expert adjudication for positives, and evaluate the model's recall with stratified samples enriched for likely positives.

**Q5 (selective labels). "Our fraud model declines 10% of transactions. The team wants to evaluate a new model that would approve some of them. How?"** The outcomes of declined transactions were never observed, so the new model's fraud rate on them is not identified from the logs: without assumptions it is only bounded, and the interval is as wide as the share of decisions that differ. There are three ways to narrow it. If the old decision depended only on logged features, the risk is identified wherever the old policy sometimes approved, but not in the region it always declined, where any estimate is an extrapolation of a fitted functional form. A small randomized exploration budget (approve a logged random fraction of would-be declines, below an amount cap to bound losses) restores positivity and makes an inverse-propensity estimate unbiased, with variance inversely proportional to the exploration rate. Proxies (declined customers' later activity, chargebacks on other channels) add information under their own assumptions. Before any of this, evaluate the new model on the cases where it is stricter than the old one, which is identified from the logs.

**Q6 (drift thresholds). "We alert when PSI exceeds 0.2 per feature per country. Small countries alert every day and the large ones never do. Why?"** Under no change, PSI is approximately a chi-square statistic scaled by $1/n+1/m$; with ten bins its expected value is about $9(1/n+1/m)$, which is 0.18 for 100 samples per side, so small countries cross 0.2 by noise alone. In large countries the same threshold is so far above the noise that only enormous shifts reach it. Set each alert threshold as the larger of a noise floor computed from the sample sizes (a high quantile of the scaled chi-square) and an effect size that matters, and calibrate the effect size by its consequence for predictions or calibration rather than by convention.

## Exercises

**Exercise 72.1.** A model trained with negatives downsampled at $w=0.05$ outputs 0.2 for an example. What is the corrected probability?

*Solution.* $p=0.05\times0.2/(1-0.2+0.05\times0.2)=0.01/0.81\approx0.0123$.

**Exercise 72.2.** Conversion delay is exponential with mean 2 days, and 10% of clicks eventually convert. What fraction of eventual conversions has been observed one day after the click? If yesterday's clicks are labelled now, what conversion rate is observed?

*Solution.* $1-e^{-1/2}\approx0.39$ of conversions; the observed rate is $`0.1\times0.39=3.9\%`$, less than half the true rate.

**Exercise 72.3.** A position-1 item has CTR 8% and a position-4 item CTR 3%, with examination probabilities 1.0 and 0.25. Which is more relevant under the examination hypothesis?

*Solution.* $\gamma_1=0.08$ and $\gamma_4=0.03/0.25=0.12$, so the position-4 item is more relevant.

**Exercise 72.4.** Two annotators label 1,000 items; annotator A says positive for 100, B for 120, and they agree on 900 items, of which 60 are both positive. Compute kappa.

*Solution.* $p_o=0.9$; $p_e=0.1\times0.12+0.9\times0.88=0.012+0.792=0.804$; $\kappa=(0.9-0.804)/(1-0.804)\approx0.49$, moderate agreement despite 90% raw agreement.

**Exercise 72.5.** Choose a half-life for recency weighting such that data from 30 days ago has a quarter of the weight of today's.

*Solution.* $e^{-\lambda\cdot30}=1/4$ gives $\lambda=\ln4/30$, so $h=\ln2/\lambda=15$ days.

**Exercise 72.6.** How many randomly sampled items are needed to estimate a classifier's precision of about 0.8 to within $\pm0.03$ at 95% confidence?

*Solution.* $n=1.96^2\times0.8\times0.2/0.03^2\approx683$ items among those the classifier flags.

**Exercise 72.7.** Conversions have an exponential delay with mean 4 days. A model is trained on impressions that are 2 days old, labelling unconverted ones negative. By what factor does it underestimate the conversion rate?

*Solution.* $F(2)=1-e^{-2/4}\approx0.393$, so the observed rate is 39% of the true one, an underestimate by a factor of about 2.5. A maturity window of 12 days raises $F$ to 0.95.

**Exercise 72.8.** An LLM judge flags 12% of answers as unsupported. On a gold set its sensitivity is 0.85 and its specificity 0.95. What is the corrected rate?

*Solution.* $\hat\pi=(0.12+0.95-1)/(0.85+0.95-1)=0.07/0.80=0.0875$, about 8.8%: false positives, $(1-0.0875)\times0.05\approx0.046$, are nearly 40% of the judge's flags at this prevalence.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "Data Architecture and Training-Data Construction" contained 16 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Why Deduplication Matters for Foundation Models.** Suppose the same paragraph appears 100,000 times in the corpus. Without deduplication, its effective training weight is multiplied enormously. That can cause memorization and distort the training distribution. Repeated data can also increase privacy and copyright risks, benchmark contamination, and overfitting. Therefore pretraining pipelines often include document-level and substring-level deduplication. This is a DeepMind-relevant data-system topic.

**Precomputed Versus On-Demand Features.** Suppose a feature changes slowly. Example lifetime number of orders. Precomputation is sensible. Suppose another feature is time since current request started. That must be computed online. A third type may combine both. For example similarity between current query embedding and stored user embedding. The user embedding may be precomputed, while similarity is computed per request. Strong ML system design often separates static, slowly changing, streaming, and request-time features.

**Cold Start in Data Terms.** Cold start is often presented as a model architecture issue. But fundamentally it is a data-availability issue. For a new user:

```math
\text{interaction history}=\emptyset
```

For a new item:

```math
\text{historical engagement}=\emptyset
```

Therefore collaborative signals are unavailable. You need side information. For users:

```math
\text{locale},\text{device},\text{session behavior},\text{declared preferences}
```

For items:

```math
\text{text},\text{image},\text{category},\text{price},\text{seller metadata}
```

Content-based features are therefore particularly valuable for cold start.

**Training Dataset Assembly Architecture.** A typical large-scale supervised ML data pipeline may look conceptually like this:

```text
                     RAW EVENTS
                         |
          +--------------+--------------+
          |                             |
          v                             v
   interaction logs               metadata sources
          |                             |
          +--------------+--------------+
                         |
                         v
                 validated raw layer
                         |
                         v
                 cleaned event layer
                         |
          +--------------+--------------+
          |                             |
          v                             v
   feature computation            label generation
          |                             |
          +--------------+--------------+
                         |
                         v
              point-in-time join
                         |
                         v
              sampling / balancing
                         |
                         v
                  dataset snapshot
                         |
                         v
               train / val / test
                         |
                         v
                      model
```

Each arrow is a potential failure point. That is why data pipelines should be observable.

**Training Example as a Temporal Object.** A training example should be thought of not just as (x,y) but as $(x_t,y_{t:t+\Delta},t)$. The timestamp t defines what information is allowed in x. This is one of the most important conceptual upgrades from textbook ML to production ML.

**Hard Negatives Create Distribution Matching.** Why are retrieval-generated negatives useful for ranking? Because production ranker inputs are not random catalog items. They come from the retrieval system. Therefore training should approximate:

```math
P_{\text{rank-train}}(i\mid u) \approx P_{\text{retrieval-prod}}(i\mid u)
```

This is a form of train-serving distribution matching. The ranker should learn on the kinds of candidates it will actually encounter.

**Amazon Interview Angle.** In an Amazon-style ML system design interview, expect the data discussion to connect tightly to business behavior. For a recommendation problem, useful questions include: What counts as a positive interaction? Is a purchase stronger than a click? How long after an impression can a purchase be attributed? Do you include returns? How do you treat out-of-stock products? How do you handle new products? How do you prevent popularity feedback loops? How do you distinguish relevance from ranking position? The interviewer is testing whether your statistical assumptions correspond to the actual customer behavior. A good answer is not merely “use logged data.” You should specify how the logging process produces training examples.

**DeepMind Interview Angle.** For DeepMind, especially Research Engineer or frontier-model roles, the data architecture may be very different but the reasoning is identical. For an LLM:

```math
\text{raw web corpus} \rightarrow \text{language identification} \rightarrow \text{quality filtering} \rightarrow \text{safety filtering} \rightarrow \text{PII filtering} \rightarrow \text{deduplication} \rightarrow \text{tokenization} \rightarrow \text{mixture weighting} \rightarrow \text{sharding} \rightarrow \text{training}
```

For robotics:

```math
\text{sensor data} \rightarrow \text{synchronization} \rightarrow \text{trajectory segmentation} \rightarrow \text{quality filtering} \rightarrow \text{task annotation} \rightarrow \text{sampling} \rightarrow \text{training}
```

For RLHF:

```math
\text{prompt collection} \rightarrow \text{response generation} \rightarrow \text{human comparison} \rightarrow \text{quality control} \rightarrow \text{preference dataset}
```

The structure changes, but the questions remain: Where did the data come from? What biases does collection introduce? What is missing? What can leak? How is quality validated? How do you reproduce the dataset? How does the deployed model influence future data?

**A Difficult Follow-Up: “Why Not Train on Purchases Only?”.** Suppose the interviewer asks: “Why don't we just use purchases as positives?” Purchases are strong signals. But they are much sparser than clicks. Suppose $`P(\text{click})=5\%`$ while: $`P(\text{purchase})=0.5\%`$. Purchases provide higher semantic quality but fewer examples. They also introduce greater label delay. Clicks provide dense but noisy signal. A sophisticated solution may use multi-task learning. For example predict P(click) and P(purchase|click) or directly multiple engagement signals. The system can exploit dense click supervision while still optimizing toward purchase-related outcomes. So neither label is globally “better.”

**Another Follow-Up: “Should We Downsample Negatives?”.** Suppose 1B negative examples and 1M positives. Training on every negative is expensive and redundant. Downsampling negatives can reduce compute and improve gradient signal. But if negatives are downsampled, predicted probabilities may become miscalibrated. The ranking function may still work well. If calibrated probabilities matter, adjust the class prior or recalibrate afterward. This is the kind of trade-off response expected in strong interviews.

**Another Follow-Up: “Why Not Use Random Split?”.** Because the deployment goal is predicting future behavior. A random split lets training see future distribution relative to some test examples. Temporal split better approximates: $P_{\text{future}}(X,Y)$. If the system must generalize to new users or new products, we may additionally use entity-held-out evaluations. Evaluation should mirror the intended deployment regime.

**Another Follow-Up: “What if the Online Feature Store Is Wrong?”.** First determine whether the issue is missing features, stale features, incorrect values, or availability failure. Then use feature parity tests against offline recomputation. Production should have fallbacks. For non-critical recommendation features, a default or cached value may be acceptable. For high-stakes fraud features, fail-closed behavior may be more appropriate depending on the feature. You should also prevent silent propagation by monitoring freshness and distribution.

**Another Follow-Up: “What if Training Data Is Huge?”.** Do not immediately throw away data. First identify the bottleneck. If training is compute-bound and additional examples have diminishing returns, sampling may be appropriate. If storage is the bottleneck, compression or columnar layouts may help. If data reading is the bottleneck, improve sharding, prefetching, caching, sequential reads, or data locality. If redundant examples dominate, deduplication may reduce cost without hurting quality. The correct fix depends on why the dataset is “too large.”

**The Core Data Checklist You Should Internalize.** When given any ML system design prompt, mentally inspect four things before trusting the dataset. First, collection: how is the raw event generated, and what does the old system influence? Second, semantics: exactly what is the label, and when is it considered final? Third, temporal correctness: could any feature contain information from after prediction time? Fourth, representativeness: does the training distribution match the population on which the model will be deployed? If you answer those four deeply, you will catch a large fraction of real ML-system failures.

**The Most Important Equations From This Step.** For point-in-time correctness:

```math
x_t = g(\lbrace e_\tau:\tau< t\rbrace )
```

Features may only use information available before prediction time. For delayed outcomes:

```math
y_t = h(\lbrace e_\tau:t< \tau\leq t+\Delta\rbrace )
```

The label may depend on future events after the prediction timestamp. For inverse propensity weighting:

```math
w_i=\frac{1}{P(\text{exposure}_i)}
```

subject to practical variance controls. For in-batch contrastive training:

```math
L_i = -\log \frac{\exp(s(u_i,v_i)/\tau)} {\sum_j\exp(s(u_i,v_j)/\tau)}
```

For recency weighting:

```math
w(\Delta t)=e^{-\lambda\Delta t}
```

and $\lambda=\frac{\ln2}{h}$. These equations are not the whole system, but they capture several core statistical mechanisms behind data construction.

**What an Excellent Candidate Does Differently.** An average candidate says: “We'll collect historical data and train the model.” A strong candidate says: “Historical interactions were produced by the previous serving policy, so they contain exposure and position bias. I would log impressions, positions, scores, and experiment assignments so we can reconstruct the policy. Labels will be built with an explicit attribution window, and recent examples won't be treated as negatives before the outcome window matures. Training features will be generated with point-in-time joins to avoid temporal leakage. I would use temporal validation, maintain dataset versions and lineage, and continuously monitor feature missingness, freshness, distribution changes, and label prevalence.” The difference is not more jargon. It is that every statement identifies a concrete failure mode. That is what system-design interviewers are looking for.

### Practice restoring probabilities after negative downsampling

A team has one million positive outcomes and a billion negatives. It keeps every positive and a uniform one percent sample of negatives. The original positive fraction is $`1/(1+1000)\approx0.10\%`$. In expectation the retained batch contains ten million negatives, so the positive fraction becomes $`1/(1+10)\approx9.1\%`$. The training objective now sees a very different base rate.

Let $p$ be the original positive probability at a given input and $q$ its probability conditional on being retained. With retention rates $a_1$ and $a_0$ for the positive and negative classes, Bayes' rule gives

```math
q=\frac{a_1p}{a_1p+a_0(1-p)}.
```

Taking odds gives $q/(1-q)=(a_1/a_0)\thinspace p/(1-p)$. Suppose a calibrated model for the sampled population gives $q=0.2$. Use $a_1=1$ and $a_0=0.01$ to recover original odds $0.01(0.2/0.8)=0.0025$, or original probability $`0.0025/(1+0.0025)\approx0.249\%`$. Multiplying odds by the same positive constant preserves the ranking. A single global correction does not apply when the sampling rule depends on input attributes and changes across examples. Log that rule and evaluate on an unsampled set before making threshold decisions.

## Fundamentals and follow-up

### Point-in-time training records

**Fundamentals.** A product price changes at noon. You train a predictor for decisions made at 11 a.m. Which version of the price belongs in that example?

**Follow-up.** Events arrive late and sometimes carry a timestamp earlier than their upload time. Define an offline join that reproduces what the model saw.

### Worked solutions

**Fundamentals.** Use the price known to the system at 11 a.m. It is the value the deployed model could have used at decision time.

**Follow-up.** For each prediction, require an event time at or before the decision time and an availability timestamp no later than the recorded feature snapshot. Select the most recent eligible event under the production tie-break rule. Replay a sampled day against logged features to validate how the join handles late arrivals and duplicates.

## Further reading

Olivier Chapelle, "Modeling delayed feedback in display advertising" (KDD 2014), introduces the delayed-conversion likelihood, and Sofia Ira Ktena et al., "Addressing delayed feedback for continuous training with neural networks in CTR prediction" (RecSys 2019), the importance-weighted alternatives. Xiao Ma et al., "Entire space multi-task model" (SIGIR 2018), addresses sample selection in conversion modelling. Thorsten Joachims, Adith Swaminathan and Tobias Schnabel, "Unbiased learning-to-rank with biased feedback" (WSDM 2017), formalizes position-bias correction. Xinran He et al., "Practical lessons from predicting clicks on ads at Facebook" (ADKDD 2014), describes negative downsampling with recalibration. Alexander Ratner et al., "Snorkel: rapid training data creation with weak supervision" (VLDB 2017), presents weak supervision. Neoklis Polyzotis et al., "Data validation for machine learning" (MLSys 2019), and Eric Breck et al., "Data validation for machine learning" at Google, describe production data validation. Shachar Kaufman et al., "Leakage in data mining: formulation, detection, and avoidance" (TKDD 2012), catalogues leakage. A. P. Dawid and A. M. Skene (1979) introduced annotator-confusion models. Chapter 65 develops point-in-time joins in SQL, and Chapter 57 the theory of distribution shift. For the theory added in this edition: Charles Manski, "Anatomy of the selection problem" (Journal of Human Resources, 1989); Himabindu Lakkaraju et al., "The selective labels problem" (KDD 2017); A. Philip Dawid and Allan Skene, "Maximum likelihood estimation of observer error-rates using the EM algorithm" (Applied Statistics, 1979); Walter Rogan and Beth Gladen, "Estimating prevalence from the results of a screening test" (American Journal of Epidemiology, 1978); Sofia Ira Ktena et al. ([arXiv:1907.06558](https://arxiv.org/abs/1907.06558)), Shota Yasui et al. ([arXiv:2002.02068](https://arxiv.org/abs/2002.02068)) and Jia-Qi Yang et al. ([arXiv:2012.03245](https://arxiv.org/abs/2012.03245)) on delayed feedback; and Eric Breck et al., "Data validation for machine learning" (MLSys 2019).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D06: Production ML engineering: technical debt and readiness](source:D06); [D07: Distributed-systems foundations: MapReduce, Dynamo, Spanner, Raft](source:D07).
