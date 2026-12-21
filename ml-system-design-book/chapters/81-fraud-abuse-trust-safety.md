# Fraud, abuse, trust and safety, and content moderation

A payment service can approve a transaction, ask for more verification, or send it to a reviewer. Each choice has a cost. Blocking a legitimate purchase can lose a customer, while missing a fraudulent one can lose the amount at risk. Review can help, but the queue can only take so many cases and some outcomes arrive weeks later.

We will start with the choices the service can make and how to measure them. The design has to explain where labels come from, how to compare policies at the same staffing level, and how to detect when one group of legitimate customers starts to bear more of the cost.

## Decisions, costs, and metrics

The output of a fraud system is an action, not a score. For a payment, the actions might be **approve**, **challenge** (step-up authentication such as a one-time code or 3-D Secure), **send to manual review** (hold the order), or **decline**. Chapter 68 derived the decision regions from expected costs: with fraud probability $p$, loss $L$ if fraud is approved, false-decline cost $c$, challenge friction $f$ and challenge effectiveness $r$, the optimal action changes at $p_1=f/(rL+f)$ and $p_2=(c-f)/((1-r)L+c-f)$. Costs are **instance-dependent**: $L$ grows with the transaction amount, $c$ with the customer's lifetime value, so thresholds differ per transaction, and a single threshold of 0.5 on the score is almost never right. **Calibration** of $p$ is therefore essential, and should be checked by amount band, merchant category and region.

**Metrics** must reflect costs. Accuracy is useless with a 0.2% positive rate. Precision and recall at the operating point, the precision–recall curve, **dollar recall** (the fraction of fraud losses caught, which weights large frauds more), the **false-decline rate** among legitimate customers, and the total expected cost $\sum_i[\text{fraud loss if approved}]+[\text{customer cost if declined}]+[\text{review cost}]$ are the relevant quantities. ROC-AUC is less informative than PR-AUC for rare positives, because the false-positive rate is computed over a huge negative class in which even a small rate means many declined customers.

**Review capacity** is a hard constraint. If investigators can review 5,000 cases a day, the review queue should contain the 5,000 cases where review averts the most expected loss per unit of review time, not the 5,000 with the highest fraud probability: a 30% chance of a 5,000 USD fraud averts more loss than a 90% chance of a 20 USD one. The laboratory compares the two orderings. **Precision at capacity** (the fraction of reviewed cases that are fraud) and **dollars saved per reviewer hour** are the queue's metrics.

### The statistics of rare events: precision, recall and their uncertainty

Rarity changes what the familiar metrics mean. A detector with true-positive rate $\mathrm{TPR}$ and false-positive rate $\mathrm{FPR}$, applied where the prevalence of fraud is $\pi$, has precision

```math
\mathrm{precision}=\frac{\pi\thinspace\mathrm{TPR}}{\pi\thinspace\mathrm{TPR}+(1-\pi)\thinspace\mathrm{FPR}},
```

which depends on prevalence, while TPR and FPR (and so the ROC curve) do not. A detector that catches 90% of fraud at a 1% false-positive rate has precision 0.826 when 5% of traffic is fraudulent, 0.476 at 1%, 0.153 at 0.2% and 0.043 at 0.05%; cutting the false-positive rate to 0.1% raises these to 0.979, 0.901, 0.643 and 0.310. The ROC curve looks the same in all four cases, which is why it flatters detectors for rare events and why fraud teams report precision–recall curves and work at false-positive rates of a tenth of a percent or less. It also means that precision measured in one market, or before an attack wave changes the prevalence, does not transfer to another.

Recall is the harder number, because it is estimated from the few positives found by an audit. With $k$ of $n$ confirmed frauds caught, the usual interval $\hat r\pm1.96\sqrt{\hat r(1-\hat r)/n}$ (Wald) is unreliable when $n$ is small and $\hat r$ is near one: in the laboratory, with 30 positives and a true recall of 0.95, its nominal 95% interval covers the truth only 78.2% of the time, while the Wilson interval covers it 93.9% of the time. The exact Clopper–Pearson interval for 24 of 30 caught is $[0.614,0.923]$, so a measured recall of 0.80 from 30 positives is compatible with anything from about 0.6 to 0.9. Estimating a recall of 0.8 to within $\pm0.05$ needs about $1.96^2\times0.8\times0.2/0.05^2\approx246$ positives, and at a prevalence of 0.2% a simple random audit would have to investigate about 123,000 transactions to find them. This arithmetic is the reason audits are stratified by score (oversampling likely positives and reweighting), as in the prevalence design below, and why "recall" on a fraud dashboard should always be reported with an interval and with the population it was measured on.

```python
import numpy as np
from scipy.stats import norm, beta
# (1) Precision at fixed TPR and FPR as prevalence falls (Bayes' rule).
for pi in [0.05, 0.01, 0.002, 0.0005]:
    for fpr in [0.01, 0.001]:
        prec = pi * 0.9 / (pi * 0.9 + (1 - pi) * fpr)
        print(f"prevalence {pi:.2%}, TPR 0.90, FPR {fpr:.1%}: precision {prec:.3f}")
# (2) Recall estimated from a small number of confirmed positives: coverage of the Wald and Wilson
# 95% intervals, and the Clopper-Pearson interval for 24 caught out of 30.
re_rng = np.random.default_rng(8101)
z = norm.ppf(0.975)
def re_wald(k, n):
    p = k / n; h = z * np.sqrt(p * (1 - p) / n); return p - h, p + h
def re_wilson(k, n):
    p = k / n; c = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n); return c - h, c + h
for n, r in [(30, 0.8), (30, 0.95), (300, 0.95)]:
    k = re_rng.binomial(n, r, 100_000)
    cov = [np.mean((lo <= r) & (r <= hi)) for lo, hi in (re_wald(k, n), re_wilson(k, n))]
    print(f"{n} positives, true recall {r}: coverage of nominal 95% interval, Wald {cov[0]:.3f}, Wilson {cov[1]:.3f}")
lo, hi = beta.ppf(0.025, 24, 7), beta.ppf(0.975, 25, 6)
print(f"24 of 30 caught: recall 0.800, Clopper-Pearson 95% interval [{lo:.3f}, {hi:.3f}]")
need = int(np.ceil(z**2 * 0.8 * 0.2 / 0.05**2))
print(f"positives needed for +/-0.05 at recall 0.8: {need}; random audit size at prevalence 0.2%: {need / 0.002:,.0f}")
```

### Practice choosing between approval and an imperfect challenge

A payment of \$10,000 has an estimated 8% chance of fraud. Suppose any fraud on an approved payment loses the full amount. Approval then carries \$800 in expected fraud loss. A challenge costs \$5 per transaction in expected operational and customer costs. If it prevents a fraction $r$ of the fraud that would otherwise succeed, the expected cost after challenge is $5+800(1-r)$ dollars. Challenge has smaller cost if $800r>5$, or $r>0.00625$. The 8% risk helps set the stakes, but it does not determine $r$.

Now suppose abandonment by legitimate customers creates another \$30 of cost *conditional on a legitimate transaction*. Add $`0.92\cdot30=\$27.60`$ to the expected challenge cost. The break-even prevention fraction becomes $`32.60/800\approx4.08\%`$. In production, estimate prevention and abandonment from observations made under an appropriate comparison policy. The outcome of a transaction that was challenged does not tell you what would have happened if it had been approved immediately. A manual-review decision also has to fit the available review queue.

## Labels: delayed, weak, and selectively observed

**Delay.** Card-not-present fraud is confirmed by chargebacks, which can arrive weeks to months after the transaction. Training labels are therefore mature only after a window (Chapter 72), and fresh signals come from **early weak labels**: customer reports, issuer fraud alerts, manual review outcomes, failed challenges, and account takeover reports. These are noisy, partial and biased toward detected patterns, so they are used as auxiliary tasks or features rather than ground truth.

**Positive-unlabeled structure.** A transaction without a chargeback is not proven legitimate: fraud may be undetected, unreported, or not yet reported. Training treats unlabeled transactions as negatives with the understanding that some are positives, and evaluation estimates recall with caution.

**Selective labels.** Declined transactions never produce chargebacks, so their fraud status is unknown. Treating declines as fraud positives is wrong: it trains the next model to imitate the previous one, including its false positives, and creates a feedback loop. Treating them as negatives is also wrong. The principled remedy is a small, controlled **exploration** budget, approving a random sample of transactions the model would decline (bounded by amount and risk) with logged propensities, which keeps labels flowing for the declined region and supports unbiased evaluation (Chapter 72). Because exploration costs real fraud losses, its size is a business decision. **Step-up authentication** is also information gathering: the outcome of a challenge (passed, failed, abandoned) is a label-like signal for borderline transactions, gained at the cost of friction.

### Positive-unlabeled learning: what can be corrected, and from what

The positive-unlabeled structure can be stated precisely. Let $y$ be true fraud and $s$ the label actually observed, with $s=1$ only if $y=1$ (a chargeback, a confirmed report). The key assumption of Elkan and Noto (2008), **selected completely at random** (SCAR), is that the labelling probability does not depend on the features among frauds: $P(s=1\mid y=1,x)=c$ for a constant $c$. Then

```math
P(s=1\mid x)=P(s=1\mid y=1,x)\thinspace P(y=1\mid x)=c\thinspace P(y=1\mid x),
```

so a classifier $g(x)$ trained to separate labelled from unlabelled examples is the fraud probability scaled by $c$: it ranks exactly as well as a model trained on true labels, and dividing by $c$ calibrates it. Ranking needs nothing more; thresholds, expected-loss decisions and prevalence estimates need $c$. Elkan and Noto estimate $c$ as the average of $g$ over held-out labelled positives, which is valid only if labelled positives lie where $P(y=1\mid x)=1$, that is, where fraud is perfectly separable from legitimate traffic, which is rarely true in payments. The robust source of $c$ is an **audit**: investigate a random (or stratified, reweighted) sample fully and measure the fraction of confirmed frauds that carry a label.

The laboratory has frauds labelled with probability 0.3. The Elkan–Noto estimate of $c$ is 0.056, because the classes overlap, and dividing by it inflates the predicted fraud rate three- to fivefold (0.0749 against a true 0.0135 for small amounts, 0.6735 against 0.2010 for the largest); an audit of 20,000 cases estimates $c=0.288$, and the corrected rates (0.0145, 0.0590 and 0.2048 in three amount bands) match the truth (0.0135, 0.0602, 0.2010). When labelling depends on the features, here because large frauds are reported more often, SCAR fails and no single constant repairs the model: with the audit's correct average rate, the corrected model still underestimates fraud on small amounts (0.0057 against 0.0135) and overestimates it on large ones (0.3014 against 0.2010), so it learns "fraud is about amount" partly because reporting is. The remedies are to model the labelling process with its own features (estimating $c(x)$ from audit data stratified by those features) or to train on audited labels for the affected slice; the design step is to recognise which signals make a fraud likely to be reported, since those are the features in which the model's bias will concentrate.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
# Positive-unlabeled learning. True fraud y depends on two features; only some frauds are ever labelled
# (s = 1: a chargeback is filed). Under SCAR the labelling probability c is constant (0.3); in the second
# scenario it rises with the amount feature x0. A classifier g estimates P(s=1|x); the corrected score is
# g/c. c is estimated (a) by Elkan-Noto's e1, the mean of g over held-out labelled positives, which assumes
# labelled positives lie where P(y=1|x) = 1, and (b) from a random audit of 20,000 fully investigated cases.
pu_rng = np.random.default_rng(8102)
pu_n = 200_000
x = pu_rng.standard_normal((pu_n, 2))
p_true = 1 / (1 + np.exp(-(-4.0 + 1.2 * x[:, 0] + 1.0 * x[:, 1])))
y = pu_rng.random(pu_n) < p_true
tr = np.arange(pu_n) < pu_n // 2; te = ~tr
audit = te & (pu_rng.random(pu_n) < 20_000 / (pu_n // 2))
for name, c_x in [("SCAR, c = 0.3", np.full(pu_n, 0.3)),
                  ("labelling rises with amount", 1 / (1 + np.exp(-(-1.0 + 1.5 * x[:, 0]))))]:
    s = y & (pu_rng.random(pu_n) < c_x)
    g = LogisticRegression(C=1e6, max_iter=1000).fit(x[tr], s[tr])
    c_e1 = g.predict_proba(x[te & s])[:, 1].mean()
    c_audit = s[audit & y].mean()
    print(f"{name}: labelling rate among frauds {c_x[y].mean():.3f}; c by Elkan-Noto e1 {c_e1:.3f}, by audit {c_audit:.3f}")
    for lo, hi in [(-9, 0), (0, 1.5), (1.5, 9)]:
        m = te & (x[:, 0] >= lo) & (x[:, 0] < hi); gm = g.predict_proba(x[m])[:, 1]
        print(f"   amount feature in [{lo}, {hi}): naive {gm.mean():.4f}, /c_e1 {np.clip(gm / c_e1, 0, 1).mean():.4f}, "
              f"/c_audit {np.clip(gm / c_audit, 0, 1).mean():.4f}, true {p_true[m].mean():.4f}")
```

## Rules and models

Rules remain important in fraud and abuse systems, for good reasons. They encode known patterns and policies exactly ("block cards on a stolen-card list", "decline transactions from sanctioned regions"), they can be deployed in minutes when a new attack appears (a **kill switch** for an attack pattern), they are auditable, and they are required by some regulations. Their weaknesses are brittleness, interaction effects, and accumulation: hundreds of rules written over years, each with an unclear current value, become technical debt that blocks legitimate customers. Good practice treats rules as part of the decision layer with owners, expiry dates and measured precision, uses **rule hits as features** for the model so that it learns how much to trust each rule, and periodically retires rules the model has absorbed.

**Gradient-boosted trees** on engineered features are the strong baseline and often the production model: they handle heterogeneous, heavy-tailed and missing features well, train quickly enough for frequent retraining, and are relatively explainable. **Logistic regression** remains useful for calibration and explanation in regulated settings. **Neural models** help with raw event sequences (a customer's last hundred actions), text (merchant descriptions, messages), graph structure, and multi-task learning across fraud types.

## Features

Fraud features describe the transaction, the entities involved, and their recent behaviour.

**Velocity features** count and sum events per entity over time windows: transactions per card in the last minute, hour and day; distinct cards used from a device in the last hour; distinct shipping addresses per account in a week; failed attempts per IP. Attackers act fast (testing many stolen cards, draining an account before it is locked), so short windows matter. **Multiple windows** and **ratios** between them (activity in the last hour relative to the daily average) capture bursts. **Time since last event** and **relative features** (this amount relative to the customer's typical amount, this merchant category relative to their history) capture deviations from normal behaviour. **Geographic velocity** flags impossible travel: two transactions far apart in a time too short to travel between them. **Device and network features** (device fingerprint, emulator detection, IP reputation, proxy or VPN use, the age of the device on the account) and **merchant features** (merchant fraud rates, category, chargeback history) complete the picture.

**Streaming computation and its consistency.** Velocity features are computed by a stream processor and stored per entity (Chapter 73). Two subtleties matter. First, **race conditions**: if two transactions on the same card arrive within milliseconds, both may read the card's count before either increments it, so both see "first transaction in the last minute". Attackers exploit this by firing transactions in parallel. The fix is to update counters atomically as part of scoring (increment, then read, in a single atomic operation in the online store) or to include in-flight transactions in the count. Second, **eventual consistency is dangerous** here: a counter replicated asynchronously across regions can be read stale in another region, so velocity state for an entity should have a single writer region or strongly consistent increments. Freshness of these features is monitored like an SLO.

### How much a non-atomic counter lets through

The race on velocity counters can be quantified. Suppose the rule declines a card's transaction when at least $m$ earlier transactions were seen in the window, and each request reads the counter on arrival and writes its own increment $L$ seconds later (the time to score, decide and persist). A request then misses every predecessor that arrived within the last $L$ seconds. If an attacker fires transactions at rate $\lambda$, a request sees on average $\lambda L$ fewer predecessors than exist, so the rule keeps approving until the count it reads reaches $m$, that is, for about

```math
m+\lambda L
```

transactions instead of $m$. The laboratory fires bursts of 20 card-testing attempts against a limit of $m=3$ with $L=20$ ms: at 5 attempts per second 3.11 are approved, at 50 per second 4.02, at 200 per second 7.04 and at 1,000 per second 19.36, matching $m+\lambda L$ (3.1, 4, 7 and 23 capped at 20). With an atomic increment-and-read, exactly 3 are approved at every rate. Attackers who know this fire in parallel, which is why velocity counters use atomic operations on a single owner per key (an increment that returns the new value, or a per-card lock or sequencer) and why the latency $L$ that matters is the one from read to durable write, not the model's scoring time alone. The same formula sizes the damage of eventual consistency between regions: if replicas exchange counts with lag $L$, an attacker who spreads requests across regions gains about $\lambda L$ extra approvals, so per-key routing to one region is part of the design.

```python
import numpy as np
# Velocity rule: decline a card's transaction if 3 or more earlier ones were seen in the last minute.
# Non-atomic: each request reads the counter at arrival and writes its increment L ms later, so it misses
# predecessors that arrived less than L ms before it. Atomic: increment-and-read in one operation.
# An attacker fires a burst of 20 card-testing attempts as a Poisson stream at rate lam per second.
vr_rng = np.random.default_rng(8103)
vr_L, vr_limit, vr_burst = 0.020, 3, 20                        # 20 ms read-to-write latency
for lam in [5, 50, 200, 1000]:
    approved_na, approved_at = [], []
    for _ in range(2_000):
        t = np.cumsum(vr_rng.exponential(1 / lam, vr_burst))
        seen = np.array([np.sum(t[:i] <= t[i] - vr_L) for i in range(vr_burst)])   # writes landed before read
        approved_na.append(np.sum(seen < vr_limit))
        approved_at.append(min(vr_burst, vr_limit))
    invisible = lam * vr_L                                       # expected predecessors still in flight
    print(f"burst rate {lam:5d}/s: approved non-atomic {np.mean(approved_na):5.2f} of {vr_burst}, atomic "
          f"{np.mean(approved_at):.0f}; expected in-flight predecessors per read lam*L = {invisible:.1f}")
```

## Graphs and coordinated abuse

Organized fraud is coordinated: rings of accounts share devices, cards, addresses, phone numbers and IP addresses, and individually each account looks plausible. An **entity graph** connects accounts, payment instruments, devices, addresses, emails, phones and IPs. **Entity resolution** builds it from messy data: normalizing addresses, fuzzy-matching names and emails, treating some links as probabilistic (two addresses that are probably the same building).

**Graph features without graph neural networks** capture most of the value cheaply: the size of the connected component through shared devices or cards, the number of accounts sharing this device, the fraud rate among neighbours (with point-in-time labels), the time since the shared entity first appeared, and risk propagated over the graph by label propagation or personalized PageRank from known fraud nodes. **Graph neural networks** learn from neighbourhoods directly (GraphSAGE-style neighbour sampling for scale, heterogeneous graphs with typed edges), but serving is hard: computing a node's embedding at decision time requires fetching its neighbourhood, so embeddings are precomputed periodically and combined with real-time features, accepting staleness (a ring that forms in the last hour is invisible to yesterday's embeddings). Graph models need care in evaluation: random splits leak labels through edges (a fraud ring's members in both train and test), so splits should be by time and by connected component (Chapter 83).

## Anomaly detection and novel attacks

Supervised models detect patterns seen in labels; new attack types have no labels. **Anomaly detection** flags unusual behaviour without labels: isolation forests isolate points with few random splits; autoencoders flag inputs they reconstruct poorly; density models flag low-likelihood events; one-class classifiers learn the boundary of normal data. Anomaly detectors have low precision, because most anomalies are legitimate (a customer buying an expensive gift, a business traveller), so they route cases to review or add features rather than decline. **Population-level** detection is often more effective than individual scoring: a sudden rise in the decline rate at one merchant, a spike in new accounts from one IP range, or a change point in the volume of a rule's hits signals an attack before individual labels exist (Chapter 77). The laboratory compares a supervised model and an anomaly detector on a known and a novel attack.

**Why isolation works, and how its score is normalized.** An isolation forest grows random trees by choosing a random feature and a random split value within the current node's range, until each point is alone. A point in a sparse region is separated from the rest by many of the possible splits, so it is isolated after few of them, while a point inside a dense cluster needs many. The expected depth $h(x)$ at which $x$ is isolated, averaged over trees, is compared with the average depth of an unsuccessful search in a binary search tree built on $n$ points, $c(n)=2H(n-1)-2(n-1)/n$ with $H(i)\approx\ln i+0.5772$, and the score $2^{-\mathbb E[h(x)]/c(n)}$ is close to 1 for anomalies and well below 0.5 for ordinary points (Liu, Ting and Zhou, 2008). Each tree is grown on a small subsample (256 points in the original paper), which keeps the cost low and, perhaps surprisingly, helps, since large samples let dense clusters of anomalies mask one another. The method sees only axis-aligned sparsity in the features it is given, so an attack that is unusual only in a combination of features, or only in the graph, needs features that express that combination.

## Adversarial dynamics

Fraudsters adapt. They **probe thresholds** by submitting variations (amounts just below a limit, slightly different device configurations) and observing which succeed; they **manipulate features** that are cheap to change (user agent, email domain, shipping name) and keep those that are expensive (account age, payment history, device reputation); they **poison** training data by creating accounts that behave legitimately for months before attacking, or by generating false reports; and they **extract** the model's behaviour through its decisions. Defences follow from the economics of the attacker. **Robust features** are those that cost the attacker time or money to fake. **Opaque decisions** reveal little: generic decline reasons, no explanation of which signal triggered, and some randomization of thresholds and challenges near the boundary make probing slower. **Layered defences** (rules, several models, graph signals, review) force the attacker to evade all of them. **Fast response** with kill switches and frequent retraining shortens the window in which a new attack pays. **Retraining hygiene** protects against poisoning: labels from untrusted sources are weighted by trust, and training data is checked for coordinated patterns. Explanations shown to investigators must not leak to attackers.

### Adversaries as a leader–follower game

The adaptation described above can be modelled. The defender commits to a model; the attacker observes its effects and responds by changing the features of fraudulent attempts where doing so is cheap, subject to the attack still working. This is a leader–follower (Stackelberg) game in the sense of Brückner and Scheffer (2011), and Dalvi et al. (2004) gave an early formulation of adversarial classification along these lines. Its practical content is a distinction between **cheap** features, which an attacker controls at little cost (user agent, email domain, the pattern of a shipping name, the hour of the attempt), and **costly** features, which require time or money to change (account age, payment history, device reputation built over months, a real delivery address). A model fitted to historical data weights features by how well they separated fraud in the past, and cheap features often separated it best, because attackers had not yet needed to hide them. After deployment the attacker's best response is to copy legitimate values for exactly those features.

The laboratory makes the consequence concrete with three cheap features that separate fraud strongly before deployment and two costly ones that separate it less. A logistic model on all features has a recall of 0.711 at a 1% false-positive rate on held-out pre-deployment data, and 0.038 once attackers copy legitimate cheap-feature values; a model on costly features only has a recall of 0.146 before and 0.145 after; a model trained with augmented fraud examples whose cheap features were resampled from legitimate traffic (an anticipated best response) has 0.612 before and 0.091 after, with its cheap-feature weights reduced from about 1.5 to about 0.57. The offline metric of the first model is therefore a poor guide to its deployed value against an adaptive attacker, while the robust model looks weak offline. No model dominates: the cheap features still catch unsophisticated attackers, who are numerous. The design consequences are to know which features are cheap, to evaluate models on simulated best responses as well as on history, to keep weight on costly features, to retrain quickly when the cheap features' separation decays, and to avoid exposing exact decision boundaries (explanations and decline reasons are part of the attack surface).

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
# Attackers move cheap features. Three cheap features (user agent, email domain, shipping-name pattern)
# separate fraud strongly before deployment; two costly features (account age, payment history) separate it
# less. After deployment the attackers copy legitimate values for the cheap features.
# Models: (A) all features; (B) costly features only; (C) all features, trained with augmented fraud copies
# whose cheap features are resampled from legitimate traffic (an anticipated best response).
am_rng = np.random.default_rng(8104)
def am_data(n, fraud_rate, attacked):
    y = am_rng.random(n) < fraud_rate
    cheap = am_rng.standard_normal((n, 3)); costly = am_rng.standard_normal((n, 2))
    if not attacked: cheap[y] += 1.5
    costly[y] += 0.9
    return np.c_[cheap, costly], y
def am_recall_at(model, X, y, cols, fpr=0.01):
    s = model.predict_proba(X[:, cols])[:, 1]
    thr = np.quantile(s[~y], 1 - fpr); return np.mean(s[y] > thr)
Xtr, ytr = am_data(200_000, 0.02, attacked=False)
Xbefore, ybefore = am_data(200_000, 0.02, attacked=False)
Xafter, yafter = am_data(200_000, 0.02, attacked=True)
all_cols, costly_cols = [0, 1, 2, 3, 4], [3, 4]
A = LogisticRegression(max_iter=1000).fit(Xtr, ytr)
B = LogisticRegression(max_iter=1000).fit(Xtr[:, costly_cols], ytr)
aug = Xtr[ytr].copy(); aug[:, :3] = Xtr[~ytr][am_rng.integers(0, (~ytr).sum(), len(aug)), :3]
C = LogisticRegression(max_iter=1000).fit(np.r_[Xtr, aug], np.r_[ytr, np.ones(len(aug), bool)])
for name, m, cols in [("A all features", A, all_cols), ("B costly only", B, costly_cols),
                      ("C augmented", C, all_cols)]:
    print(f"{name:15s}: recall at 1% FPR before attack {am_recall_at(m, Xbefore, ybefore, cols):.3f}, "
          f"after {am_recall_at(m, Xafter, yafter, cols):.3f}; cheap-feature weights {np.round(m.coef_[0][:3], 2) if len(cols) == 5 else '-'}")
```

## Human review

Manual review is the most expensive and most informative component. **Queue prioritization** orders cases by expected loss averted per review minute and respects SLAs (an order held for review cannot wait days). **Investigator decisions are biased**: reviewers see the model's score and tend to agree with it, and their labels reflect what they were shown, so review outcomes used as training labels inherit the model's biases. Blind review of a random sample, rotating reviewers, and measuring inter-reviewer agreement mitigate this. **Active learning** sends uncertain cases and cases where models disagree to review, which improves the model fastest, but these cases are not representative, so a separate random sample is reviewed for unbiased measurement of precision and recall ("exploration review" versus "exploitation review"). **Abstention**, routing uncertain cases to review rather than deciding automatically, is the main use of uncertainty estimates.

### Practice with a fixed review budget

A review team can inspect 100 cases per day. On fully matured samples of ten matched days, model A's top 100 cases per day included 155 confirmed fraud cases in total and model B's included 170. The corresponding precision at the review budget is $`155/1000=15.5\%`$ and $`170/1000=17\%`$. This comparison keeps workload fixed. To compare harm prevented, also check whether intervention was possible in time and estimate how much loss could be prevented. Review cost and benign customer delays belong in the same decision.

Today there are only seven confirmed cases. A recent drop in confirmations could reflect fewer fraud attempts, more delayed labels, or a review backlog. Log when a case entered the queue, when it was reviewed, and when its final outcome became available. Estimate precision on cohorts with the same label follow-up. If only flagged cases receive labels, take a small random audit sample from the rest under the same privacy and review rules. Otherwise the historical labels cannot estimate how much fraud each model would miss.

### Compare review policies at the same staffing level

A review team can take 100 cases each day. Two policies each fill all 100 slots on the same mature, independently adjudicated evaluation cohort. Policy A would send 30 confirmed fraud cases and 70 legitimate purchases. Policy B would send 25 confirmed fraud cases and 75 legitimate purchases. Assume reviewers catch every confirmed fraud case in this example. Each captured case from A carries 8 dollars of avoidable loss, and each from B carries 16 dollars. Reviewing a legitimate purchase causes an estimated 1 dollar of friction. Review labor is the same in both policies.

Policy A would save $30\cdot8-70=170$ dollars net. Policy B would save $25\cdot16-75=325$ dollars net. A catches more cases. B prevents more loss under the assumed costs, and it inconveniences five more legitimate purchasers. If the business caps those inconvenienced purchases at 72 per day, only A satisfies that constraint on the example. If reviewers miss some fraud cases or save only part of the loss, substitute the expected avoidable loss after review for the full transaction amount. Compare the same 100-slot budget throughout.

In deployment, labels come back slowly and may be much easier to observe on reviewed transactions. Evaluate with a mature holdout and independent outcome review, or disclose where the effect cannot be identified. Break legitimate-case burden out by product and customer cohorts and monitor review wait time. A fixed slot count can still conceal long waits or a shift in whom the policy affects.

## The real-time decision path

A payment authorization has a budget of perhaps 50–100 ms for the fraud decision within the checkout flow. A typical allocation is 15 ms to fetch entity features and velocity counters (with atomic increments), 10 ms for graph and device lookups, 5 ms for model scoring, 5 ms for rules and the decision policy, and the remainder for network and logging. Every decision is logged with its inputs, scores, rule hits, model and policy versions, and the action, for later labelling, audit, and dispute handling (**decision versioning**).

**Degraded modes** are designed in advance (Chapter 77). If the model service times out, a fallback rule set decides; if velocity features are unavailable, the policy becomes more conservative for large amounts and lenient for small ones; if everything fails, the business chooses between failing open (approve and accept fraud risk) and failing closed (decline and lose sales), usually with amount thresholds. **Hot-key attacks** (one card or merchant targeted by a flood of transactions) can overload a single partition of the counter store and must be rate-limited upstream. Abuse at the scale of denial-of-service (credential stuffing, card testing bots) is handled by rate limiting and bot detection in front of the model.

## Evaluation without leakage

Fraud evaluation must use **temporal splits**, train on the past and test on the future, with a gap for label maturity; random splits leak future patterns and inflate metrics. **Entity leakage** occurs when the same card, account or device appears in training and test, letting the model memorize identities; **ring leakage** occurs when members of the same fraud ring are split across sets. Splits by entity and connected component prevent both. **Zero-day evaluation** holds out an entire attack type from training to measure how well the system generalizes to new attacks, which is what matters most against adaptive adversaries. Metrics are cost-weighted and segmented by amount, merchant, region and attack type, and decisions are evaluated, not only scores: the expected cost of the full policy with its thresholds and review capacity.

## Specific abuse types

**Account takeover** uses stolen credentials to access legitimate accounts; signals are login behaviour (new device, new location, impossible travel, password reset followed by changes to contact details), and the response is step-up authentication and session risk scoring throughout the session, not only at login. **Synthetic identity fraud** builds fictitious identities from combinations of real and fake information, nurtures them into good standing, and then "busts out"; detection relies on identity graph inconsistencies and long-horizon behaviour. **Promotion abuse** creates many accounts to claim sign-up bonuses or coupons; device and graph features catch shared infrastructure. **Friendly fraud** (a genuine customer disputing a legitimate charge) is labelled as fraud by chargebacks but has different features and remedies. A **fraud taxonomy** matters for modelling: one model per type, or a multi-task model with type-specific heads, usually outperforms a single undifferentiated model, and type-specific thresholds and actions follow.

## Content moderation

Content moderation decides what users may post and see on a platform. Its decisions are policy enforcement, and policy comes first: a **taxonomy** of violation types (violent extremism, child safety, hate speech, harassment, sexual content, self-harm, misinformation, spam, scams, intellectual property) with written definitions, examples and edge cases, different severity levels, and different actions per type and severity: **remove**, **downrank or reduce distribution**, **age-restrict**, **add a warning or label**, **send to human review**, or **escalate** to specialist teams and, for some categories, to authorities as required by law.

**Detection** combines several mechanisms. **Hash matching** detects re-uploads of known violating content with perceptual hashes (robust to resizing and re-encoding) checked against shared industry databases, which is precise and essential for the most severe categories. **Classifiers** for each policy area operate on text, images, video, audio and their combination, and on account and behavioural signals (new accounts posting links rapidly). **Language-model classifiers** that read the written policy and judge content against it have become effective for nuanced categories and new policies, since the policy text can be updated without collecting a new labelled dataset; they are costly, so they run on content flagged by cheaper models or on high-reach content. **User reports** are a crucial reactive signal, prioritized by reporter reliability and content reach.

**Timing and reach.** Content can be checked before publication (blocking upload for high-confidence severe violations), immediately after (removal within minutes), or as it gains reach (re-checking when a post starts to go viral, since harm scales with views). Prioritizing review by predicted harm times predicted reach focuses resources where they prevent the most exposure.

**Measurement.** The standard metric is **prevalence**: the fraction of content views that are of violating content, estimated by human review of a random sample of views. Because violations are rare, simple random sampling needs very large samples for precision, so sampling is **stratified** by classifier score, oversampling likely violations and reweighting by sampling probabilities, which the laboratory shows reduces variance substantially. Prevalence measures what users experience, unlike counts of removals, which rise when detection improves and when violations increase. Precision of automated removals is measured by reviewing a sample of removals, and **appeals** let users contest decisions, providing both a remedy and labels on false positives.

**Constraints.** Moderation spans hundreds of languages, many with little labelled data, so multilingual models and language-specific evaluation are needed. Adversaries evade with obfuscated text (character substitutions, embedding text in images, coded language), which requires robust models and fast updates. **Reviewer wellbeing** is a real constraint for the most disturbing categories: blurring, limits on exposure, and automation of the clearest cases reduce harm to reviewers. Decisions must be consistent, explainable to users in terms of the policy, and reported in transparency reports, and legal requirements (such as notice-and-action and statements of reasons in some jurisdictions) shape the system.

### Designing the prevalence sample: Neyman allocation

Stratified prevalence estimation has an optimal design. Split the population of views into strata $h$ by classifier score, with population shares $W_h$, violation rates $p_h$ and within-stratum standard deviations $S_h=\sqrt{p_h(1-p_h)}$, and review $n_h$ randomly chosen views in each. The stratified estimator $\hat\pi=\sum_hW_h\hat p_h$ is unbiased, with variance $\sum_hW_h^2S_h^2/n_h$ (ignoring the finite-population correction). Minimizing it subject to $\sum_hn_h=n$ with a Lagrange multiplier gives $n_h\propto W_hS_h$, **Neyman allocation**, and the minimum variance

```math
\mathrm{Var}_{\text{Neyman}}(\hat\pi)=\frac{\big(\sum_hW_hS_h\big)^2}{n},\qquad\text{against}\qquad\frac{\sum_hW_hS_h^2}{n}\ \text{(proportional)}\quad\text{and}\quad\frac{\pi(1-\pi)}{n}\ \text{(simple random)}.
```

By the Cauchy–Schwarz inequality, Neyman is never worse than proportional allocation, which is never worse than simple random sampling, and the gain is largest when violations concentrate in small, high-score strata, which is the usual case. For the strata of Exercise 81.3 (shares 0.9, 0.09, 0.009 and 0.001 with rates 0.0005, 0.01, 0.1 and 0.5, prevalence 0.00275), the variance per review is 0.00274 for simple random sampling, 0.00240 for proportional allocation and 0.00104 for Neyman allocation, so simple random sampling needs 2.6 times as many reviews for the same precision; Neyman puts 62% of the reviews in the bottom stratum and 1.5% in the top one, far more than its 0.1% share of views. The rates $p_h$ are unknown when the sample is designed, so the allocation uses pilot or historical estimates, and a wrong pilot loses efficiency but never introduces bias, since the estimator weights each stratum by its known share; the third laboratory block allocates exactly this way from an independent historical pilot and reports the variance ratio it achieves. Two cautions apply. Each stratum needs a minimum sample so that a stratum whose pilot rate was zero is still measured, and the strata must be defined by scores frozen before sampling, since strata defined after seeing labels bias the estimate.

```python
import numpy as np
# Neyman allocation for the strata of Exercise 81.3: variance per review under three designs.
na_W = np.array([0.9, 0.09, 0.009, 0.001]); na_p = np.array([0.0005, 0.01, 0.1, 0.5])
na_S = np.sqrt(na_p * (1 - na_p)); na_pi = na_W @ na_p
print(f"prevalence {na_pi:.5f}; variance x n: simple random {na_pi * (1 - na_pi):.5f}, "
      f"proportional {na_W @ na_S**2:.5f}, Neyman {(na_W @ na_S)**2:.5f}; "
      f"Neyman shares of reviews {np.round(na_W * na_S / (na_W @ na_S), 3)}")
```

### Research state, 2023–2026

Two developments change how these systems are built. First, **language models as policy classifiers**: instruction-tuned safety classifiers such as Llama Guard (Inan et al., 2023) classify prompts and responses against a taxonomy given in the input, so a new policy category can be added by editing the taxonomy rather than collecting a new labelled set, and Firooz et al. (2025) report that reinforcement learning with verifiable or judge-based rewards turns general models into policy-aligned moderation classifiers whose accuracy improves smoothly with data and rollouts before saturating, with the largest gains on tasks that need policy reasoning (both from the abstracts). In a system these models are expensive, so they sit behind cheap classifiers in a cascade, run on the uncertain or high-reach slice, and are evaluated with the same prevalence, precision and appeal-overturn measurements as any other classifier; their errors under adversarial obfuscation and across languages must be measured, not assumed. Second, **graph and sequence models over entity histories** have become standard for fraud rings and account takeover; their evaluation pitfalls (ring leakage, labels of neighbours that arrive after the decision) are those described in "Evaluation without leakage", and their adversarial weak point is that edges are cheap to create, so graph features must be weighted by how costly the linking evidence is to forge.

## Worked design: a real-time payment fraud platform

*Framing.* Decide approve, challenge, review or decline for every payment on a large marketplace, minimizing expected fraud losses plus false-decline costs plus friction and review costs, within 50 ms at p99.

*Scale.* Five thousand payments per second at peak; 0.2% fraud by count, a larger share by value; labels mature in 90 days; 2,000 reviewer-hours per day.

*Architecture.* An authorization request enters the risk service, which atomically increments and reads velocity counters per card, account, device, IP and email in a strongly consistent online store; fetches account history aggregates, device reputation, and precomputed graph features and embeddings; evaluates rules (sanctions, block lists, attack-specific kill switches); scores with a gradient-boosted model per fraud type plus a sequence model over the account's recent events, combined in a calibrated ensemble; and applies a cost-based policy with amount-dependent thresholds, exploration (a small random approval sample in the decline region with logged propensities), and review-queue admission by expected loss averted. Decisions and full context are logged.

*Learning.* Weekly retraining on matured labels with recency weighting, early weak labels as auxiliary tasks, propensity-weighted exploration data for the declined region, temporal and component-based splits, and zero-day holdouts by attack type. Graph features and embeddings recomputed hourly. Rules reviewed monthly.

*Monitoring.* Score distributions and decline rates by merchant and region, rule-hit spikes, review queue composition, early weak-label rates, calibration on matured cohorts, and change-point detection on population-level signals.

*Failure modes.* Model timeout leads to a rule-based fallback with amount thresholds; counter-store outage triggers the conservative policy; a new attack is countered first with a kill-switch rule, then with retraining.

## Worked design: harmful-content detection for a social platform

*Framing.* Reduce the prevalence of violating content in user views across policy areas, with high precision for automated removals, a fast path for the most severe categories, and fair treatment with appeals.

*Architecture.* At upload, hash matching against known-content databases, a fast multimodal classifier for severe categories (blocking or holding high-confidence cases), and a spam and account-risk model. After publication, per-policy classifiers on text, image, video frames and audio transcripts produce scores; content is ranked into review queues by predicted severity times predicted reach; distribution is reduced for borderline content pending review; content gaining reach is re-scored. A policy-reading language-model classifier handles nuanced categories on flagged content. Reviewers label within guidelines with consistency checks; decisions are enforced with notices and appeal routes.

*Measurement.* Prevalence per policy area by stratified sampling of views; precision of automated actions by sampled review; appeal overturn rates; latency from upload to action; per-language and per-region breakdowns.

*Learning.* Classifiers retrained on reviewed content, appeal outcomes, and adversarially augmented examples (obfuscations), with evaluation on held-out recent data and red-team sets.

## A complete design interview: payment risk with delayed labels

The following is a synthetic 55-minute interview. Its numbers are design inputs for reasoning, not claims about a real payment provider. Read the prompt, pause before each model answer and draw your own architecture. The interviewer changes constraints because a design that works only for its initial happy path is incomplete.

### Minutes 0–7: define the action and its consequences

**Interviewer.** We process 12 million payment attempts daily. Design an ML system that reduces fraud. The risk response must arrive within 60 ms at p99, and there are delayed chargebacks.

**Candidate.** I would first clarify which actions the risk system controls: allow, decline, step up authentication, or send to review; whether payment authorization can wait for review; what counts as fraud loss; and the cost of blocking a legitimate payment. I would distinguish fraud prediction from the decision policy. A label like “eventually charged back” is useful only if its definition, observation horizon and operational meaning match the decision.

Assume authorization must be synchronous, manual review cannot hold the initial response, and the system may allow, decline or require a challenge. Review is a separate asynchronous action that informs follow-up or future policy. The primary outcome is expected net loss per eligible payment, including fraud loss, legitimate-customer friction and the cost of challenges. Guardrails include latency, availability, approval rate and severe false-decline slices. A single AUC does not specify the policy or the economic trade-off.

For a simplified binary allow/decline decision, suppose fraud probability is $p$, allowing fraud costs $L$, and declining a legitimate attempt costs $C$. Expected allow cost is $pL$ and decline cost is $(1-p)C$. Decline when $p>C/(L+C)$. With $L=100$ and $C=5$, the threshold is $5/105\approx.0476$. The numbers must include recoveries and costs under the chosen horizon. A probability calibrated on transactions rather than monetary exposure may not be enough when amounts differ; use amount-dependent losses or model expected loss directly.

**Interviewer.** Why not rank by transaction amount times fraud probability and block the largest values?

**Candidate.** That can rank expected fraud loss from allowing, but it omits the legitimate-block cost, challenge options and hard action constraints. For the binary policy, use the difference in expected cost between actions. If blocked fraud still has a processing cost or the customer can complete a legitimate transaction through a challenge, change the action cost matrix. Ranking and thresholding follow the decision objective; they are not universal functions of the predicted probability.

### Minutes 7–15: size the synchronous path

The daily average is $12\times10^6/86400\approx138.9$ attempts/s. Assume peak traffic is eight times that value, about 1,111/s, and choose a 1,200/s sizing point. Capacity needs a measured service-time distribution and failure reserve. If a ranker process sustains 100 requests/s under the required batch and feature contract, 12 processes is merely the saturation arithmetic. Targeting 60% utilization gives 20 processes before reserve; a regional-failure design needs more or an explicitly degraded service.

Allocate illustrative sequential budgets: request/authentication validation 5 ms, feature resolution 15 ms, model scoring 10 ms, policy application 5 ms and network/serialization margin 10 ms. The sum is 45 ms, leaving 15 ms of slack inside the 60 ms deadline. These allocations are not a proof of p99. If five budgeted stages each exceed their budget with probability at most .002, the union bound gives at most .01 for any component-budget violation; real end-to-end measurements must also include queues and omitted dependencies.

The critical path should not fan out to a dozen optional services without bounds. Fetch a compact required state from a local online store, parallelize independent lookups with a shared absolute deadline, and stop launching work that cannot finish usefully before the response. Remote embedding calls or graph traversals need a precomputed bounded feature or a separate slow path. Feature freshness and model latency are tracked separately. A zero default after a missing purchase-history lookup can make a high-history account look new; encode missingness and choose a fallback model whose training included that condition.

**Interviewer.** The feature store times out. Do you fail open or closed?

**Candidate.** I would specify behavior per action risk and business constraint, not make one blanket choice. For a bounded low-risk class, a validated fallback using request-local features may be appropriate. For a high-liability transaction, challenge or decline may be required. The authorization policy must still run. Log the degradation reason and compare fallback outcomes separately; otherwise a model-quality dashboard can hide an infrastructure incident. Capacity planning must include the failure traffic that falls back to another dependency.

### Minutes 15–25: reconstruct the information available at decision time

Each attempt receives a durable decision identifier. The decision log records event time, processing/availability time, amount/currency, permitted entity identifiers, feature versions or reconstructable state, missingness, model bundle, score, action and policy version. Challenge and authorization outcomes, refunds, chargebacks and review decisions arrive as separate events. Retries of the same operation are deduplicated by a defined idempotency key; two distinct attempts by the same card are not automatically duplicates.

A point-in-time feature join uses what was available to the risk decision. A chargeback received today for a purchase last month cannot become a feature of that last-month decision merely because its event timestamp is old. The dataset manifest pins extraction cutoff, label maturity, transformations, revisions, deletion eligibility and split membership. Train/validation splits are forward in time, with additional entity restrictions for evaluating cold identities and leakage. Graph features must use edges available before the decision, not the eventual fraud ring reconstructed after investigation.

Suppose the target is confirmed fraud within 60 days and operational ingestion can lag two days. A binary cohort needs 62 days of maturity under that simplified convention. Newer rows are not completed negatives. Survival modeling or carefully validated positive-unlabeled methods can use partial information, but only under an observation model; neither supplies missing ground truth by naming a method. Run an evaluation on fully mature, representative cohorts even when the training method uses incomplete follow-up.

**Interviewer.** We only observe chargebacks for allowed payments. Can you train a decline policy from those labels?

**Candidate.** The labels are selected by the historical action. Declined attempts do not reveal the outcome that allowing would have produced. Record historical policies and randomized action probabilities where deliberate exploration is permitted, but do not claim that ordinary supervised evaluation identifies a new policy's loss on never-allowed cases. Use limited controlled exploration within a specified low-risk region, challenge outcomes, reviewed cases and sensitivity analysis. Human review is itself selected and imperfect; a review decision is a different label source, with its own delay and error.

### Minutes 25–35: models, calibration and a scarce review budget

Start with a calibrated tree-based model over transaction, account, merchant and velocity features, compared with a transparent rule baseline. Graph representations and sequence models are justified only by measured incremental value under leakage-safe splits and acceptable serving cost. Keep label and policy versions explicit. A model can improve ranking while becoming worse at the expected-cost threshold if calibration changes near that threshold.

If a negative sample is retained with probability $s_0$ and a positive with probability $s_1$, sampling changes class odds. Under class-dependent sampling that is otherwise independent of features,

```math
\frac{p_{\mathrm{sample}}(x)}{1-p_{\mathrm{sample}}(x)}
=\frac{s_1}{s_0}\frac{p_{\mathrm{population}}(x)}{1-p_{\mathrm{population}}(x)}.
```

Thus population odds are sample odds times $s_0/s_1$. This correction does not cover arbitrary hard-negative sampling or a changing observation policy. Evaluate calibration on the intended population or use an estimator with the correct selection weights. A balanced training set does not imply a 50% deployment prevalence.

Assume 30 reviewers each resolve an average of six cases per hour. Raw review capacity is 180 cases/hour. At a target utilization of 70%, admit at most 126/hour on average under that service model, before absenteeism, bursts and case complexity. This is not a p99 waiting-time guarantee. A queue needs deadlines, priority aging, reassignment after worker failure and a policy for cases that become stale. The synchronous payment response cannot wait behind that queue.

Choose cases by expected incremental decision value after accounting for review accuracy and the actions review can still change. A high fraud score is not sufficient: if the action is already certainly decline and review cannot change it, review may have little operational benefit. Reserve a portion of capacity for uncertainty reduction or random audit if that is part of the measurement objective, and keep that sampling probability for later analysis. Pure highest-score review systematically hides low-score errors.

### Minutes 35–45: deployment, feedback and attacks

The release unit includes model, feature schema, categorical vocabularies, calibration, thresholds and policy rules. Shadow the new bundle to verify features, outputs and latency. A shadow model that would decline more cannot directly reveal those changed actions' economic effects. A bounded canary and controlled experiment measure actual policy outcomes, with predeclared guardrails and mature follow-up. Treat interim challenge rate, fraud alerts and approval rate as proxies; they do not replace delayed net loss.

An attacker reacts to the policy. Features based on short-time velocity can be bypassed by spreading attempts across identities, while device/network features can penalize legitimate shared infrastructure. Monitor slices and policy changes, use rate controls and linkage evidence, and restrict access to explanations that expose exact thresholds. The candidate should still be able to explain model behavior and false declines to authorized reviewers. Internal observability and external disclosure have different audiences.

Reweighting the next training set from new approved transactions changes its population. Keep a stable audit sample, track the mix of allowed/declined/challenged actions and distinguish changing fraud prevalence from changing observation. Retraining on the latest convenient labels can create a feedback loop that makes the model look better precisely because it stops observing the difficult cases.

### Minutes 45–55: incident diagnosis and an explicit rollback

**Interviewer.** A new model reduces measured fraud rate by 20%, but revenue falls and customer complaints rise. What do you do first?

**Candidate.** Check exposure and denominators: a lower fraud fraction among approved payments may come from declining many legitimate payments. Inspect actual policy changes, the population eligible for each action and score/calibration slices near thresholds. Compare model, schema, currency conversion and calibration versions. Reconstruct several decisions before retraining. The simplest hypothesis may be a currency-unit defect or a missing-feature fallback, not a change in fraud behavior.

Rollback restores the complete compatible bundle. Keep the old bundle's feature path available, and validate that required current features can still be resolved. If the feature schema was changed destructively, switching only the model pointer is not a complete rollback. For a regional incident, use the tested local fallback and control load redistribution; a shared upstream identity outage can defeat apparently independent regions.

The final design has separate paths for synchronous decision, immutable logs, delayed-label assembly, training/evaluation, model publication, asynchronous review and auditing. It specifies what is measured, what is assumed and which failure states remain useful. The interview can end with an architectural diagram, a capacity table, a decision-cost equation and one reconstructed example. Those artifacts make the answer reviewable and expose unsupported assumptions.

### Numerical checks for the interview

```python
import math

p81_average = 12_000_000/86400
assert math.isclose(p81_average, 138.88888888888889)
assert math.ceil(1200/(100*.6)) == 20
p81_threshold = 5/(100+5)
assert math.isclose(p81_threshold, 1/21)
# A balanced case-control sample is not a balanced deployment population.
p81_sample_probability = .5
p81_s0, p81_s1 = .01, 1.0
p81_population_odds = p81_sample_probability/(1-p81_sample_probability)*p81_s0/p81_s1
p81_population_probability = p81_population_odds/(1+p81_population_odds)
assert math.isclose(p81_population_probability, 1/101)
assert math.isclose(30*6*.7, 126)
# Compare the actual two-action costs on both sides of the threshold.
for p81_p in [.01, .1]:
    p81_allow = p81_p*100
    p81_decline = (1-p81_p)*5
    assert (p81_decline < p81_allow) == (p81_p > p81_threshold)
print('Fraud decision threshold, selected-class odds, capacity and review arithmetic: pass')
```

**Exercise 81.P1 (bad success metric).** Fraud losses per approved payment fall while the number of approved payments falls sharply. Is that sufficient evidence of product improvement? **Solution.** No. The decision policy changed the denominator and may have excluded legitimate business. Compare net outcomes per eligible attempt, approval and challenge rates, mature fraud losses and customer-cost guardrails. State the randomized policy estimand and observation assumptions.

**Exercise 81.P2 (review labels).** A reviewer labels only high-score cases. Can accuracy on reviewed cases estimate population accuracy directly? **Solution.** No. The sample is selected by the model and queue policy. A representative audit sample or justified selection weights with support are needed. Review quality itself also needs assessment; a reviewer label is an observation from a process, not automatic ground truth.

**Exercise 81.P3 (fractional capacity).** Review arrivals average 170/hour and 30 reviewers resolve six/hour each. Why can the queue still be operationally unacceptable? **Solution.** Nominal capacity 180/hour leaves about 94.4% utilization before variability, breaks and outages. Bursty arrivals and long cases can produce large waits. Mean stability under an idealized model does not establish a deadline target. Add reserve, admission and a measured queue model.


## Implementation laboratory

The laboratory compares review-queue orderings, shows the value of graph features for rings, reduces the variance of prevalence estimates with stratified sampling, and contrasts supervised and anomaly detection on a novel attack.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(13)

# 1. Review queue: order by probability vs by expected loss averted (p * amount), capacity 2,000.
n = 200_000
amount = rng.lognormal(3.5, 1.2, n)
p = np.clip(rng.beta(0.3, 40, n) * (1 + 0.3 * (amount > 300)), 0, 1)       # model's calibrated fraud probability
fraud = rng.random(n) < p
capacity = 2_000
for name, key in [("by probability", p), ("by expected loss", p * amount)]:
    queue = np.argsort(-key)[:capacity]
    caught = (fraud[queue] * amount[queue]).sum()
    print(f"{name:17s}: fraud cases caught {fraud[queue].sum():4d}, fraud dollars caught {caught:10.0f}")
```

```python
# 2. Fraud rings: accounts sharing devices; per-account features alone vs adding graph features.
n_acc = 30_000
device = rng.integers(0, 25_000, n_acc)                         # legitimate accounts mostly have own devices
ring = np.zeros(n_acc, bool)
for r in range(150):                                            # 150 rings of 8 accounts sharing 2 devices
    members = rng.choice(n_acc, 8, replace=False); ring[members] = True
    device[members] = 25_000 + 2 * r + rng.integers(0, 2, 8)
fraud = ring & (rng.random(n_acc) < 0.9) | (~ring & (rng.random(n_acc) < 0.002))
age = np.where(ring, rng.exponential(20, n_acc), rng.exponential(200, n_acc))   # ring accounts are newer, but so are many legit ones
spend = rng.lognormal(4, 1, n_acc)
own = np.column_stack([np.log1p(age), np.log(spend)])
shared = np.bincount(device)[device]                            # accounts on the same device
train_mask = rng.random(n_acc) < 0.5
# neighbour fraud rate from training labels only (no label leakage from test accounts)
dev_fraud = np.bincount(device[train_mask], weights=fraud[train_mask], minlength=device.max() + 1)
dev_count = np.bincount(device[train_mask], minlength=device.max() + 1)
neigh = (dev_fraud[device] - fraud * train_mask) / np.maximum(dev_count[device] - train_mask, 1)
graph = np.column_stack([own, shared, neigh])
for name, X in [("account features", own), ("+ graph features", graph)]:
    m = HistGradientBoostingClassifier().fit(X[train_mask], fraud[train_mask])
    print(f"{name:17s}: test AUC {roc_auc_score(fraud[~train_mask], m.predict_proba(X[~train_mask])[:, 1]):.3f}")
```

```python
# 3. Fixed current review budget; operational allocation uses independent past labels.
n = 1_000_000
score = rng.beta(0.5, 20, n)
probability = np.clip(3 * score ** 2, 0, 1)
violating = rng.random(n) < probability
budget, reps = 2_000, 300
edges = np.quantile(score, [0, .9, .99, .999, 1.])
strata = np.searchsorted(edges[1:-1], score)
members = [np.flatnonzero(strata == h) for h in range(4)]
W = np.array([len(x) / n for x in members])

def review_allocation(sd):
    # At least two per stratum; largest remainders make the integer budget exact.
    raw = (budget - 8) * W * sd / (W @ sd)
    allocation = 2 + np.floor(raw).astype(int)
    remainder = budget - allocation.sum()
    allocation[np.argsort(-(raw - np.floor(raw)))[:remainder]] += 1
    assert allocation.sum() == budget
    assert all(2 <= allocation[h] <= len(members[h]) for h in range(4))
    return allocation

oracle_sd = np.array([violating[ix].std(ddof=1) for ix in members])
oracle_allocation = review_allocation(oracle_sd)
# Separate historical pilot: 400 old outcomes per stratum, generated independently
# of every current violating flag. Stationarity across these periods is assumed.
pilot_per_stratum = 400
pilot_rates = []
for h in range(4):
    historic_ix = rng.choice(members[h], pilot_per_stratum, replace=False)
    historic_labels = rng.random(pilot_per_stratum) < probability[historic_ix]
    pilot_rates.append((historic_labels.sum() + .5) / (pilot_per_stratum + 1))
pilot_rates = np.array(pilot_rates)
operational_allocation = review_allocation(np.sqrt(pilot_rates * (1-pilot_rates)))

srs, oracle_estimates, operational_estimates = [], [], []
for _ in range(reps):
    srs.append(violating[rng.choice(n, budget, replace=False)].mean())
    for allocation, output in [(oracle_allocation, oracle_estimates),
                               (operational_allocation, operational_estimates)]:
        output.append(sum(W[h] * violating[rng.choice(members[h], allocation[h],
                                                    replace=False)].mean()
                          for h in range(4)))

# Exact finite-population variances are evaluation quantities, not allocation inputs.
srs_variance = (1-budget/n) * violating.var(ddof=1) / budget
def design_variance(allocation):
    return sum(W[h]**2 * (1-allocation[h]/len(members[h])) *
               oracle_sd[h]**2 / allocation[h] for h in range(4))

def mc_ratio_interval(values, baseline):
    # Uncertainty of this finite Monte Carlo variance-ratio measurement only.
    samples = rng.integers(0, reps, size=(500, reps))
    ratios = np.var(np.asarray(values)[samples], axis=1, ddof=1) / np.var(
        np.asarray(baseline)[samples], axis=1, ddof=1)
    return np.quantile(ratios, [.025, .975])

print(f"true prevalence {violating.mean():.4%}; historical labels {4*pilot_per_stratum}; "
      f"current labels per replicate {budget}")
for label, allocation, estimates in [
    ('oracle (evaluation ceiling)', oracle_allocation, oracle_estimates),
    ('independent historical pilot', operational_allocation, operational_estimates)]:
    print(label, allocation.tolist(), 'exact variance ratio',
          design_variance(allocation)/srs_variance, 'MC ratio',
          np.var(estimates, ddof=1)/np.var(srs, ddof=1),
          'MC bootstrap interval', mc_ratio_interval(estimates, srs))

```

```python
# 4. Supervised vs anomaly detection on a known attack and a novel one.
def make(n, attack=None):
    X = rng.normal(size=(n, 6)); y = np.zeros(n, bool)
    k = n // 100
    if attack == "known":
        X[:k, 0] += 3; X[:k, 1] += 2; y[:k] = True
    if attack == "novel":
        X[:k, 4] -= 3; X[:k, 5] += 3; y[:k] = True
    return X, y
Xtr, ytr = make(50_000, "known")
sup = HistGradientBoostingClassifier().fit(Xtr, ytr)
iso = IsolationForest(random_state=0).fit(Xtr[~ytr])
for attack in ["known", "novel"]:
    X, y = make(20_000, attack)
    print(f"{attack:5s} attack: supervised AUC {roc_auc_score(y, sup.predict_proba(X)[:, 1]):.3f}, "
          f"isolation forest AUC {roc_auc_score(y, -iso.score_samples(X)):.3f}")
```

The queue experiment shows that ordering by expected loss catches fewer fraud cases (84 against 174) but nearly three times the fraud dollars, because it spends review time on large transactions. In this seeded fixture, adding device-sharing and neighbour-fraud features raises AUC from about 0.87 to 0.96. The random account split permits test accounts to share devices with labeled training accounts and assumes those labels were already available at decision time. It illustrates useful evidence in a partly observed network; it does not demonstrate generalization to previously unseen rings. Evaluate a time-respecting component holdout for that target, and reconstruct graph features from information available before each decision. The prevalence laboratory now separates an oracle allocation, which sees current labels only for an evaluation ceiling, from an operational allocation learned from 1,600 independent historical pilot labels. Both use exactly 2,000 current reviews. The historical labels are an additional stated resource; a same-period pilot would have to be charged against the current budget. Exact finite-population variance ratios and Monte Carlo uncertainty are printed rather than a universal budget-doubling claim. Poor pilot estimates or changing prevalence can degrade allocation; equal allocation across very unequal strata can also waste reviews. The supervised model excels on the attack it was trained on (AUC 0.99) and is no better than chance on the novel one (0.48), where the isolation forest, which never saw either attack, still ranks attacks above normal traffic: the reason anomaly detection belongs in the system despite its low precision.

## Interview questions with model answers

**"Why not use a 0.5 threshold on the fraud score?"** The optimal threshold depends on the costs of each error and the transaction amount; with a 200 USD loss and a 10 USD false-decline cost, the decline threshold is about 0.05. It also requires calibrated probabilities.

**"Can declined transactions be used as fraud positives?"** No. Their true status is unknown; using them as positives trains the model to imitate the old one and locks in its errors. Use exploration with logged propensities to obtain labels in the declined region.

**"How do you catch fraud rings?"** Build an entity graph over accounts, devices, cards, addresses and IPs; compute graph features (component sizes, shared-entity counts, neighbour fraud rates) and propagate risk; optionally learn graph embeddings; split evaluation by component to avoid leakage.

**"How do you prioritize a review queue?"** By expected loss averted per unit of review time, within SLA constraints, and reserve part of the capacity for random sampling to measure precision and recall without bias.

**"How do you measure how much harmful content users see?"** Prevalence: the share of views that are violating, estimated by stratified human review of sampled views and reweighted by sampling probabilities.

**"How do you make the system robust to attackers who probe it?"** Features that are expensive to fake, opaque decline reasons, some randomization near thresholds, layered defences, kill switches, and fast retraining with trust-weighted labels.

## Hard interview questions with worked answers

**Q1 (diagnosis). "A new fraud model raised fraud recall by 10% and doubled customer declines. Was it an improvement?"** Compute expected cost, not recall. If the extra caught fraud is worth $X$ USD and the extra declines cost (lost margin plus churn) more than $X$ USD, it is worse. Check calibration (the new model may be overconfident, so the same threshold now declines more), whether thresholds were re-derived from costs, and which segments absorbed the declines (new customers, certain regions, which have high lifetime-value costs). Typically the fix is recalibration and threshold re-derivation, possibly converting declines to challenges.

**Q2 (diagnosis). "Precision of declines improved but total fraud losses increased."** Precision measures the share of declines that are fraud; losses depend on fraud approved, weighted by amount. The model may decline fewer transactions (higher precision, lower recall), or catch many small frauds and miss large ones. Look at dollar recall by amount band and fraud type; a shift in attack patterns (a new type the model does not see) also produces this signature, which zero-day monitoring and population-level change detection catch.

**Q3 (race condition). "Attackers test stolen cards by firing 50 small transactions in parallel; your velocity feature 'transactions per card per minute' reads 0 for most of them. Fix it."** The read and increment are not atomic. Make scoring perform an atomic increment-and-read on the counter (or a compare-and-set loop) before computing features, so each concurrent transaction sees the count including others in flight; key counters to a single partition per card with strongly consistent writes; and add a rate limit on authorization attempts per card upstream of the model. Also count attempts, not only successful transactions.

**Q4 (moderation). "Removal counts for hate speech doubled this quarter. Is the platform getting worse?"** Not necessarily: removals rise when detection improves, when policy broadens, when reporting campaigns occur, or when violations increase. Prevalence (the share of views that are violating), measured by stratified sampling with consistent guidelines, answers the question; precision of removals and appeal overturn rates check whether the increase is accurate enforcement or over-enforcement.

**Q5 (precision collapse). "The precision of our fraud alerts fell from 60% to 25% in a week, with no model or threshold change. What happened?"** Precision depends on prevalence, while the model's true- and false-positive rates need not have changed. If the detector catches 90% of fraud at a 0.1% false-positive rate, precision is about 0.64 at a prevalence of 0.2% and falls toward 0.3 when prevalence drops to 0.05%, for example because a fraud wave ended or a large legitimate promotion added clean traffic. Check prevalence on matured labels and the score distribution of legitimate traffic: if the false-positive rate is stable and prevalence fell, the alerts are behaving as designed: the review queue's yield falls with prevalence. The change of prevalence is also a label shift that leaves the old probabilities miscalibrated (Chapter 57 of the ML book estimates the new prevalence from the confusion matrix), so recalibrate the scores before re-deriving the cost-based threshold. If the false-positive rate rose instead (a new legitimate segment that looks risky), that is a model problem for that segment.

**Q6 (velocity race). "A rule declines a card after three attempts in a minute, yet card-testing bots get twenty attempts through. Why?"** The counter is read when a request arrives and written after the decision, so a request does not see predecessors that arrived within the read-to-write latency $L$; at an attack rate $\lambda$ the rule approves about $m+\lambda L$ attempts instead of $m$, and bots firing in parallel make $\lambda L$ large. With 20 ms between read and write and a thousand attempts per second, 19.4 of twenty get through on average in this chapter's simulation. Make the update atomic (increment and read in one operation on a single owner per card, or serialize requests per card), route a card's requests to one region so that replication lag does not reopen the gap, and test the rule with a parallel burst, not with sequential requests.

## Exercises

**Exercise 81.1.** Transaction A has fraud probability 0.9 and amount 20 USD; transaction B has probability 0.15 and amount 900 USD. With one review slot, which should be reviewed?

*Solution.* Expected loss averted: $0.9\times20=18$ against $0.15\times900=135$. Review B.

**Exercise 81.2.** Under a two-action policy with false-decline cost 15 USD, what is the decline threshold for a 60 USD transaction and for a 1,500 USD one (assume the loss equals the amount)?

*Solution.* $15/(15+60)=0.20$ and $15/(15+1500)\approx0.0099$.

**Exercise 81.3.** A stratified prevalence sample has strata with population shares 0.9, 0.09, 0.009 and 0.001, and observed violation rates 0.0005, 0.01, 0.1 and 0.5. Estimate prevalence.

*Solution.* $0.9\times0.0005+0.09\times0.01+0.009\times0.1+0.001\times0.5=0.00045+0.0009+0.0009+0.0005=0.00275$, about 0.28%.

**Exercise 81.4.** Why should evaluation separate relevant connected components when the target is detection of previously unseen fraud rings?

*Solution.* Members of a fraud ring share devices and payment instruments and are labelled together; if some are in training and others in test, the model can exploit known shared entities and the test score can overstate its ability to detect new rings. A deployment targeting new accounts on known devices has a different estimand, for which that evidence may legitimately be available. Choose the holdout to match the target, enforce label-availability time, and handle giant components and weak shared identifiers deliberately rather than treating every graph split as interchangeable.

**Exercise 81.5.** A new attack appears in the afternoon. Order the responses by speed and explain their roles.

*Solution.* A kill-switch rule targeting the attack's signature (minutes); a threshold tightening or step-up for the affected segment (minutes to hours); retraining with early weak labels and the new pattern (days); later, a robust feature that captures the attack class (weeks). Rules stop the bleeding; models generalize.

**Exercise 81.6.** A detector has TPR 0.8 and FPR 0.002. What is its precision at prevalences of 1% and 0.1%?

*Solution.* $0.008/(0.008+0.99\times0.002)=0.008/0.00998\approx0.80$; $0.0008/(0.0008+0.999\times0.002)=0.0008/0.0027980\approx0.29$. A tenfold fall in prevalence cuts precision from 0.80 to 0.29.

**Exercise 81.7.** Under SCAR with labelling probability $c=0.25$, a PU classifier predicts $g(x)=0.05$ for a transaction. What is its fraud probability, and what assumption would make this wrong?

*Solution.* $0.05/0.25=0.20$. It is wrong if the labelling probability depends on features of this transaction (for example, small frauds are rarely reported), in which case the relevant $c(x)$ is smaller and the true probability higher.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "Fraud, Abuse, Anomaly Detection, and Adversarial ML" contained 46 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Start With the Decision, Not the Classifier.** Suppose the interviewer says: “Design a payment fraud detection system.” Do not immediately choose XGBoost. First clarify what the system is allowed to do. For transaction x, possible actions may be:

```math
A= \lbrace \text{approve}, \text{challenge}, \text{manual review}, \text{decline} \rbrace
```

That is more realistic than binary: $\lbrace \text{fraud},\text{not fraud}\rbrace$. The model may output: $p_f=P(\mathrm{fraud}\mid x)$. But the product decision is $`a^*(x) = \arg\min_a E[C(a,Y)\mid x]`$. The probability model and the action policy should be conceptually separated.

**Example Precision–Recall Trade-Off.** Suppose 1000 fraudulent transactions. Model catches: 900. So: $`\mathrm{Recall}=90\%`$. Suppose it also flags: 9000 legitimate transactions. Then:

```math
\mathrm{Precision} = \frac{900}{900+9000} \approx9.1\text{ percent}
```

So more than 90% of flagged cases are legitimate. That may be unacceptable for automatic decline. It may still be acceptable for a cheap secondary challenge. The appropriate operating point depends on the action.

**Ranking Can Be Good While Calibration Is Bad.** Two models can order transactions identically. Then ROC-AUC is identical. But one predicts 0.001,0.002,0.003 and the other: 0.1,0.2,0.3. If thresholds are economically meaningful, the two models produce very different behavior. This distinction is identical to ads but for a different business mechanism.

**Labels Are Usually Delayed.** Fraud is often not known at transaction time. A payment might later become a chargeback. Suppose label delay is 30 days. A transaction from yesterday cannot yet be called legitimate safely. If you train it as a negative, recent data becomes systematically mislabeled. This is one of the most common fraud-data problems.

**Why Logistic Regression Is Still Useful.** A logistic baseline helps reveal whether handcrafted features already encode most signal. It is cheap, interpretable, and calibrated more naturally than many complex models. If logistic regression performs close to a deep model, you should question whether the complexity is worthwhile. Fraud interviews reward practical model selection.

**Example Coordinated Fraud Ring.** Suppose 20 accounts appear unrelated. But all use $\text{device-123}$. And 15 have chargebacks. For new account connected to that device, risk should immediately rise. An ordinary account-level model may not see this. Graph connectivity exposes shared infrastructure.

**GNN Formulation.** A GNN learns node representations:

```math
h_v^{(l+1)} = \phi \left( h_v^{(l)}, \mathrm{AGG}\lbrace h_u^{(l)}: u\in\mathcal N(v) \rbrace \right)
```

After several layers, account representation contains information from nearby devices, cards, IPs, and related accounts. This can reveal coordinated patterns. But online serving becomes significantly harder.

**GNN Serving Challenge.** Suppose scoring transaction requires a 3-hop neighborhood. Fetching it online can be slow and expensive. Options include precompute graph embeddings periodically, incrementally update local graph features, use a small online neighborhood, or combine stale graph embedding with fresh velocity features. A common practical architecture is:

```math
\text{slow graph representation} + \text{fast online transactional features}
```

**Why Anomaly Detection Has Low Precision.** Legitimate customers sometimes behave unusually. Examples include traveling, making a large purchase, changing device, or shopping at an unusual hour. These can all be anomalies. So anomaly detection often yields many false positives. It is useful as a secondary signal, feature, or investigation trigger rather than the sole automatic decline criterion.

**Fraud-Ring Leakage.** Suppose one attack campaign creates 10,000 accounts. Random split puts 8000 in train and 2000 in test. The model learns the campaign signature and appears excellent. But the real challenge may be detecting the next unseen campaign. Therefore maintain challenge sets where entire attack clusters are held out. This is a very useful advanced evaluation design.

**Ensemble Benefits.** GBDT can capture tabular rules. Sequence model captures temporal behavior. Graph model captures coordinated relationships. Anomaly detector catches novel behavior. Combining them can provide complementary signals. Final model:

```math
p=f( s_{\text{GBDT}}, s_{\text{seq}}, s_{\text{graph}}, s_{\text{anomaly}} )
```

But serving cost rises. Some specialist scores may therefore be precomputed asynchronously.

**Rules as Ensemble Inputs.** Rule indicators can be fed into final model: $r_1,\dots,r_k$. But truly mandatory rules should still bypass ML. A known stolen card should not become approvable because another feature lowers the score. This is why policy and evidence need separate handling.

**Severity Modeling.** Suppose fraud probability is low but potential loss enormous. It may still deserve challenge. Likewise high-probability USD 1 fraud may not justify costly manual review. Expected-loss modeling aligns risk prioritization with economics. However, regulatory/customer-security requirements can override simple monetary optimization.

**Challenge Success as a Feature.** If user successfully passes strong authentication, posterior fraud risk should change. Conceptually: $`P(\mathrm{fraud}\mid x,\mathrm{challenge}~\mathrm{result})`$. The system can run a second risk evaluation after challenge. This makes fraud prevention a sequential decision process.

**Sequential Decision Formulation.** State: $s_t$. Possible actions: approve, challenge, review, decline. Challenge reveals observation: $o_{t+1}$. Then make next decision. This resembles a partially observable sequential decision problem. Full RL may be unnecessary, but the conceptual framework explains why multi-stage policies can outperform one-shot classification.

**AUC Improved but Production Fraud Got Worse.** Potential causes include calibration shift, threshold unchanged despite score distribution changes, offline leakage, temporal distribution shift, feature skew, missing online features, label bias, or metric mismatch. AUC is threshold independent. Production action uses thresholds. A model can rank better but produce worse decisions if scores are differently calibrated.

**Model Produces NaN/Invalid Score.** Fail-open or fail-closed? For transaction systems, this is a product-risk decision. A conservative fallback might use rules plus previous model or simple baseline. Do not approve simply because ML failed unless business semantics allow it. Do not decline every transaction either if the failure is widespread. A predefined fallback is essential.

**Streaming Pipeline Outage.** If velocity updates stop, fraud risk can rise rapidly. Detect freshness failure quickly. Potentially tighten policies temporarily. For example, reduce approval thresholds for vulnerable segments or require additional authentication. This is a key difference from recommendation, where stale features mostly hurt relevance. Here stale features can create financial exposure.

**DDoS-Like Abuse.** Some abuse is not financial fraud but resource exhaustion. Bots may create accounts, scrape, spam, or abuse promotions. The same principles apply:

```math
\mathrm{velocity}, \mathrm{device}~\mathrm{graph}, \mathrm{IP}~\mathrm{reputation}, \mathrm{anomaly}, \mathrm{rules}, \mathrm{risk}~\mathrm{scoring}
```

But labels and actions differ. For bot mitigation, request-level latency may be extremely tight.

**Adversarial Retraining Loop.** A practical loop:

```math
\text{attack detected} \rightarrow \text{temporary rule} \rightarrow \text{investigate cluster} \rightarrow \text{label data} \rightarrow \text{retrain} \rightarrow \text{validate on attack + clean traffic} \rightarrow \text{deploy} \rightarrow \text{retire rule if redundant}
```

This is a very strong operational answer in interviews. It balances response speed and long-term generalization.

**Why Easy Negatives Are Wasteful.** Random legitimate transaction may be obviously safe. The model already scores it near zero. Millions more such examples add little gradient information. Sampling more boundary cases can improve efficiency. But natural prevalence should remain represented for calibration/evaluation.

**False-Positive Mining.** Collect transactions the model strongly predicted as fraud but were later confirmed legitimate. These are $`\mathrm{FP}_{\mathrm{high}~\mathrm{confidence}}`$. They reveal blind spots. Add them into future training with sufficient weight. This is analogous to hard-negative mining in retrieval, but with authoritative delayed labels.

**False-Negative Mining.** Confirmed fraud that received low score is even more important. Cluster them. Ask whether they share a new attack pattern. A single false negative may be noise. Thousands sharing a device/merchant pattern suggest systematic vulnerability. Error analysis should be cluster-based, not only example-based.

**Manual Investigation as Oracle?** Not perfect. Investigators can make mistakes. Some fraud is never discovered. Some customer disputes are friendly fraud rather than true theft. Labels are noisy and policy-dependent. The ground truth itself is imperfect. Model evaluation should acknowledge label uncertainty.

**Federated Fraud Detection.** If institutions cannot share raw transaction data, federated learning or privacy-preserving aggregation might be considered. But cross-institution fraud often benefits from shared signals. Federated setups introduce non-IID data, secure aggregation, communication, and governance challenges. This is advanced and should only be proposed when data-sharing constraints justify it.

**Stateful Risk Serving.** Maintaining per-user state makes serving partly stateful. Need consistent routing or external state store. If worker fails, state should be recoverable. A distributed state store simplifies failover but adds network latency. Local state improves latency but complicates migration. Again, classic distributed systems.

**Fairness Versus Security Trade-Off.** A detector may show different observed fraud prevalence across groups. Equal thresholds can produce different false-positive rates. Equalized error rates can require different thresholds. There is no universally correct fairness criterion. The system owner needs clearly defined legal/policy goals. For technical design, ensure measurement, auditability, and ability to adjust policy separately from the underlying model.

**Account Lockout Recovery.** For account-takeover prevention, false lockouts are costly. Recovery can use identity verification, trusted devices, customer support, or secure reset. Risk scores may inform which recovery method is allowed. Fraud systems are complete workflows.

**A/B Testing Fraud Models.** Randomized online experiments are ethically/economically harder than recommendation. A treatment that approves more high-risk transactions can incur direct loss. Experiments may be restricted to safer score bands or use challenge rather than unconditional approval. High-risk interventions need conservative design.

**Catastrophic Forgetting of Old Fraud.** Using only recent data can forget older attack patterns. Fraudsters may reuse them later. Training window should retain representative historical fraud. Possible mixture:

```math
D = \alpha D_{\text{recent}} + (1-\alpha)D_{\text{historical}}
```

Recent data gets higher weight. Historical attacks preserve long-term memory.

**Replay Buffer of Important Attacks.** Maintain curated examples from major historical fraud campaigns. Always include them in validation and perhaps training. This prevents regressions on known attack types. Think of it as an adversarial regression test suite. Very useful operational practice.

**Fraud Loss Decomposition.** A useful operational equation:

```math
\mathrm{FraudLoss} = \mathrm{TransactionVolume} \times \mathrm{FraudRate} \times \mathrm{AverageFraudValue} \times (1-\mathrm{DetectionRate})
```

approximately. If losses rise, determine which factor changed. Maybe traffic grew. Maybe fraud prevalence increased. Maybe fraud value increased. Maybe detection dropped. This is better than immediately blaming the model.

**Customer Friction Decomposition.** Likewise:

```math
\mathrm{Friction} = \mathrm{ChallengeRate} + \mathrm{DeclineRate} + \mathrm{ReviewDelay} + \mathrm{RecoveryCost}
```

conceptually. If fraud drops but friction rises, quantify the trade-off. The decision system should optimize both.

**Attack Hotspot Example.** One compromised device produces 5000 requests/s. Globally that may be below system capacity. But one device-key partition gets hammered. Partitioning and rate limiting need hot-key protection. This is a classic adversarial distributed-systems issue.

**Capacity Planning for Human Review.** Suppose 50K reviews/day and one review takes: 3 minutes. Total reviewer minutes: 150K. At 8 productive hours/day: 480 minutes/reviewer. Minimum reviewers: $150000/480 \approx313$. This illustrates why threshold changes that double review volume have large operational cost.

**Amazon-Style Interview Opening.** For: “Design a real-time payment fraud system.” A strong beginning is: “I would model fraud probability separately from the action policy, because the cost of a false decline and a missed fraud differs by transaction and customer. The service should support at least approve, challenge, and decline rather than force one binary threshold. I would start with a fast GBDT over transaction, account-history, merchant, device, and streaming velocity features, because the decision path may need tens-of-milliseconds latency.” Then: “I would add graph-derived features because coordinated fraud often reuses devices, cards, addresses, and IPs across accounts, but I would precompute most expensive graph representations rather than do multi-hop graph inference on the authorization path. For recent behavior I would maintain atomic or very fresh velocity counters.” Then: “The key data problem is that fraud labels are delayed and selective: approved transactions may become chargebacks weeks later, while declined transactions have no true counterfactual fraud outcome. I therefore would not train recent unlabeled examples as legitimate or label declines as fraud simply because the old system blocked them.” That is immediately strong.

**DeepMind-Style Adversarial Variant.** A DeepMind-style interviewer might abstract away payments and ask: “Design a system that detects novel abusive behavior in an evolving online environment.” A strong answer would separate known-class supervised detection from novelty detection. Use a supervised classifier for known abuse. Add representation-based anomaly detection and population-level change detection for novel patterns. Use graph structure for coordinated behavior. Route uncertain/new clusters to expert labeling. Deploy rapid rules for containment. Then retrain once labels mature. The key insight is:

**novelty detector generates hypotheses; supervised labels establish reliable decisions.**

**Follow-Up: “Recall Improved but Customer Declines Doubled.”.** Likely threshold or calibration change created excessive false positives. Check precision, fraud dollars prevented, customer-friction cost, and score calibration. Move medium-risk cases from decline to challenge. Retune action thresholds using expected cost. Do not simply optimize recall.

**Follow-Up: “Fraud Patterns Changed Overnight.”.** First contain. Inspect which segments/features/entities changed. Deploy temporary rules or stronger challenges for affected traffic. Check feature-pipeline integrity to ensure it is a real attack rather than instrumentation failure. Use anomaly/graph clustering to identify attack signature. Collect investigator labels. Then retrain or recalibrate. Do not wait for a routine training cycle while losses

**Follow-Up: “How Do You Detect Fraud Never Seen Before?”.** Supervised model alone cannot guarantee it. Use complementary anomaly detection, graph-based coordination signals, population-level change detection, rule monitoring, model disagreement, and investigation. New attack clusters become labels for future supervised training. The system needs an explicit novelty-to-label-to-model feedback loop.

**Follow-Up: “GBDT or Transformer?”.** If most signal is structured transaction/velocity data, start with GBDT. If event order over long history materially improves detection, add a sequence model. A hybrid can use a precomputed sequence embedding plus GBDT or MLP. I would choose based on incremental fraud-cost reduction under latency constraints, not architecture prestige.

**Follow-Up: “Can We Use Anomaly Detection Instead of Labels?”.** Not as the primary fraud detector unless precision requirements are weak. Anomalies include many legitimate unusual events. I would use anomaly score as a feature, a zero-day alert, or a triage mechanism. Supervised labels remain much more effective for known fraud patterns.

**Follow-Up: “How Do You Handle Label Delay?”.** Use only matured transactions as reliable negatives. Maintain recent examples as unlabeled. Use faster weak signals or investigator labels for adaptation. Optionally model time-to-event/delayed feedback. Keep model/decision versioning so chargebacks can be linked back to the exact original policy.

**Follow-Up: “Why Not Decline All Anomalies?”.** Because anomaly means low probability under historical normal behavior, not malicious behavior. Travel, large purchases, new devices, or one-off legitimate events can all be anomalous. Automatic decline would cause enormous false-positive rates. Use anomaly as supporting evidence or route to challenge/review.

**The Most Important “Which Is Better?” Answers.** GBDT versus neural network: GBDT first for structured fraud; neural when sequence/graph/high-dimensional representation provides enough incremental value. Rules versus ML: both. Rules are fast and deterministic for known attacks; ML generalizes. Supervised versus anomaly detection: supervised for known fraud, anomaly as complementary zero-day signal. Static features versus sequence model: aggregates are cheap and robust; sequence models capture order. Hybrid often wins. Per-transaction versus graph model: transaction model is low latency; graph captures coordinated fraud. Precompute graph signals where possible. Online learning versus frequent batch retraining: online is faster but riskier and label delay makes it difficult; streaming features plus controlled retraining are usually safer. Precision versus recall: neither dominates. Choose operating point from asymmetric cost and downstream action.

**The Single Most Important Fraud Insight.** A classifier score is not the fraud system. The real system is:

```math
P(\mathrm{fraud}\mid x) \rightarrow \text{economic/security decision} \rightarrow \text{intervention} \rightarrow \text{biased future labels}.
```

Once you understand that loop, most advanced fraud-system questions become much easier to reason about.

> **Part orientation.** Frontier-model systems move the bottleneck toward accelerators, memory, distributed communication, long contexts, rollout infrastructure, and evaluation. The same first principles still apply, but model state and hardware topology become explicit parts of the design.

## Fundamentals and follow-up

### Classifier review capacity

**Fundamentals.** A moderation model sends 200 items to review. Reviewers confirm 40 policy violations. What is the precision of the review queue on those labels?

**Follow-up.** You can review 1,000 items but must estimate missed violations as well as queue precision. How do you sample?

### Worked solutions

**Fundamentals.** Precision is $`40/200=20\%`$. This measures correctness among reviewed alerts.

**Follow-up.** Allocate review to alerts and a randomized sample of unflagged items, stratifying if useful and recording sampling probabilities. Use inverse sampling weights to estimate the number of violations in each group. Recall divides the estimated violations among alerts by the estimated total violations. Keep the adjudication rules the same in both groups.

## Further reading

Andrea Dal Pozzolo et al., "Credit card fraud detection: a realistic modeling and a novel learning strategy" (IEEE TNNLS 2018), discusses delayed and verification-based labels. Himabindu Lakkaraju et al., "The selective labels problem" (KDD 2017). Leman Akoglu, Hanghang Tong and Danai Koutra, "Graph based anomaly detection and description: a survey" (2015). Fei Tony Liu, Kai Ming Ting and Zhi-Hua Zhou, "Isolation forest" (ICDM 2008). William Hamilton et al., "Inductive representation learning on large graphs" (GraphSAGE, NeurIPS 2017). Meta's and Google's transparency reports describe prevalence measurement and enforcement metrics; Tarleton Gillespie, *Custodians of the Internet* (2018), discusses moderation as a social system. Todor Markov et al., "A holistic approach to undesired content detection in the real world" (AAAI 2023), describes a production moderation classifier. Chapter 68 derives cost-based decisions, Chapter 72 selective labels, and Chapter 83 graph learning. Charles Elkan and Keith Noto, "Learning classifiers from only positive and unlabeled data" (KDD 2008). William Cochran, *Sampling Techniques* (3rd ed., 1977), for stratified sampling and Neyman allocation. Fei Tony Liu, Kai Ming Ting and Zhi-Hua Zhou, "Isolation forest" (ICDM 2008). Nilesh Dalvi et al., "Adversarial classification" (KDD 2004), and Michael Brückner and Tobias Scheffer, "Stackelberg games for adversarial prediction problems" (KDD 2011). Hakan Inan et al., "Llama Guard" (2023); Hamed Firooz et al., "Scaling reinforcement learning for content moderation with large language models" (2025).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01).
