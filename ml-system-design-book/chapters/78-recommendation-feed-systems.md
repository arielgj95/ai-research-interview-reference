# Recommendation and feed systems

A shopper opens a home page with room for ten products. The service has to find candidates in a large catalogue, decide which are worth scoring, and choose a set that makes sense together. If a new product never enters the candidate list, even a perfect ranker cannot show it. If the first three products are near duplicates, a good score for each still yields a poor page.

We will follow these decisions from retrieval to the displayed list, then look at what the resulting clicks, purchases and returns actually tell us. Start by naming the surface and what a good recommendation should accomplish on it.

## Defining the problem

A recommendation system chooses a **slate**, an ordered set of items, for a user on a surface at a moment. The surface matters. A home feed is open-ended exploration; a "related items" module on a product page is anchored to one item; a short-video stream shows one item at a time with immediate feedback on each; an email digest is batch and must earn the open; a notification interrupts and must be worth it. Each surface has its own candidates, signals, latency and objective.

**Objectives** should be stated as a hierarchy (Chapter 68). The **primary objective** is usually long-term user value: retention, satisfaction, return visits, purchases net of returns. **Proxies** that can be predicted per impression include clicks, watch time, completion, likes, shares, comments, follows, saves, add-to-cart and purchases, and **negative signals** include skips, hides, "not interested", unfollows, reports and returns. **Guardrails** cover latency, integrity (policy-violating content, spam), creator or seller ecosystem health (the share of exposure reaching new creators, concentration of exposure), diversity, and fairness. Optimizing a single engagement proxy reliably produces pathologies: clickbait under CTR, long low-quality videos under raw watch time, outrage under comments. Systems therefore combine several predicted outcomes in a value function whose weights are tuned against long-term metrics in experiments.

**Scale** shapes everything. A short-video platform might have 500 million daily users, each loading 30 batches of feed per day, so $1.5\times10^{10}$ requests per day, about 175,000 per second on average and 350,000 at peak; a catalogue of billions of videos of which hundreds of millions are recent enough to matter; and billions of interaction events per hour. Scoring every item for every request is impossible, which forces the cascade.

## The architecture

Figure 78.1 shows the standard architecture. On the **online path**, a request arrives with the user, context and session; **candidate generation** queries many sources in parallel, each returning hundreds to thousands of items; the candidates are merged, deduplicated and filtered for eligibility; a **pre-ranker** reduces thousands to hundreds; the **ranker** scores the remaining few hundred with a heavy multi-task model; a **re-ranker** composes the final slate under diversity, freshness, integrity and business constraints, inserting exploration slots; and the response is logged with full context. On the **streaming path**, interaction events update session state, real-time counters and fresh-item indexes within seconds. On the **offline path**, training data is assembled from impression logs and matured outcomes, models are retrained, item embeddings recomputed and indexes rebuilt.

![Figure 78.1. A recommendation system. Many retrieval sources feed a cascade of increasingly expensive models; a re-ranker composes the slate; impression and outcome logs feed both real-time state and offline training.](../diagrams/sd-recsys-architecture.pdf)

Each stage optimizes something different. Retrieval maximizes **recall** of items the final ranker would choose, within a compute budget; ranking optimizes **ordering** within the retrieved set; re-ranking optimizes the **slate** as a whole. The stages are trained on different distributions: retrieval learns to separate relevant items from the whole catalogue, ranking learns to order the kind of candidates retrieval returns. Keeping them consistent, and diagnosing which stage is responsible when quality falls, is a central skill.

## Candidate generation

No single retriever captures everything, so production systems use many **candidate sources**, each with a budget:

- **Embedding retrieval.** A two-tower model encodes the user (long-term history, recent session, context) into a query vector and searches an approximate nearest-neighbour index of item embeddings (Chapters 54 and 82). It captures general interest and generalizes to items the user has never interacted with similar ones of.
- **Item-to-item retrieval.** For each of the user's recent items, retrieve items frequently co-engaged with it (co-occurrence, item-based collaborative filtering, graph walks). It is fast, interpretable ("because you watched X"), and strong for session continuation.
- **Social and subscription sources.** Content from accounts the user follows, friends' interactions, creators they engage with, groups and communities.
- **Fresh content.** A source dedicated to recently created items, which have no interactions yet, retrieved by content embeddings and given exploration budget.
- **Trending and popular.** Items gaining engagement now, segmented by locale, language and topic; essential for new users and for breaking events.
- **Topic or interest sources.** Items from categories the user has engaged with, from explicit interests chosen at onboarding, or from search history.
- **Exploration.** Items deliberately outside the user's established interests, to learn about them.

Each source returns its candidates with a score and a source label. **Fusion** merges them. Simple systems allocate quotas per source; more refined systems learn source weights per user or context, or let the pre-ranker decide. Deduplication removes repeats across sources and near-duplicate content (re-uploads, reposts) using content hashes and embedding similarity. **Eligibility filtering** removes items the user has already seen (a seen-items Bloom filter, Chapter 70), blocked creators, policy-violating or age-restricted content, out-of-stock products, and items unavailable in the user's region. Filtering can happen inside retrieval (filtered ANN search, which avoids wasting candidate slots but complicates indexes) or after it (simple, but if a filter removes most of a source's candidates, the source must over-fetch).

**Budgets.** The total number of candidates trades recall against the cost of downstream stages. The budget per source can be tuned by measuring each source's marginal contribution to final slates and engagement, and can be dynamic: a user with rich history gets more embedding candidates; a new user gets more popular and exploration candidates.

**Two-tower specifics in production.** Item embeddings are recomputed in batch and incrementally for new and updated items; the index is rebuilt periodically and updated incrementally with a fresh delta (Chapter 82). The query encoder and the index must come from the same model version and be switched atomically (Chapter 73). Training uses in-batch negatives with the logQ correction plus mined hard negatives (Chapter 72). Because retrieval scores from different sources are not comparable, fusion should not sort by raw retrieval scores across sources.

## Pre-ranking

Between a few thousand retrieved candidates and the few hundred the heavy ranker can afford sits a **pre-ranker**: a light model, often a small two-tower or MLP model distilled from the heavy ranker, using cheap features. Its job is to keep the items the ranker would rank highly, so it is evaluated by the recall of the ranker's top items among its top outputs, not by its own accuracy. Distillation from the ranker's scores on the pre-ranker's candidate distribution keeps the two stages consistent.

### How much the pre-ranker must keep, derived

The pre-ranker's job can be stated as a number: the **stage recall** $R(N)$, the probability that an item the ranker would place in its top $k$ survives the pre-ranker's cut to $N$ candidates. A model of the two scores gives this number and shows what controls it. Transform each stage's scores to normal scores over the candidate set (a monotone transformation, which changes no ranking) and assume that the ranker's score $s$ and the pre-ranker's score $t$ are then jointly Gaussian with correlation $\rho$, so that $t=\rho s+\sqrt{1-\rho^2}\thinspace e$ with independent standard normal noise $e$. This is a Gaussian-copula assumption: it fixes how the two orderings disagree, and it is the only assumption made. Among $M$ candidates, the ranker's top $k$ are approximately the items with $s>s_k=\Phi^{-1}(1-k/M)$, and the pre-ranker keeps the items with $t>\tau_N=\Phi^{-1}(1-N/M)$, where $\Phi$ is the standard normal distribution function and $\varphi$ its density. Conditioning on $s$,

```math
R(N)=P(t>\tau_N\mid s>s_k)=\frac{M}{k}\int_{s_k}^{\infty}\varphi(s)\thinspace\Phi\negthinspace\left(\frac{\rho s-\tau_N}{\sqrt{1-\rho^2}}\right)ds .
```

Two consequences follow. First, recall depends on the pre-ranker only through $\rho$ and on the funnel only through the quantiles $k/M$ and $N/M$, so the same pre-ranker needs a deeper cut when the ranker selects a smaller top set from a larger pool. Second, the depth needed for a target recall grows quickly as $\rho$ falls, because a ranker's top items sit in the far tail of $s$, where the noise term must be overcome by a margin of order $(\tau_N-\rho s)/\sqrt{1-\rho^2}$. The laboratory evaluates the integral for $M=3{,}000$ and $k=10$ and checks it by simulation: at $\rho=0.9$, keeping $N=100$ gives a recall of 0.966 (simulated 0.966); at $\rho=0.8$ the same cut gives 0.818, and at $\rho=0.7$ only 0.639. The depth needed for 95% recall is 40 at $\rho=0.95$, 90 at $\rho=0.9$, 260 at $\rho=0.8$ and 560 at $\rho=0.7$. A pre-ranker that is a little less faithful to the ranker therefore costs several times more heavy-ranker computation for the same final quality.

This is the quantitative reason for **distillation on the pre-ranker's own candidate distribution**. What matters is the correlation between the two stages on the candidates that reach the pre-ranker, and above all in the upper tail where the ranker's choices lie, not the pre-ranker's accuracy against labels on random impressions; a pre-ranker trained to match the ranker's scores on retrieved candidates raises exactly that correlation. The same model explains why stage recall, not AUC, is the pre-ranker's acceptance metric, and it gives the capacity planner a curve: measure $\rho$ (or $R(N)$ directly) on logged candidate sets, and choose $N$ where the marginal recall per unit of ranker cost equals its value (Chapter 68 derives that marginal condition).

The model omits one effect that pushes in the other direction. The ranker is trained on items that passed earlier stages, so it has seen few items from the region the pre-ranker rejects. If $N$ is raised far beyond what the ranker was trained on, the extra candidates are scored by extrapolation, and a few badly scored items can displace good ones; this **sample selection bias** between stages is why enlarging a stage's output sometimes lowers online quality, and why rankers are periodically trained on candidate sets produced by the current retrieval and pre-ranking (or on a small random sample of rejected candidates, with their selection probabilities logged).

```python
import numpy as np
from scipy.stats import norm
from scipy import integrate
# Stage consistency: ranker score s ~ N(0,1), pre-ranker score t = rho*s + sqrt(1-rho^2)*e.
# Recall = share of the ranker's top k (among M candidates) kept in the pre-ranker's top N.
sc_rng = np.random.default_rng(7801)
def sc_measured(rho, N, M=3000, k=10, reps=400):
    hits = 0
    for _ in range(reps):
        s = sc_rng.standard_normal(M)
        t = rho * s + np.sqrt(1 - rho**2) * sc_rng.standard_normal(M)
        top_rank = np.argpartition(-s, k)[:k]
        kept = np.argpartition(-t, N)[:N]
        hits += np.isin(top_rank, kept).sum()
    return hits / (k * reps)
def sc_analytic(rho, N, M=3000, k=10):
    s_k, tau = norm.isf(k / M), norm.isf(N / M)          # large-M thresholds
    f = lambda s: norm.pdf(s) * norm.cdf((rho * s - tau) / np.sqrt(1 - rho**2))
    return integrate.quad(f, s_k, np.inf)[0] / norm.sf(s_k)
for rho in [0.95, 0.9, 0.8, 0.7]:
    row = [f"N={N}: {sc_measured(rho, N):.3f} ({sc_analytic(rho, N):.3f})" for N in [100, 300, 1000]]
    need = next(N for N in range(10, 3000, 10) if sc_analytic(rho, N) >= 0.95)
    print(f"rho={rho}: " + "; ".join(row) + f"; N for 95% recall = {need}")
```

## Ranking and the value function

The **ranker** predicts several outcomes for each candidate from rich features: user features (long-term interests, demographics where appropriate, activity level), item features (content embeddings, creator, age, popularity counters at several horizons), context (time, device, surface, network), user–item cross features (similarity to the session, past interactions with the creator or category), and, crucially, the user's **behaviour sequence**. Candidate-conditioned attention over the sequence (Deep Interest Network and its successors) lets the model ask which past actions are relevant to this candidate; transformer encoders over long histories capture richer patterns (Chapter 54). The model is **multi-task**, with heads for click, watch time or completion, like, share, comment, follow and negative feedback, built on shared representations with task-specific gating (MMoE or PLE, Chapter 74).

The heads are combined in a **value function**, for example

```math
V(u,i)=w_1\thinspace\hat p_{\text{click}}+w_2\thinspace\hat{\mathbb E}[\text{watch time}]+w_3\thinspace\hat p_{\text{like}}+w_4\thinspace\hat p_{\text{share}}+w_5\thinspace\hat p_{\text{follow}}-w_6\thinspace\hat p_{\text{hide}}-w_7\thinspace\hat p_{\text{report}},
```

and the slate is ranked by $V$ before re-ranking. The weights are product decisions tuned by online experiments against long-term metrics; they are among the most consequential parameters of the system. Because the heads are combined arithmetically, each must be **calibrated** (Chapter 74); otherwise a miscalibrated head silently acquires more or less weight than intended.

**Watch time** deserves special treatment. Regressing raw watch time is dominated by long videos and outliers; options include regressing log watch time, predicting completion probability, or the weighted logistic regression of YouTube's 2016 system, in which positive (clicked) impressions are weighted by their watch time and negatives by one. The learned odds then approximate the expected watch time per impression when the click rate is small: if $N$ impressions include $k$ clicks with watch times $T_j$, the weighted odds are $\sum_jT_j/(N-k)\approx\mathbb E[T]$, as the laboratory verifies. Duration bias (longer videos accumulate more watch time) is countered by normalizing watch time by duration or by predicting completion quantiles.

**Position bias** in training data is handled as in Chapters 54 and 72. A practical technique is a **shallow position tower**: during training, a small sub-network takes position (and device) as input and adds its output to the main logit, absorbing the effect of position; at serving, it is omitted or set to a fixed position, so the main model's score reflects relevance (Zhao et al., 2019).

### Miscalibration as a reweighting, and when no reweighting repairs it

The weights of a value function are **exchange rates**: since multiplying all of them by a constant leaves the ranking unchanged, only their ratios matter, and $w_3/w_1$ says how many clicks one like is worth. This reading makes the effect of a miscalibrated head exact. Suppose head $j$ predicts $\hat p_j=a_j\thinspace p_j$ for every item, a **global** multiplicative error. Then

```math
\hat V(u,i)=\sum_j w_j\thinspace a_j\thinspace p_j(u,i),
```

which is the true value function with weights $w_ja_j$. The system ranks exactly as if someone had changed the exchange rate, and the loss is whatever that wrong exchange rate costs; an online weight search, or re-estimating the head's scale on fresh data, finds $w_j/a_j$ and recovers everything. If instead the error depends on a segment $g(i)$ of the item or user (new creators, a country, a device), $\hat p_j=a_j(g)\thinspace p_j$, the system ranks as if each segment had its own weights. No single weight vector reproduces the true ranking, because the comparison between an item of segment $A$ and one of segment $B$ uses different exchange rates, and the error **moves exposure between segments**. Retuning the global weights trades one segment's error against the other's and cannot remove it; only segment-wise calibration (per-segment correction factors or isotonic maps, monitored by predicted-to-observed ratios per segment) does.

The laboratory makes the distinction concrete. Each of 20,000 requests picks the best of 50 candidates by $V=p_{\text{click}}+2\thinspace p_{\text{like}}$; half the candidates belong to segment B. With a calibrated like head the realized true value per request is 0.68066 and segment B wins 49.6% of slots. Inflating the like head by 1.5 for every item costs only 0.14% at the original weight, and the best retuned weight, 1.325 (close to $2/1.5$), recovers the full value. Inflating it by 1.5 only for segment B costs 4.06%, and even the best global weight (1.35) still loses 3.87%, with segment B winning 78% of slots instead of 50%. Aggregate calibration was nearly correct in the second case (half the items were well calibrated), which is why calibration must be checked by segment and why a ranker change that merely shifts a head's calibration on one slice can look like a ranking change in an experiment.

Two limits of scalarization belong in the same answer. A weighted sum can reach only the points of the trade-off between objectives that lie on the convex hull of what the system can achieve; a non-convex part of the Pareto frontier is unreachable by any weights (Chapter 58 of the ML book discusses the limits of scalarization), which is one reason guardrails are imposed as constraints rather than as further terms (Chapter 68). And weights tuned in one experiment are valid only for the calibration they were tuned with, so the calibration layer is part of the released bundle and a model release that changes calibration must be evaluated with the weights re-fitted.

```python
import numpy as np
# Value function V = p_click + w * p_like over two heads. Each request picks the best of 50 candidates.
# Half of the candidates come from segment B (say, new creators). Compare the true value obtained when
# the like head is (a) calibrated, (b) 1.5x too high everywhere, (c) 1.5x too high only in segment B,
# re-tuning the weight w over a grid in (b) and (c) to the value that maximizes true value.
vf_rng = np.random.default_rng(7802)
vf_R, vf_C, vf_w = 20_000, 50, 2.0
vf_click = vf_rng.beta(2, 30, (vf_R, vf_C))
vf_like = vf_rng.beta(1, 40, (vf_R, vf_C)) * (1 + 3 * vf_rng.random((vf_R, vf_C)))
vf_segB = vf_rng.random((vf_R, vf_C)) < 0.5
vf_true = vf_click + vf_w * vf_like
def vf_value(pred_like, w):
    pick = np.argmax(vf_click + w * pred_like, axis=1)
    rows = np.arange(vf_R)
    return vf_true[rows, pick].mean(), vf_segB[rows, pick].mean()
best = vf_value(vf_like, vf_w)
grid = np.linspace(0.5, 4.0, 141)
for name, pred in [("calibrated", vf_like), ("global x1.5", 1.5 * vf_like),
                   ("segment B x1.5", np.where(vf_segB, 1.5 * vf_like, vf_like))]:
    v0, sh0 = vf_value(pred, vf_w)
    vals = [vf_value(pred, w)[0] for w in grid]
    wi = int(np.argmax(vals)); v1, sh1 = vf_value(pred, grid[wi])
    print(f"{name:15s}: at w=2 value {v0:.5f} ({100*(v0/best[0]-1):+.2f}%), B share {sh0:.3f}; "
          f"best w={grid[wi]:.3f} value {v1:.5f} ({100*(v1/best[0]-1):+.2f}%), B share {sh1:.3f}")
```

## Slate composition

The ranker scores items independently, but users experience slates. **Re-ranking** composes the slate with considerations that per-item scores cannot express.

**Diversity.** A slate of ten nearly identical items is worse than ten individually best items suggests, because their values overlap. **Maximal marginal relevance** selects items greedily by

```math
i^\star=\arg\max_{i\notin S}\Big[\lambda\thinspace\text{rel}(i)-(1-\lambda)\max_{j\in S}\text{sim}(i,j)\Big],
```

trading relevance against similarity to items already selected, with $\lambda$ tuned online. **Determinantal point processes** select sets whose kernel matrix (relevance on the diagonal, similarity off it) has a large determinant, which rewards relevant and mutually dissimilar items jointly. Simpler rules cap the number of items per creator, category or topic within a window.

**Repetition and fatigue.** Users tire of seeing the same creator, topic, or item repeatedly; fatigue features (how many items from this creator were shown in the last hour) enter the ranker, and hard caps enter the re-ranker. **Purchase suppression** in e-commerce removes items just bought (unless consumable) and their close substitutes.

**Business and integrity rules.** Sponsored content slots (Chapter 80), legal and policy constraints, regional availability and age gating apply here, as constraints rather than score penalties (Chapter 68). **Exploration slots** reserve positions for exploration candidates. **Slate-level optimization** treats the slate as the decision, with models of how items interact (a strong item at the top raises engagement with the next); it is promising and hard to train and evaluate because the space of slates is enormous.

### Diversity as coverage of uncertain intent, and the greedy guarantee

MMR and per-creator caps are heuristics. A model of why diversity has value gives an objective and a guarantee. Suppose that on this request the user has one of several intents $j$ (cooking, football, a friend's posts), with probabilities $\pi_j$ inferred from history and session, and that item $i$ satisfies intent $j$ with probability $a_{ij}$, independently across items. The probability that the slate $S$ satisfies the user is

```math
f(S)=\sum_j\pi_j\Big(1-\prod_{i\in S}(1-a_{ij})\Big).
```

Ranking by each item's individual value $f(\lbrace i\rbrace)=\sum_j\pi_ja_{ij}$ fills the slate with items for the most likely intent, and each additional item for that intent adds little, because the intent is probably already satisfied. The marginal gain of adding $i$ to $S$ is

```math
\Delta_i(S)=f(S\cup\lbrace i\rbrace)-f(S)=\sum_j\pi_j\thinspace a_{ij}\prod_{l\in S}(1-a_{lj}),
```

which is non-negative, so $f$ is **monotone**, and which can only shrink when $S$ grows, since the product acquires more factors no larger than one, so $f$ is **submodular** (diminishing returns: $\Delta_i(S)\ge\Delta_i(T)$ whenever $S\subseteq T$). For a monotone submodular function under a cardinality constraint, the greedy algorithm that adds the item of largest marginal gain $k$ times achieves at least $1-1/e\approx0.632$ of the optimum (Nemhauser, Wolsey and Fisher, 1978). The proof is short. Let $S_t$ be the greedy set after $t$ steps and $O$ an optimal set of size $k$. By monotonicity and submodularity, $f(O)\le f(S_t\cup O)\le f(S_t)+\sum_{o\in O}\Delta_o(S_t)$, so some element of $O$ has marginal gain at least $(f(O)-f(S_t))/k$, and the greedy step gains at least that much. The gap $f(O)-f(S_t)$ therefore shrinks by a factor of at least $1-1/k$ per step, and after $k$ steps it is at most $(1-1/k)^kf(O)\le f(O)/e$.

The model explains what MMR approximates (subtracting a similarity penalty is a crude stand-in for the shrinking product) and when diversity does not pay: if one intent is certain ($\pi_j=1$) and items are strong ($a_{ij}$ near one), the first relevant item already satisfies it and the objective cares about little else, so the slate should then be ranked by other criteria. It also shows why the same greedy structure appears in intent-aware search diversification (Chapter 79) and why the determinantal point process of Chapter 54, whose log-determinant is submodular but not monotone, needs different guarantees. The laboratory draws 300 small instances (14 items, 5 intents, slates of 4) and compares with the brute-force optimum: greedy reaches on average 1.0000 of the optimum, never less than 0.9974, and finds the exact optimum in 96% of instances; ranking by individual value reaches 0.8845 on average and as little as 0.5509, below the greedy worst-case bound. The bound is a floor, not a forecast: on realistic instances greedy is usually near-optimal.

```python
import numpy as np
from itertools import combinations
# Probabilistic coverage of user intents: f(S) = sum_j pi_j * (1 - prod_{i in S} (1 - a_ij)).
# Compare greedy, top-k by individual value f({i}), and the brute-force optimum on small instances.
cov_rng = np.random.default_rng(7803)
def cov_f(S, pi, a):
    return float(pi @ (1 - np.prod(1 - a[list(S)], axis=0))) if S else 0.0
cov_g, cov_t, cov_k = [], [], 4
for _ in range(300):
    J, n = 5, 14
    pi = cov_rng.dirichlet(np.full(J, 0.7))
    topic = cov_rng.integers(0, J, n)                      # each item mostly serves one intent
    a = 0.05 * cov_rng.random((n, J)); a[np.arange(n), topic] = cov_rng.uniform(0.3, 0.9, n)
    opt = max(cov_f(S, pi, a) for S in combinations(range(n), cov_k))
    S = []
    for _ in range(cov_k):
        S.append(max((i for i in range(n) if i not in S), key=lambda i: cov_f(S + [i], pi, a)))
    single = np.argsort([-cov_f([i], pi, a) for i in range(n)])[:cov_k]
    cov_g.append(cov_f(S, pi, a) / opt); cov_t.append(cov_f(list(single), pi, a) / opt)
cov_g, cov_t = np.array(cov_g), np.array(cov_t)
print(f"greedy/optimum: mean {cov_g.mean():.4f}, worst {cov_g.min():.4f}, optimal in {np.mean(cov_g > 1 - 1e-12):.0%} of instances")
print(f"top-k by individual value/optimum: mean {cov_t.mean():.4f}, worst {cov_t.min():.4f}; bound 1-1/e = {1 - 1/np.e:.4f}")
```

### Find where a new item disappears

A store wants at least one slot for an eligible new item in a three-item recommendation panel. Define a new item as one added in the past seven days, and apply the same inventory and regional rules to all items. The main retriever learns from purchase histories and rarely proposes new items. A second retriever uses descriptions and images, so it can propose an item with no purchases.

In one request the history retriever proposes A, B and C with scores 0.94, 0.90 and 0.86. The content retriever proposes new item D, scored 0.72 by the same scoring model. If the pre-ranker keeps only the best three scores, the slate builder never sees D. The slot requirement must reach upstream. Keep D in a separate eligible-new pool until the slate is assembled, then fill the other two slots with A and B. If no eligible new item exists, document whether the slot returns to the general pool or whether the panel becomes shorter.

Track the fraction of requests with any eligible new candidate after retrieval, the fraction still having one after pre-ranking, and the fraction that shows one. Use the same eligibility definition for those counts. The first loss points toward retrieval or catalogue coverage. The second points toward the shortlist. The third points toward the slate rules. To find out whether the reserved slot helps users, randomize the policy at the user level and watch purchases, returns and repeat visits, alongside actual exposure of the new items.

## Exploration, cold start, and long-term value

**Feedback loops.** The system learns only from what it showed. Items it ranks highly get impressions, interactions and better estimates; items it ranks low get none and stay underestimated. Without intervention, exposure concentrates on a shrinking set of items and creators, new items cannot break through, and offline metrics computed on logged data cannot detect the loss (Chapter 72). The laboratory simulates this.

**Exploration** deliberately shows items with uncertain value. An exploration budget (a few percent of impressions) is allocated to candidates whose value is uncertain, chosen by Thompson sampling or upper-confidence bounds on their predicted engagement (Chapter 31), with **propensities logged** so that the data can be used for unbiased learning and evaluation. Exploration has a cost (some exploratory items disappoint) and a value (discovering good items, keeping estimates calibrated, reducing feedback-loop bias), and the budget is tuned by measuring both. **Safe exploration** restricts it to items that pass integrity filters and to users and contexts where a miss costs little.

**Cold-start items** have no interactions. They are represented by content embeddings (text, image, video and audio encoders), creator features, and the early engagement of a small exploration audience; **Bayesian smoothing** of their early rates (Chapter 73) prevents a few lucky impressions from promoting a poor item or a few unlucky ones from burying a good one. A dedicated fresh-content source and exploration budget ensure exposure. **Cold-start users** have no history: the system uses context (locale, device, time, referral source), onboarding interest selection, popular and trending content by segment, and learns quickly from the first session through real-time session features; exploration is especially valuable for them because each early interaction is very informative.

**Long-term value.** Short-term engagement and long-term satisfaction can conflict: sensational content raises immediate engagement and may reduce return visits. Approaches include adding long-term predicted outcomes (probability of returning tomorrow, of unsubscribing) to the value function; using **surrogate metrics**, short-term signals validated as predictors of long-term outcomes; weighting explicit satisfaction signals (surveys, "show less") heavily; running **long-term holdout** experiments (Chapter 96); and, cautiously, reinforcement learning formulations that optimize discounted future engagement (for example, REINFORCE-based slate recommendation with off-policy correction, Chen et al., 2019). **Ecosystem health** is part of long-term value: if new creators never receive exposure, supply dries up, so guardrails track exposure concentration (for example, the Gini coefficient of impressions across creators) and the share of impressions given to new creators.

### The value of an exploration budget

Product teams see the cost of exploration directly (exploratory impressions engage less) and its benefit only indirectly, so the budget needs a model. Consider a feed that exploits a set of $K$ slots with the items of highest estimated rate and spends a share $\beta$ of impressions showing new items to learn their rates. Exploring one new item for $n$ impressions costs about $n(\bar c_K-\bar c_{\text{new}})$ engagements, where $\bar c_K$ is the rate of the exploited item it displaces and $\bar c_{\text{new}}$ the mean rate of new items. It pays off if the item turns out to be better than the weakest exploited item, with rate $c_K$: then it is exploited for the rest of its life, earning a surplus of $(c_i-c_K)$ per exploited impression. The expected value of exploring it is therefore

```math
P(c_i>c_K)\thinspace\mathbb E[c_i-c_K\mid c_i>c_K]\thinspace E_{\text{remaining}}-n(\bar c_K-\bar c_{\text{new}}),
```

where $E_{\text{remaining}}$ is the exploitation exposure over its remaining life. Three design rules follow. The budget has an **interior optimum**: the cost per explored item is roughly constant, but the benefit falls as exploration succeeds, because the items it finds raise $c_K$, which lowers both the probability that the next item beats it and the surplus if it does. Exploration should go to **young** items, since $E_{\text{remaining}}$ is largest for them; an item about to expire is worthless to learn about. And the optimal budget **grows with turnover**: a catalogue whose items live longer or whose new items are more variable (a larger $`P(c_i>c_K)`$) deserves more exploration, which is why short-video feeds, where most content is new, explore more than catalogues of durable products.

The laboratory simulates such a feed for 240 rounds of 10,000 impressions: ten established items with a known rate of 0.05, twenty new items per round with rates drawn from a Beta(2, 48) distribution (mean 0.04, so most new items are worse than the established ones), a life of 30 rounds, and exploration in blocks of 100 impressions to the least explored and then youngest new items. Without exploration no new item is ever shown and the realized rate stays at 0.0499. A budget of 1% raises it to 0.0685, 5% to 0.0959, 10% to 0.1094 and 20% to 0.1111, the best of the budgets tried (the difference from 10% is within the spread across the three seeds); 30% gives 0.1042 and 40% gives 0.0962, because exploration then displaces items already known to be good. The optimum is a property of this simulated catalogue, not a universal number, but the shape (a steep gain from the first percent, a flat region, then a decline) is what the formula predicts. The same runs measure the **concentration of exposure** among new items by the Gini coefficient: 0.990 at a budget of 1% (95% of new items never shown), 0.785 at 20% and 0.590 at 40%. Exposure concentration is an ecosystem guardrail in its own right, because creators who are never shown stop creating; constraints that make each item's expected exposure proportional to its estimated merit (Singh and Joachims, 2018) are one formal version of it, and a minimum exploration floor for new items is the simple one.

```python
import numpy as np
# Exploration budget for new items. Each round 10,000 impressions; 10 established items with known
# CTR 0.05; 20 new items arrive per round with CTR ~ Beta(2, 48) (mean 0.04) and live 30 rounds.
# A fraction beta of impressions goes, 100 at a time, to the least-explored (then youngest) new items with fewer than
# 1,500 exploration impressions; the rest go equally to the 10 live items with the highest posterior mean.
eb_I, eb_new, eb_life, eb_cap, eb_T = 10_000, 20, 30, 1_500, 240
def eb_run(beta, seed):
    g = np.random.default_rng(seed)
    ctr = np.full(10, 0.05); a = np.full(10, 1e6 * 0.05); b = np.full(10, 1e6 * 0.95)
    born = np.full(10, -10**9); expl = np.zeros(10); expo = np.zeros(10)
    clicks = imps = 0.0
    for t in range(eb_T):
        c = g.beta(2, 48, eb_new)
        ctr = np.r_[ctr, c]; a = np.r_[a, np.full(eb_new, 2.0)]; b = np.r_[b, np.full(eb_new, 48.0)]
        born = np.r_[born, np.full(eb_new, t)]; expl = np.r_[expl, np.zeros(eb_new)]; expo = np.r_[expo, np.zeros(eb_new)]
        alive = (born < 0) | (t - born < eb_life)
        cand = np.flatnonzero(alive & (born >= 0) & (expl < eb_cap))
        n_exp = int(beta * eb_I)
        cand = cand[np.lexsort((-born[cand], expl[cand]))][: n_exp // 100]   # least explored, then youngest
        n_exp = 100 * len(cand)
        if n_exp:
            share = np.full(len(cand), 100)
            k = g.binomial(share, ctr[cand]); a[cand] += k; b[cand] += share - k
            expl[cand] += share; expo[cand] += share; clicks += k.sum(); imps += share.sum()
        live = np.flatnonzero(alive)
        top = live[np.argsort(-(a[live] / (a[live] + b[live])))[:10]]
        share = np.full(10, (eb_I - n_exp) // 10)
        k = g.binomial(share, ctr[top]); a[top] += k; b[top] += share - k
        expo[top] += share
        if t >= 60: clicks += k.sum(); imps += share.sum()
        if t < 60: clicks = imps = 0.0                       # burn-in
    newexp = np.sort(expo[10:]); n = len(newexp)
    gini = 1 - 2 * np.sum(np.cumsum(newexp)) / (n * newexp.sum()) + 1 / n if newexp.sum() else 1.0
    return clicks / imps, gini, np.mean(newexp == 0)
for beta in [0.0, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.4]:
    r = np.array([eb_run(beta, 7804 + s) for s in range(3)])
    print(f"exploration {beta:4.2f}: CTR {r[:,0].mean():.4f} (+/- {r[:,0].std():.4f}), "
          f"Gini of new-item exposure {r[:,1].mean():.3f}, new items never shown {r[:,2].mean():.1%}")
```

## Real-time personalization and continual learning

Users' intent changes within a session: someone who starts watching cooking videos wants more cooking now, regardless of their long-term profile. Real-time personalization separates **time scales** (Chapter 68). **Session state** updates within seconds of each event: the sequence of recent interactions, short-window counters, and a session interest vector, all read by the ranker as features. Positive and negative events update state differently (a skip after one second is a strong negative), and state **decays**, so that an accidental click does not dominate. The **read-your-own-interaction** problem, where the user's last action has not reached the state store when the next request arrives, is solved by having the client send recent actions with the request or by routing a session's requests to a replica that holds its state. **Nearline updates** of selected parameters (new items' embeddings, per-item bias terms, calibration) happen every few minutes. **Full model retraining** happens daily, with periodic from-scratch rebasing (Chapter 75).

Continual learning needs guards against instability and manipulation. Parameter updates are **clipped**; prediction changes between versions are bounded and monitored; each update is validated on a fresh holdout and on a fixed **anchor dataset** that detects regressions on stable behaviour; **replay** of older data prevents forgetting. Bad data must not propagate: suspicious event streams (bot bursts, coordinated engagement) are **quarantined** before they reach training; contributions are **trust-weighted** by account reputation. Rollback must restore model weights, optimizer state, online parameters and caches together (Chapter 77). Notably, real-time personalization through state and features, without any real-time model updates, already captures most of the benefit in many systems.

## Social feeds

A social feed ranks content from accounts the user follows, plus recommended content from accounts they do not. The **follow graph** is the primary candidate source, assembled by fan-out on write for ordinary accounts and fan-out on read for very popular ones (Chapter 71). Ranking emphasizes social signals: closeness to the author (interaction history, messaging), engagement by friends, and the likelihood of meaningful interaction (comments and shares among friends). **Network effects** complicate experiments, because a change that alters what one user posts or comments affects their friends' feeds (Chapter 96). Integrity (misinformation, harassment, spam) is filtered and down-ranked in re-ranking with classifiers from Chapter 81.

## E-commerce recommendations

Product recommendation adds commerce-specific structure. **Complementary versus substitute**: on a product page, "frequently bought together" should suggest complements (a case for the phone), while "similar items" suggests substitutes; the two relations are learned from different signals (co-purchase versus co-view, with directionality). **Purchase suppression** avoids recommending what was just bought, except consumables with predictable repurchase cycles. **Inventory, delivery and price** are fresh constraints and features: recommending out-of-stock or slow-to-deliver items wastes the slot. **Returns** make purchase an imperfect label; purchases net of returns, available weeks later, are the better objective. **Seller fairness** in marketplaces means monitoring and sometimes guaranteeing exposure for smaller sellers. **Agentic and conversational recommendation**, where a language-model assistant helps a shopper choose, uses the retrieval and ranking stack as a tool rather than replacing it.

## Language models in recommendation

Language models enter recommendation in several ways. As **encoders**, they produce item and user text embeddings that improve cold start and cross-domain transfer. As **generative retrievers**, sequence models generate the next item's identifier directly: items are assigned **semantic IDs**, short sequences of discrete codes obtained by residual quantization of their content embeddings, so that similar items share prefixes, and a transformer trained on user histories generates the codes of the next items (TIGER). **Generative recommenders** such as HSTU model long user action sequences with a transformer for both retrieval and ranking and have shown scaling-law-like improvements with compute in production (Zhai et al., 2024). As **conversational front ends**, they elicit preferences and explain recommendations. A language model should not replace approximate nearest-neighbour retrieval over hundreds of millions of items by reading the catalogue: the catalogue does not fit in a context, generating identifiers for unseen items requires constrained decoding over a valid-ID trie, and the cost per request would be orders of magnitude higher. Language models complement the cascade; they rarely replace it.

### Generative recommenders and their costs, 2024–2026

Several large deployments now report recommendation models that scale with compute in the way language models do. The claims below are taken from the papers' abstracts (checked 17 November 2026) and are the authors' measurements on their own platforms, not independent replications. Zhai et al. (2024) reformulate retrieval and ranking as sequential transduction over a user's action stream (HSTU); their abstract reports a 1.5-trillion-parameter model improving online metrics by 12.4%, deployment on several surfaces, and model quality scaling as a power law of training compute across three orders of magnitude. Zhang et al. (2024, Wukong) obtain a scaling law from stacked factorization machines rather than a transformer, which indicates that the scaling comes from architecture choices that let capacity grow usefully, not from attention as such. Deng et al. (2025, OneRec) replace the retrieve-and-rank cascade at Kuaishou with one encoder–decoder model that generates videos' semantic identifiers, with mixture-of-experts scaling and preference alignment, and report a 1.6% gain in watch time. Han et al. (2025, MTGR) report that dropping the hand-built cross features of conventional rankers degraded a generative model so much that scaling did not compensate, and keep them inside an HSTU-style model; the lesson is that the features carrying information about the user–item pair are not made obsolete by scale.

For a system designer the new question is cost. A generative recommender reads a long history (a long prefill) and emits a short, fixed-length output (a few semantic-ID tokens per item) with a wide beam, because many items must be produced per request; Sun et al. (2025, xGR) describe this workload as differing from LLM serving in exactly these respects, with decode steps made expensive by the beam width and the sorting of beams over a large item space. The capacity arithmetic of the "Serving, capacity, and cost" section therefore changes form: the per-request cost is dominated by the user-history prefill, which can be cached across a session, and by beam decoding, which grows with the number of items returned, rather than by per-candidate scoring. Whether one generative model replaces the cascade or becomes its first or last stage depends on that arithmetic, on freshness (new items need identifiers before they can be generated), and on the constrained decoding that keeps outputs inside the live catalogue.

## Evaluation

**Offline evaluation** uses temporally held-out interaction logs. Retrieval is measured by recall at $K$ of later-engaged items; ranking by NDCG, AUC and log loss per head, and calibration. Offline metrics have known limitations: logs contain only items the old policy showed, so a model that would surface different items cannot be evaluated on them; sampled metrics (ranking the positive among a few random negatives) can reverse model comparisons (Chapter 54); and per-item accuracy does not measure slate quality or long-term effects. **Counterfactual evaluation** with logged propensities estimates how a new policy would have performed on logged traffic using inverse propensity scoring or doubly robust estimators (Chapter 96); for slates it is much harder, since the probability of a whole slate under the logging policy is tiny, so estimators assume per-position or per-item independence (pseudo-inverse estimators) at the cost of bias. **Replay** evaluation of candidate generators asks how often the items users later engaged with appear in each source's output.

**Online evaluation** remains decisive. Experiments randomize by **user**, not by request, because a user's experience accumulates across requests and request-level randomization would mix policies within a session. Metrics include engagement, satisfaction surveys, retention and guardrails, measured long enough to pass **novelty effects** (users react to change itself) and to capture delayed outcomes. **Long-term holdouts** keep a small population on an older system for months to measure cumulative effects. **Interference** arises when treatment affects control: a ranking change that boosts certain creators changes what those creators post, which every user sees; creator-side or cluster randomization addresses it (Chapter 96). Interleaving compares rankers quickly for preference.

## Serving, capacity, and cost

The latency budget for a feed request of perhaps 150 ms at p99 is divided among parallel retrieval (tens of milliseconds, with per-source timeouts so that a slow source is dropped rather than delaying the request), merging and feature fetch, pre-ranking, ranking and re-ranking. Capacity estimates follow Chapter 69. For 350,000 requests per second at peak, each ranking 500 candidates, the ranker performs $1.75\times10^8$ candidate evaluations per second; at $10^8$ FLOPs per candidate that is $1.75\times10^{16}$ FLOP/s, about 60 accelerators at 30% utilization of $10^{15}$, before redundancy. An index of 500 million items with 128-dimensional 8-bit embeddings takes 64 GB per replica before index overhead. Feature traffic is the product of candidates and per-candidate features, served by co-located rows and caches (Chapter 73). Impression logging at 10 items per request and 300 bytes per item produces $1.5\times10^{10}\times10\times300\approx45$ TB per day.

Cost is reduced by caching candidate pools for users who return within minutes, caching user embeddings within sessions, **dynamic candidate budgets** (fewer candidates for low-engagement requests, more where marginal value is high), early-exit ranking, and distillation. Precomputing recommendations offline for inactive users (for email or notifications) avoids online cost entirely.

## Failure modes and diagnoses

**Engagement up, retention down.** The value function over-weights short-term engagement. Re-weight toward satisfaction and long-term signals, add negative-feedback heads, and run long-term holdouts.

**Watch time up, satisfaction down.** Long or addictive low-quality content is promoted; normalize for duration, weight satisfaction surveys and "show less" feedback, and add integrity signals.

**New creators receive almost no exposure.** Exploration budget is too small or exploration candidates are filtered by thresholds tuned for established items; allocate guaranteed exploration impressions with smoothed early-engagement estimates, and monitor creator-exposure concentration.

**Recommendations become repetitive.** Diversity constraints or fatigue features are missing or too weak, or the session state over-amplifies recent topics; strengthen MMR or caps, decay session state, and add a topic-exploration source.

**One candidate source silently disappears.** Its index failed to refresh, its service times out, or a filter removes all its candidates; monitor per-source contribution to final slates and alert on drops.

**Retrieval quality falls after an encoder deployment.** The query encoder and index are from different versions in some region or replica; enforce atomic, versioned switches and recall probes against exact search.

**Offline NDCG improves, online engagement falls.** Offline evaluation on logged data rewards reproducing the old policy, the new model surfaces items the logs cannot evaluate, or calibration of a head changed the value-function trade-off; check per-head calibration, look at the distribution of shown items, and rely on online experiments.

**Rankings unstable minute to minute.** Real-time features are noisy (counters on small windows), nearline updates oscillate, or the ranker is sensitive to small score differences; smooth features, bound update sizes, and add hysteresis to slate composition.

**Performance drops only for new users or recent content.** Cold-start paths broke (a content encoder failed, the fresh source stopped), or training data underrepresents them; monitor these cohorts separately.

**A feedback loop amplifies spam-like or misleading content.** Engagement-optimized ranking rewards content designed to provoke; integrity classifiers, quality signals in the value function, and trust-weighted engagement counters counter it.

## Integrity, manipulation, and privacy

Recommenders are targets. **Fake engagement** (bots, click farms, coordinated campaigns) inflates items' counters and embeddings; defences include bot detection, trust-weighted counting, rate limits on counted engagement per account, and anomaly detection on engagement velocity. **Shilling attacks** inject fake profiles to promote or demote items in collaborative filtering. **Creator manipulation** games known signals (clickbait thumbnails, engagement bait), which integrity models must track. **Privacy** requires honouring deletion requests across logs, features, embeddings and training data (Chapter 97), respecting personalization opt-outs with non-personalized fallbacks, and minimizing sensitive inferences. **Explanations** such as "because you watched X" come naturally from item-to-item sources and increase trust and control; users who can say "show less of this" give valuable negative feedback.

### Follow-up when candidate recall falls after a migration

A recommender uses six candidate sources with at most 500 entries each. The union contains at most 3,000 items before deduplication. After an index refresh, aggregate click-through rate barely moves, but a review finds that new items almost never appear. Run exact search with the same embeddings and compare its top candidates with the approximate index. This checks approximation error for the index's scoring function. Then compare both against relevant new items judged for the same requests. Exact nearest neighbors can still be poor product candidates if the embeddings or the source policy neglect new items.

Log source membership and eligibility through every stage of the ranking pipeline. If a candidate disappears at deduplication or an eligibility rule, raising ANN recall will not restore it. If candidates reach the ranker but are never displayed, inspect the rank and slate constraints. Run the same queries with the old and new matched encoder/index pairs before attributing the change to statistical drift or to the index.

## Worked design: a short-video feed

The prompt is "Design the recommendation system for a short-video feed like Reels or TikTok."

*Framing.* The decision is the next few videos to show in a vertical stream, one at a time, with immediate feedback (watch duration, skip, like, share, follow, comment). The primary objective is long-term satisfaction and retention; proxies are watch completion, likes, shares and follows; negatives are fast skips, "not interested" and reports; guardrails are latency, integrity, creator-exposure diversity and new-creator exposure.

*Scale.* 500 million daily users, about 175,000 feed requests per second on average and 350,000 at peak, each returning about 10 videos; 50 million new videos per day; a candidate pool of hundreds of millions of videos from the last weeks plus evergreen content; the p99 budget is about 150 ms server-side, and the client prefetches the next batch while the user watches.

*Architecture.* Retrieval from about ten sources returning 3,000 candidates in total: two-tower ANN on long-term and session interests, item-to-item from the last videos watched, followed creators, fresh videos via content embeddings, trending by locale, topic sources, and exploration. Filters remove seen videos (Bloom filter per user), integrity-flagged content and region-restricted videos. A distilled pre-ranker keeps 500. The ranker, a multi-task transformer over the user's last few hundred actions with candidate-conditioned attention, predicts completion, watch time (normalized by duration), like, share, follow, comment and fast skip. The value function weights these, tuned against retention. The re-ranker enforces creator and topic diversity, fatigue caps, integrity demotions and two exploration slots per batch.

*Learning.* Impression logs with positions, sources, scores, model versions and propensities; labels mostly arrive within the session, so training data is fresh within an hour. The ranker trains continuously on streaming data with daily rebasing; new videos' embeddings and engagement counters update in minutes; session state updates within a second through the streaming path, and the client sends its last actions with each request. Feedback loops are countered by exploration, Bayesian-smoothed early engagement for new videos, and creator-exposure guardrails.

*Evaluation.* Offline: recall of later-watched videos per source, per-head log loss, calibration and NDCG on held-out hours. Online: user-randomized experiments of at least two weeks with retention and satisfaction surveys, creator-side metrics for supply effects, and a long-term holdout.

*Failures.* Per-source timeouts; ranker fallback to the pre-ranker; trending-content fallback if personalization fails; atomic encoder–index releases; monitoring of per-source contributions, cohort metrics for new users and creators, and integrity rates.

The interviewer will likely probe exploration ("how does a new creator get discovered?"), the objective ("why not maximize watch time?"), real-time adaptation ("the user just skipped five cooking videos"), and scale ("traffic doubles during a global event"). Each has an answer in the sections above.

## Implementation laboratory

The laboratory checks the weighted logistic regression for watch time, compares MMR re-ranking with pure relevance, and simulates the feedback loop of greedy retraining against Thompson-sampling exploration.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(10)

# 1. Weighted logistic regression: positives weighted by watch time, negatives by 1.
# The learned odds approximate expected watch time per impression when clicks are rare.
n = 300_000
x = rng.normal(size=(n, 2))
p_click = 1 / (1 + np.exp(-(-3.0 + 0.8 * x[:, 0])))
clicked = rng.random(n) < p_click
mean_watch = np.exp(3.0 + 0.5 * x[:, 1])                 # seconds, given a click
watch = np.where(clicked, rng.exponential(mean_watch), 0.0)
X = np.vstack([x[clicked], x[~clicked]])                  # clicked impressions are positives,
y = np.concatenate([np.ones(clicked.sum()), np.zeros((~clicked).sum())])
w = np.concatenate([watch[clicked], np.ones((~clicked).sum())])   # weighted by watch time; negatives weight 1
model = LogisticRegression(C=1e6, max_iter=2000).fit(X, y, sample_weight=w)
odds = np.exp(model.decision_function(x))
expected = p_click * mean_watch
print(f"correlation(log odds, log E[watch]) = {np.corrcoef(np.log(odds), np.log(expected))[0, 1]:.3f}")
print(f"mean odds {odds.mean():.2f} s vs mean expected watch time per impression {expected.mean():.2f} s")
```

```python
# 2. MMR re-ranking: relevance vs diversity across topic clusters.
n_items, n_topics = 400, 8
topic = rng.integers(0, n_topics, n_items)
centers = rng.normal(size=(n_topics, 16))
emb = centers[topic] + 0.3 * rng.normal(size=(n_items, 16))
emb /= np.linalg.norm(emb, axis=1, keepdims=True)
rel = rng.random(n_items) + 0.6 * (topic == 0)               # the user's favourite topic scores higher
def mmr(rel, emb, k, lam):
    chosen = []
    for _ in range(k):
        if chosen:
            sim = (emb @ emb[chosen].T).max(axis=1)
        else:
            sim = np.zeros(len(rel))
        score = lam * rel - (1 - lam) * sim
        score[chosen] = -np.inf
        chosen.append(int(np.argmax(score)))
    return chosen
for lam in [1.0, 0.8, 0.6, 0.4]:
    s = mmr(rel, emb, 10, lam)
    print(f"lambda {lam:.1f}: mean relevance {rel[s].mean():.3f}, distinct topics {len(set(topic[s]))}")
```

```python
# 3. Feedback loop: a greedy system retrained on its own logs vs Thompson-sampling exploration.
n_items, rounds, per_round, slate = 2_000, 60, 20_000, 1
true_ctr = rng.beta(2, 40, n_items)
def run(policy):
    clicks = np.zeros(n_items); shows = np.zeros(n_items)
    seed = rng.choice(n_items, 100, replace=False)           # initial logs cover only 100 items
    shows[seed] = 200; clicks[seed] = rng.binomial(200, true_ctr[seed])
    total_clicks = 0
    for _ in range(rounds):
        if policy == "greedy":                                 # rank by smoothed CTR, no exploration
            score = (clicks + 1) / (shows + 40)
            score[shows == 0] = 0.0                            # unseen items have no logged evidence
            probs = np.zeros(n_items); probs[np.argsort(-score)[:50]] = 1 / 50
        else:                                                  # Thompson sampling over a Beta posterior
            samples = rng.beta(clicks + 2, shows - clicks + 40, size=(200, n_items))
            winners = samples.argmax(axis=1)
            probs = np.bincount(winners, minlength=n_items) / 200
        shown = rng.choice(n_items, per_round, p=probs)
        c = rng.random(per_round) < true_ctr[shown]
        np.add.at(shows, shown, 1); np.add.at(clicks, shown, c)
        total_clicks += c.sum()
    coverage = np.mean(shows > 0)
    best = np.argsort(-true_ctr)[:20]
    return total_clicks / (rounds * per_round), coverage, np.mean(shows[best] > 0)
for policy in ["greedy", "thompson"]:
    ctr, cov, found = run(policy)
    print(f"{policy:9s}: realized CTR {ctr:.4f}, catalogue coverage {cov:.2f}, "
          f"share of the 20 truly best items ever shown {found:.2f}")
print(f"best possible CTR {np.sort(true_ctr)[-1]:.4f}, average item {true_ctr.mean():.4f}")
```

The weighted logistic regression's log-odds track the log of expected watch time per impression almost perfectly (correlation 0.999), which is what ranking needs; their mean (1.55 s) exceeds the true mean (1.39 s) by about 11%, the $1/(1-P)$ factor of the identity plus the logistic model's approximation of a product of two effects, so the odds should be recalibrated if used as an absolute estimate. MMR with $\lambda=0.8$ still picks ten items from the favourite topic; at $\lambda=0.6$ it covers five topics for an 11% loss of mean relevance, and at 0.4 all eight. The feedback-loop simulation shows the greedy system locked into the 100 items its initial logs happened to cover: after 60 rounds it has shown 5% of the catalogue, found one of the 20 truly best items, and realized a CTR of 0.067, barely above the catalogue average of 0.048. Thompson sampling explored 54% of the catalogue, found 14 of the 20 best items, and realized a CTR of 0.26, close to the best item's 0.29, despite spending impressions on exploration.

## Interview questions with model answers

**"Why use multiple retrieval sources instead of one embedding model?"** No single retriever captures every reason a user might want an item: embeddings capture general interest, item-to-item captures session continuation, social sources capture relationships, fresh and trending sources capture items with no history. Multiple sources raise recall and robustness, and their budgets can be tuned by marginal contribution.

**"How do you rank by several objectives?"** Predict each outcome with a calibrated multi-task model and combine predictions in a value function whose weights are tuned in online experiments against long-term metrics, with negative-feedback terms and guardrails.

**"How does a new video get its first views?"** A fresh-content source retrieves it by content embedding, an exploration budget gives it impressions with Thompson sampling or similar, early engagement is smoothed with a prior, and successful videos graduate to the main sources as their counters and embeddings mature.

**"Why randomize experiments by user rather than request?"** A user's experience and behaviour accumulate across requests; mixing policies within a user contaminates both arms and prevents measuring cumulative effects such as retention.

**"How do you adapt to what the user is doing right now?"** Session features and sequences updated by a streaming path within seconds, read by the ranker, with decay; the client sends recent actions to avoid the read-your-own-write gap; no need for per-click model updates.

**"Why not just recommend the most popular items?"** Popularity is a strong baseline and the right fallback for cold start, but it ignores individual taste, concentrates exposure, and degrades discovery; personalization beats it for users with history.

## Hard interview questions with worked answers

**Q1 (diagnosis). "After launching a new ranker, watch time per user rose 3% but the share of users returning the next day fell 0.5%. What do you do?"** The proxy and the objective diverged. Check what changed in the shown content: longer videos, more of certain topics, more repetitive sessions, fewer videos from followed creators. Check negative feedback and survey satisfaction. If the ranker increased watch time by promoting content that is consumed but not valued, re-weight the value function toward satisfaction and return-related signals (predicted probability of returning, explicit positive feedback), normalize watch time for duration, and evaluate with retention as the primary metric in a longer experiment. Do not ship on watch time alone.

**Q2 (exploration budget). "Product asks you to cut exploration from 5% to 1% of impressions because exploratory items have 20% lower engagement. How do you respond?"** The 20% lower engagement on exploration impressions is the visible cost; the benefits are invisible in the same metric: new items and creators discovered, estimates kept calibrated, feedback-loop narrowing prevented, and supply sustained. Quantify both: run an experiment with different exploration rates measured over weeks on total engagement, new-creator retention and catalogue coverage, and estimate the value of items discovered through exploration (their later engagement). Make exploration more efficient (target uncertainty, not randomness; restrict to low-cost contexts) before cutting it.

**Q3 (consistency between stages). "Retrieval was retrained with a new objective and its recall@500 rose 4%, but online engagement fell. Why?"** Recall was measured against items users later engaged with, but the ranker was trained on candidates from the old retriever, so the new candidate distribution is out of its training distribution, and it may score new kinds of candidates poorly. Also, the items gained may be ones the ranker would not rank highly anyway, while items lost were the ranker's favourites. Measure recall of the ranker's top items (end-to-end), retrain or fine-tune the ranker on candidates from the new retriever, and evaluate the cascade jointly online.

**Q4 (cold-start users). "Design a user's first five minutes."** Start with context-based popular content (locale, language, device, time, acquisition source), optionally an interest picker, and a high share of diverse exploration so that every interaction is informative. Update session state after each action; weight early signals strongly but with decay. Use a model trained specifically on first-session data, since generic models are trained mostly on established users. Measure first-day and first-week retention as the objective, because early experience strongly predicts it.

**Q5 (pre-ranker depth). "Measured on logged candidate sets, only 82% of the ranker's top ten survive the pre-ranker's cut to 100. Should we double the cut?"** First locate the cause. Under the Gaussian-copula model of this chapter, 82% at $N=100$ out of 3,000 corresponds to a stage correlation of about 0.8, and the same model says that 95% recall then needs a cut of about 260, so doubling to 200 would raise recall only to about 92% at twice the ranker cost. Raising the correlation is usually cheaper: distil the pre-ranker from the ranker's scores on the candidates retrieval actually returns, weighting the upper tail, and add the cheap features the ranker relies on most. Check the opposite risk before enlarging the cut at all: the ranker has rarely seen candidates from below the old cut, so its scores there are extrapolations; train it on candidate sets from the new configuration, or on a logged random sample of rejected candidates, before trusting deeper cuts.

**Q6 (calibration by segment). "After a ranker release, overall predicted-to-observed like rate is 1.02, yet creators in one country lose a quarter of their impressions and complain. What happened?"** An aggregate calibration ratio can be correct while one segment's head is miscalibrated in the opposite direction from another's. A global miscalibration only changes the effective exchange rate between heads, which weight tuning absorbs; a segment-specific one makes the system rank the two segments with different exchange rates, which moves exposure between them and cannot be repaired by any single weight vector. Compute predicted-to-observed ratios per head and per segment (country, creator age, content type), compare them with the previous release, and fix with per-segment calibration in the released bundle; then re-fit the value-function weights, since they were tuned for the old calibration.

## Exercises

**Exercise 78.1.** A video has 2 likes in 10 impressions; another has 300 likes in 10,000. With a Beta(1, 49) prior, which has the higher smoothed like rate?

*Solution.* $(2+1)/(10+50)=0.05$ and $(300+1)/(10{,}000+50)\approx0.030$. The first is higher even after smoothing, but its estimate is far less certain; exploration should show it more to find out.

**Exercise 78.2.** With MMR and $\lambda=0.7$, item A has relevance 0.9 and maximum similarity 0.95 to the selected set; item B has relevance 0.7 and maximum similarity 0.2. Which is chosen?

*Solution.* A: $0.63-0.285=0.345$. B: $0.49-0.06=0.43$. B is chosen.

**Exercise 78.3.** A feed serves 200,000 requests per second, retrieves 2,000 candidates per request, and fetches 30 item features per candidate. How many feature values per second must be served, and how does caching hot items help?

*Solution.* The unbatched count is $1.2\times10^{10}$ feature values per second. If 10% of the catalogue accounts for 80% of candidate accesses and all those accesses hit in-process cache, 20% of candidate slots still need remote features. That is a fivefold reduction in candidate slots sent remotely. A remote request can carry multiple IDs, and a batch may contain duplicates. To estimate request rate and bytes on the network, count distinct misses after deduplication and include payload size, batch limits and fan-out. A hot cache also changes which item cohorts remain on the remote path, so check freshness and failure behavior for those items.

**Exercise 78.4.** Why is the offline recall of a candidate source measured against items users later engaged with a biased estimate of its value?

*Solution.* Users could only engage with items the old system showed, so items that the source would find and the old system never showed cannot count as hits. The metric favours sources similar to the existing system, which is why online tests and exploration data are needed.

**Exercise 78.5.** An e-commerce "frequently bought together" module recommends phone cases for a phone and other phones for a phone. Which signal produces each, and which is correct for the module?

*Solution.* Co-purchase within an order produces complements (cases); co-view or co-search produces substitutes (other phones). The module needs complements, learned from co-purchase with directionality (cases are bought after phones, not phones after cases).

**Exercise 78.6.** Under the Gaussian-copula model of the pre-ranker, what is the stage recall when $\rho=1$, and when $\rho=0$? Interpret.

*Solution.* With $\rho=1$ the two orderings agree, so recall is 1 whenever $N\ge k$. With $\rho=0$ the pre-ranker's cut is independent of the ranker's choice, so recall is $N/M$, the same as keeping a random subset. Real pre-rankers lie between, and the integral says where.

**Exercise 78.7.** Two intents have probabilities 0.7 and 0.3. Items A and B each satisfy the first intent with probability 0.8 and the second with probability 0; item C satisfies the second with probability 0.8. Which pair maximizes the probability that a slate of two satisfies the user, and which pair does ranking by individual value choose?

*Solution.* Individual values are 0.56, 0.56 and 0.24, so ranking picks A and B: $0.7(1-0.2^2)=0.672$. The pair A and C gives $0.7\times0.8+0.3\times0.8=0.80$. Greedy picks A, then compares the gains of B ($0.7\times0.8\times0.2=0.112$) and C ($0.3\times0.8=0.24$) and chooses C, the optimum.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "Recommendation Systems" contained 40 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Start by Defining What “Recommendation” Means.** Suppose the interviewer says: “Design a recommendation system for Amazon.” That is still too vague. A homepage recommender is different from “customers also bought,” which is different from search ranking, which is different from product-detail recommendations, which is different from email recommendations. For this step, assume the goal is:

```math
\text{user/context} \rightarrow \text{top 20 personalized products}
```

Assume approximately 100M daily active users, 500M active products, and perhaps 100K peak recommendation requests per second. Suppose the end-to-end recommendation budget is 100 ms p99. We also assume session behavior should influence recommendations within seconds. These assumptions immediately imply that exhaustive full-catalog scoring is impossible.

**Why Full-Catalog Ranking Is Impossible.** Suppose the ranking model takes only $10\mu s$ to score one user-item pair. That sounds extremely fast. But with 500M items: $500M\times10\mu s = 5000s$. That is about 83 minutes per request if done sequentially. Massive parallelism helps, but not remotely enough for a 100 ms endpoint. Therefore the problem must be decomposed. Instead of $500M\rightarrow20$, use something like:

```math
500M \rightarrow 10K \rightarrow 1K \rightarrow 100 \rightarrow 20
```

Different stages use different models because their computational constraints differ.

**Candidate Generation Is a Recall Problem.** Suppose the ideal product for a user is not retrieved. No downstream model can recover it. Therefore first-stage retrieval cares heavily about $\mathrm{Recall}@K$. Suppose there are five truly relevant products and the candidate generator returns four among its top 1000. Then $\mathrm{Recall}@1000 = \frac45 = 0.8$. Even a perfect ranker now has a ceiling of 80% relative to that relevant set. This leads to a critical design principle:

**retrieval optimizes inclusion; ranking optimizes ordering.**

These are not the same task.

**User-User Versus Item-Item Collaborative Filtering.** Classical collaborative filtering can compare users or items. User-user similarity: sim(u,v) identifies users with similar interaction profiles. Item-item similarity: sim(i,j) identifies items consumed by similar users. At huge scale, item-item approaches can be attractive because item relationships may be relatively stable and can be precomputed. For product-detail pages, item-to-item retrieval is especially natural. For example:

```math
\text{current item} \rightarrow \text{similar/co-purchased items}
```

**Why the Item Tower Must Be Independently Computable.** Suppose the model instead contains arbitrary cross-attention between user history and item description. Then $v_i$ depends on the current user. You cannot precompute it. Every request would require jointly evaluating: f(u,i) for 500M items. That destroys scalability. So the system requirement imposes a mathematical factorization:

```math
s(u,i) \approx F(u)^\top G(i)
```

for first-stage retrieval. This is one of the strongest examples of systems constraints determining model architecture.

**HNSW Intuition.** Hierarchical Navigable Small World graphs are a common ANN family. Items form a graph where nearby vectors are linked. Search starts from higher sparse layers, navigates toward the query, then refines in denser lower layers. The idea is analogous to navigating a road network rather than comparing the destination against every point on Earth. Important tuning parameters control graph connectivity and search breadth. Increasing search breadth usually improves recall but increases latency. HNSW tends to provide strong recall-latency trade-offs but can require substantial memory because of graph edges.

**IVF Intuition.** Inverted File indexing first clusters vectors. Suppose we have C coarse centroids. Each item is assigned to a cluster. At query time, compare query against centroids, select a small number of clusters, and search only within those. Instead of searching all: N vectors, search perhaps $n_{\text{probe}}\ll C$ partitions. Increasing: $n_{\text{probe}}$ raises recall but also cost. IVF gives a natural partitioning structure for massive indexes.

**Encoder and Index Version Coupling.** Suppose item embeddings were produced by encoder: $g_{\phi_1}$. Then query tower is updated to $f_{\theta_2}$. If $f_{\theta_2}$ was trained with new item tower $g_{\phi_2}$, using: $f_{\theta_2}$ against old $g_{\phi_1}$ vectors can destroy retrieval. Therefore deployment artifact should be something like:

```math
A= ( f_\theta, g_\phi, \mathrm{index}(g_\phi) )
```

These components should be versioned and deployed compatibly.

**Why a Tree Ranker Can Still Be Excellent.** Suppose most features are already computed scalar features and embeddings are summarized by dot products. Then gradient-boosted trees can provide outstanding quality and very cheap CPU inference. They naturally learn nonlinear thresholds. They are easy to retrain. If a neural ranker improves little, the tree may be preferable. Do not assume neural retrieval implies neural ranking. Different stages can use different model families.

**Why a Neural Ranker May Win.** Suppose the ranker receives raw embeddings, session sequences, text representations, or other high-dimensional learned features. A neural model can jointly learn interactions. For example:

```math
u_{\text{session}} = \mathrm{Transformer}(i_1,\dots,i_T)
```

Then score:

```math
s_i = \mathrm{MLP}([ u_{\text{long}}, u_{\text{session}}, v_i, x_{\text{dense}} ])
```

This can capture complex nonlinear relationships that a conventional tree model may struggle to exploit efficiently.

**Logged Bandit Feedback.** For each request, the serving policy chooses ranking: $a_t$. Only outcomes for displayed items are observed. We do not observe: Y(i) for items never shown. This is partial-feedback data. A recommendation system is therefore fundamentally closer to a contextual bandit than ordinary supervised learning. Supervised rankers approximate the problem using logged interactions, but policy bias remains.

**Cold Start Is Also an Exploration Problem.** Even if content features make a good estimate, new items need exposure to collect behavioral evidence. If the system always prefers mature items with known high scores, new items can remain permanently underexposed. Thus cold start requires both representation and exploration. This distinction is important.

**Long-Term Plus Short-Term Representation.** A robust user state can combine: $u_{\text{long}}$ and $u_{\text{session}}$. For example:

```math
u_t = \mathrm{MLP}( [u_{\text{long}}; u_{\text{session}}] )
```

Long-term embedding may update daily. Session embedding updates every event. This gives freshness without recomputing the entire user history.

**Business Rules After Ranking.** Suppose ranker outputs: $[i_1,i_2,\dots]$. Before presentation, policy may enforce category diversity, seller constraints, sponsored-product placement, legal restrictions, availability, duplicate suppression, or delivery constraints. The final recommendation list is therefore: model score + system constraints. Do not claim the model alone controls final ordering.

**Why Request-Level Randomization Can Be Wrong.** Suppose one request uses model A. Next request from same user uses B. Model A changes what user clicks. That changes user state seen by B. The treatment arms interfere. This violates the clean experimental separation we want. User-level or session-level assignment can be more appropriate. This is an important experimentation detail.

**Capacity Estimation: ANN Index Memory.** Suppose 500M items. Dimension: 256. FP16 vectors: $256\times2 = 512\text{ bytes/item}$. Raw vectors: $500M\times512 = 256\mathrm{GB}$. With index overhead, perhaps substantially more. With 3 replicas, maybe approaching or exceeding: 1TB depending on ANN structure. That immediately suggests a distributed in-memory retrieval cluster.

**Capacity Estimation: Event Logging.** Suppose each recommendation shows 20 products. At 100K QPS, impression rate: 2M impressions/s. If each compact impression event is 200 bytes, raw log traffic: 400MB/s. Per day:

```math
400\mathrm{MB}/s\times86400 \approx34.6\mathrm{TB}/\mathrm{day}
```

This is why recommendation logging itself is a massive data system.

**Why an LLM Should Not Replace ANN Retrieval at 500M Scale.** A generative model cannot practically enumerate and compare 500M products per request. The catalog is also constantly changing. A structured retrieval layer provides freshness and scalability. The LLM may operate after retrieval. This follows the same cascade principle:

```math
\text{cheap scalable retrieval} \rightarrow \text{expensive reasoning}
```

**Retriever-Ranker Co-Training.** One approach periodically retrains ranker on candidate sets generated by current retrieval policy. The ranker then sees production-like negatives. Similarly, retrieval can learn from downstream ranker or teacher scores. This creates tighter co-adaptation. The downside is increased training complexity and coupling. Again, better component integration versus system modularity.

**User-Embedding Update Traffic.** Suppose 10M active users/hour each update embedding once. That is 2778 updates/s on average. Reasonable. If every interaction updates embedding and there are 2M events/s, write load becomes enormous. This may motivate incremental session state separate from long-term embedding. Capacity estimation should include write rate.

**Retrieval Healthy, Ranking Bad.** Suppose offline candidate recall is unchanged. But final recommendations degrade. Then inspect ranker inputs, feature skew, model version, calibration, and candidate distribution. Perhaps retrieval changed in subtle ways despite similar aggregate recall. Segment-level analysis can reveal distribution shift.

**Ranking Healthy, Business Metric Bad.** Suppose NDCG and click rate improve but purchases decline. Your training/evaluation objective is misaligned. Maybe model promotes curiosity-driving products. Revisit labels and business metric. This is an objective-design problem, not necessarily an architecture bug.

**Two-Tower Versus Cross-Encoder Summary.** For retrieval:

**two-tower wins because item embeddings are independently precomputable.**

For small-candidate reranking:

**cross-encoder can win because rich interactions become affordable.**

The right architecture is usually both. This answer should become instinctive.

**Matrix Factorization Versus Two-Tower Summary.** Matrix factorization is cheaper, simpler, and excellent for mature ID-based collaborative behavior. Two-tower supports rich user/item features and cold start. If side information adds little, matrix factorization may be sufficient. If new items and content matter, two-tower is more flexible. Again, baseline first.

**Content-Based Versus Collaborative Summary.** Content-based recommendation handles new items and semantic similarity. Collaborative recommendation captures behaviorally learned relationships and complements. Content may recommend two products that look alike but are substitutes. Collaborative may discover that seemingly unrelated products are commonly bought together. Strong systems often combine them.

**Pointwise Versus Pairwise Summary.** Pointwise is simple, scalable, calibrated, and often surprisingly strong. Pairwise aligns more directly with relative order. Use pairwise when ranking quality materially benefits and pair construction is manageable. Do not switch purely because the task is called ranking.

**Supervised Ranking Versus Bandits Summary.** Supervised ranking is stable and easy to operate. Bandits explicitly address exploration and partial feedback. Use bandits when exploration is valuable and reward is observable quickly enough. Do not introduce bandits without a real exploration problem.

**GBDT Versus Neural Ranker Summary.** GBDT is an excellent choice for structured scalar features and low-latency CPU serving. Neural models become more valuable for embeddings, sequences, multimodal features, and representation learning. Benchmark both when the problem is genuinely tabular-plus-embedding. There is no universal winner.

**The 45-Minute Recommendation Interview Structure.** In an actual interview, do not spend 30 minutes describing every ANN algorithm. You need a disciplined progression. In the opening minutes, clarify objective, surface, latency, catalog scale, user scale, freshness, and primary metric. Then propose multi-stage architecture. Spend the next portion on data and candidate generation. Then ranking and training objectives. Then serving/capacity. Finally evaluation, feedback loops, cold start, failure modes, and one or two key trade-offs. If the interviewer wants depth in one area, follow them. System design is interactive, not a memorized monologue.

**Follow-Up: “Why Not Use One Huge Transformer?”.** Because the full catalog contains hundreds of millions of items. A cross-interaction Transformer cannot score all user-item pairs within the latency budget. A large Transformer could still be used for user/session encoding or final reranking after retrieval. The right question is where its expressiveness justifies its cost. A single huge model is not automatically an end-to-end solution when the output space itself is enormous.

**Follow-Up: “Why Not Recommend the Most Popular Products?”.** Popularity is a very strong baseline. For new users, it may be the right fallback. But it ignores individual preference and session intent. It can also amplify winner-take-all exposure. A personalized system should outperform popularity enough to justify its complexity. Never dismiss popularity as “too simple”; it is an important baseline and fallback.

**Follow-Up: “Why Not Update Every User Embedding After Every Click?”.** If update is cheap and immediate intent matters, that may be worthwhile. But if user tower is large, recomputation after every click may be expensive. A hybrid session representation can update cheaply while long-term embedding stays stable. Use event-driven updates only where freshness has measurable value.

**Follow-Up: “What if ANN Recall Is Only 80%?”.** Determine whether increasing search breadth can recover recall within latency budget. If not, perhaps embeddings are poor rather than ANN configuration. Compare against exact nearest-neighbor recall. Add multiple candidate sources. Potentially increase candidate count. The important distinction is ANN approximation recall versus: semantic/recommendation recall. Do not conflate them.

**Follow-Up: “New Items Get No Traffic. What Do You Do?”.** Use content embeddings so they can be retrieved before collaborative interactions exist. Allocate controlled exploration traffic so we can collect behavioral evidence. Use priors or smoothed statistics instead of zero-history engagement rates. Monitor new-item exposure separately. This addresses both representation cold start and data cold start.

**Follow-Up: “CTR Improved but Revenue Fell.”.** Then CTR was likely an insufficient objective or the new model shifted users toward low-conversion clicks. Inspect conversion funnel:

```math
\mathrm{impression} \rightarrow \mathrm{click} \rightarrow \mathrm{cart} \rightarrow \mathrm{purchase}
```

Check average order value, returns, and downstream outcomes. Potentially train multi-task purchase/conversion models or rank by expected business/customer value rather than CTR. This is an objective problem.

**Follow-Up: “Recommendation Latency Doubled.”.** Decompose by stage. Check feature service, ANN, pre-ranker, ranker, reranker, and orchestration. Look at p99, not just mean. Check whether candidate count increased. Check cache hit rates. Check model version computational cost. Check index fan-out and network. Do not immediately optimize the model. First identify the critical-path regression.

**Follow-Up: “The Model Recommends Only Popular Products.”.** Potential causes include exposure bias, popularity-heavy negative sampling, insufficient exploration, user features weaker than item popularity, or objective optimization that genuinely rewards high-volume items. Measure exposure concentration and long-tail recall. Then decide whether this is undesirable under product goals. Potential mitigations include debiasing, diversity reranking, exploration, reweighting, and improving personalized signals.

**Follow-Up: “How Do You Handle Anonymous Users?”.** Use contextual/session signals. Current page, query, recent clicks, country, device, and trending/popular content can drive recommendations. As session grows, build a temporary session embedding. When authenticated history becomes available, combine it with session state. Avoid requiring a long-term user ID for basic relevance.

**Follow-Up: “How Do You Handle a 10× Traffic Spike?”.** Autoscale if startup time permits. Use cached candidates or precomputed recommendations. Reduce candidate counts. Skip expensive reranking. Load shed low-priority traffic. Preserve the core retrieval/ranking path. Ensure feature and ANN layers can scale independently. A mature recommender should have a degraded mode rather than fail completely.

**What the Interviewer Is Really Testing.** A recommendation question is rarely testing whether you remember the phrase “two-tower model.” It is testing whether you understand why it exists. The chain should be 500M catalog implies: cannot score everything which implies: retrieval stage which implies: indexable representation which suggests: independently computed item vectors which leads naturally to two-tower / matrix-factorization-style architecture. That reasoning is much stronger than naming the architecture first.

## Fundamentals and follow-up

### Ranking and exposure

**Fundamentals.** The only relevant item for this user starts in fifth place. A reranker moves it to second. How does the top-three hit indicator change?

**Follow-up.** A feed change increases clicks by showing more items per session. Give an evaluation design for sustained user value.

### Worked solutions

**Fundamentals.** The original top three contain no relevant item under the stated example. After reranking they include this item, changing the hit indicator from zero to one.

**Follow-up.** Randomize users to fixed feed variants over a declared window. Compare per-assigned-user outcomes such as meaningful interactions or return rate, and monitor dwell time and negative feedback. Track items viewed as a mechanism measure. A larger inventory can raise raw clicks even if quality per impression falls.

## Further reading

Paul Covington, Jay Adams and Emre Sargin, "Deep neural networks for YouTube recommendations" (RecSys 2016), introduces the two-stage architecture and weighted logistic regression for watch time. Zhe Zhao et al., "Recommending what video to watch next: a multitask ranking system" (RecSys 2019), presents MMoE ranking with a shallow position tower. Minmin Chen et al., "Top-K off-policy correction for a REINFORCE recommender system" (WSDM 2019), applies reinforcement learning with propensity correction. Guorui Zhou et al., "Deep interest network" (KDD 2018). Jaime Carbonell and Jade Goldstein, "The use of MMR, diversity-based reranking" (SIGIR 1998). Laming Chen et al., "Fast greedy MAP inference for determinantal point process to improve recommendation diversity" (NeurIPS 2018). Shashank Rajput et al., "Recommender systems with generative retrieval" (NeurIPS 2023), introduces TIGER, and Jiaqi Zhai et al., "Actions speak louder than words: trillion-parameter sequential transducers for generative recommendations" (ICML 2024), HSTU. Adith Swaminathan et al., "Off-policy evaluation for slate recommendation" (NeurIPS 2017). George Nemhauser, Laurence Wolsey and Marshall Fisher, "An analysis of approximations for maximizing submodular set functions" (Mathematical Programming, 1978), proves the greedy guarantee. Ashudeep Singh and Thorsten Joachims, "Fairness of exposure in rankings" (KDD 2018). Zhuoran Liu et al., "Monolith: real time recommendation system with collisionless embedding table" (2022). Buyun Zhang et al., "Wukong: towards a scaling law for large-scale recommendation" (ICML 2024); Jiaxin Deng et al., "OneRec" (2025); Ruidong Han et al., "MTGR" (2025); Qingxiao Sun et al., "xGR: efficient generative recommendation serving at scale" (2025). Chapter 54 develops the models used here, and Chapter 96 the experiments.

**Primary course material (Appendix E).** [D08: Recommendation and ranking systems papers](source:D08).
