# Recommendation and feed systems

A shopper opens a home page with room for ten products. The service has to find candidates in a large catalogue, decide which are worth scoring, and choose a set that makes sense together. If a new product never enters the candidate list, even a perfect ranker cannot show it. If the first three products are near duplicates, a good score for each still yields a poor page.

We will follow these decisions from retrieval to the displayed list, then look at what the resulting clicks, purchases and returns actually tell us. Start by naming the surface and what a good recommendation should accomplish on it.

## Defining the problem

A recommendation system chooses a **slate**, an ordered set of items, for a user on a surface at a moment. The surface matters. A home feed is open-ended exploration; a "related items" module on a product page is anchored to one item; a short-video stream shows one item at a time with immediate feedback on each; an email digest is batch and must earn the open; a notification interrupts and must be worth it. Each surface has its own candidates, signals, latency and objective.

**Objectives** should be stated as a hierarchy (Chapter 68). The **primary objective** is usually long-term user value: retention, satisfaction, return visits, purchases net of returns. **Proxies** that can be predicted per impression include clicks, watch time, completion, likes, shares, comments, follows, saves, add-to-cart and purchases, and **negative signals** include skips, hides, "not interested", unfollows, reports and returns. **Guardrails** cover latency, integrity (policy-violating content, spam), creator or seller ecosystem health (the share of exposure reaching new creators, concentration of exposure), diversity, and fairness. Optimizing a single engagement proxy reliably produces pathologies: clickbait under CTR, long low-quality videos under raw watch time, outrage under comments. Systems therefore combine several predicted outcomes in a value function whose weights are tuned against long-term metrics in experiments.

**Scale** shapes everything. A short-video platform might have 500 million daily users, each loading 30 batches of feed per day, so $1.5\times10^{10}$ requests per day, about 175,000 per second on average and 350,000 at peak; a catalogue of billions of videos of which hundreds of millions are recent enough to matter; and billions of interaction events per hour. Scoring every item for every request is impossible, which forces the cascade.

Work out what "impossible" means. Suppose a small model needs only 10 microseconds to score one video for one user, and the catalogue has 500 million videos. Scoring all of them takes $5\times10^8\times10^{-5}=5{,}000$ seconds, or 83 minutes, for a single request. A thousand cores working together would still need 5 seconds. The answer has to arrive in about a tenth of a second.

The way out is to spend little on most items and much on a few. A typical sequence goes from 500 million items to 3,000 with a very cheap search, to 500 with a small model, and to the final 10 with a large model and the page rules. Such a sequence of filters is called a **cascade** or a **funnel**.

The cheap search in the first step works only for a special kind of model. If the score mixes user and item in an arbitrary way, nothing can be computed before the user arrives. If the score is a dot product $F(u)^\top G(i)$ of a user vector and an item vector, all the item vectors $G(i)$ can be computed in advance and organized in an index. When a request arrives, only $F(u)$ is computed, and the index finds the items with the largest products without visiting all of them. So the size of the catalogue leads to the two-tower model of Chapter 54, and not the other way round.

## The architecture

Figure 78.1 shows the standard architecture. On the **online path**, a request arrives with the user, context and session; **candidate generation** queries many sources in parallel, each returning hundreds to thousands of items; the candidates are merged, deduplicated and filtered for eligibility; a **pre-ranker** reduces thousands to hundreds; the **ranker** scores the remaining few hundred with a heavy multi-task model; a **re-ranker** composes the final slate under diversity, freshness, integrity and business constraints, inserting exploration slots; and the response is logged with full context. On the **streaming path**, interaction events update session state, real-time counters and fresh-item indexes within seconds. On the **offline path**, training data is assembled from impression logs and matured outcomes, models are retrained, item embeddings recomputed and indexes rebuilt.

![Figure 78.1. A recommendation system. Many retrieval sources feed a cascade of increasingly expensive models; a re-ranker composes the slate; impression and outcome logs feed both real-time state and offline training.](../diagrams/sd-recsys-architecture.pdf)

Each stage optimizes something different. Retrieval maximizes **recall** of items the final ranker would choose, within a compute budget; ranking optimizes **ordering** within the retrieved set; re-ranking optimizes the **slate** as a whole. The stages are trained on different distributions: retrieval learns to separate relevant items from the whole catalogue, ranking learns to order the kind of candidates retrieval returns. Keeping them consistent, and diagnosing which stage is responsible when quality falls, is a central skill.

The order of the stages sets a hard limit. Suppose five products in the catalogue would really suit this shopper, and retrieval returns four of them among its 1,000 candidates. The recall is $4/5=0.8$. The best ranker in the world can now show at most four of the five. An item lost early cannot be recovered later, while an irrelevant item that gets through can still be removed. This is why the first stages are judged by what they lose, and the last ones by the order they produce.

## Candidate generation

No single retriever captures everything, so production systems use many **candidate sources**, each with a budget:

- **Embedding retrieval.** A two-tower model encodes the user (long-term history, recent session, context) into a query vector and searches an approximate nearest-neighbour index of item embeddings (Chapters 54 and 82). It captures general interest and generalizes to items the user has never interacted with similar ones of.
- **Item-to-item retrieval.** For each of the user's recent items, retrieve items frequently co-engaged with it (co-occurrence, item-based collaborative filtering, graph walks). It is fast, interpretable ("because you watched X"), and strong for session continuation.
- **Social and subscription sources.** Content from accounts the user follows, friends' interactions, creators they engage with, groups and communities.
- **Fresh content.** A source dedicated to recently created items, which have no interactions yet, retrieved by content embeddings and given exploration budget.
- **Trending and popular.** Items gaining engagement now, segmented by locale, language and topic; essential for new users and for breaking events.
- **Topic or interest sources.** Items from categories the user has engaged with, from explicit interests chosen at onboarding, or from search history.
- **Exploration.** Items deliberately outside the user's established interests, to learn about them.

### Item-to-item from a purchase table

The second source in this list, item-to-item retrieval, needs no neural network, and it is often the first thing worth building. The idea is called **collaborative filtering**: use what many people did together to guess what one person may want, without looking at what the items are. Here is a small shop with five customers.

| Customer | Bought |
|---|---|
| 1 | phone, case, book |
| 2 | phone, case |
| 3 | phone, charger, book |
| 4 | book, lamp |
| 5 | book |

What goes with a phone? Count the customers who bought both items: the case shares 2 customers with the phone, the book 2, and the charger 1. The case and the book are tied, but the book was bought by almost everybody. It would share customers with any product. We correct for this by dividing by the popularity of the two items. If $C_{ij}$ customers bought both, $C_i$ bought $i$ and $C_j$ bought $j$, use

```math
\text{sim}(i,j)=\frac{C_{ij}}{\sqrt{C_i\thinspace C_j}} .
```

This is the cosine between the two columns of the purchase table, when each purchase is written as 1 and each absence as 0. The dot product of two such columns counts the shared customers, and the length of a column is the square root of its number of ones. The phone has 3 buyers, the case 2, the book 4 and the charger 1. The case gets $2/\sqrt6\approx0.816$, the book $2/\sqrt{12}\approx0.577$ and the charger $1/\sqrt3\approx0.577$. The case now wins.

The charger's score rests on one customer, so it should be trusted less. A common repair multiplies by $C_{ij}/(C_{ij}+m)$, where $m$ is chosen on validation data. With $m=1$ the three scores become 0.544, 0.385 and 0.289. For a customer with several purchases, add the similarities to each of them. Customer 2 owns a phone and a case. The book gets 0.577 from the phone and $1/\sqrt8\approx0.354$ from the case, 0.931 in total before the repair, and the charger gets 0.577.

The table of similarities is computed overnight, and only the best 100 or so neighbours of each item are stored. At request time the service looks up a few short lists. The overnight job does not compare all pairs of products. It goes through the customers and adds one to each pair that a customer bought: a history of 20 products gives $20\times19/2=190$ pairs. A history of 10,000 products, probably a reseller or a robot, would give 50 million pairs, so long histories are cut or sampled.

One could compare customers instead: find people with similar purchases and recommend what they bought. This is user-to-user filtering. Large services usually prefer items, because an item's neighbours change slowly and can be stored, while a customer's neighbours change with every purchase.

**Matrix factorization** goes one step further. It learns a short vector for every customer and every item so that their dot product is high where there was an interaction (Chapter 54 derives it, also for clicks and purchases, where an empty cell does not mean dislike). It can connect two items that were never bought by the same person, through other items. But it has a vector only for the customers and items present in training. A **two-tower** model computes the vectors from features, such as the title and the image, so a product added this morning has one too. If nearly all items are old and have many interactions, matrix factorization may be just as good and is simpler. If items are new all the time, the towers earn their cost.

Methods that compare descriptions of items are called **content-based**. They handle new items, but they find what looks similar: for a phone, other phones. Purchases reveal that a phone goes with a case, which looks nothing like it. Most systems use both.

### Merging and filtering the sources

Each source returns its candidates with a score and a source label. **Fusion** merges them. Simple systems allocate quotas per source; more refined systems learn source weights per user or context, or let the pre-ranker decide. Deduplication removes repeats across sources and near-duplicate content (re-uploads, reposts) using content hashes and embedding similarity. **Eligibility filtering** removes items the user has already seen (a seen-items Bloom filter, Chapter 70), blocked creators, policy-violating or age-restricted content, out-of-stock products, and items unavailable in the user's region. Filtering can happen inside retrieval (filtered ANN search, which avoids wasting candidate slots but complicates indexes) or after it (simple, but if a filter removes most of a source's candidates, the source must over-fetch).

Here is why raw scores from two sources must not be sorted together. The embedding source returns A, B and C with dot products 12.4, 11.9 and 11.1. The item-to-item source returns D, A and E with cosines 0.82, 0.80 and 0.40. Sorted by score, all of the first source comes before D, although D is the best answer of its own source and C is only the third of the other. The numbers have different units. Three repairs are common. Fixed quotas take the best few from each source. **Reciprocal rank fusion** uses only positions: an item receives $1/(60+r)$ from every source in which it has rank $r$. Then A gets $1/61+1/62\approx0.0325$ for being found twice, D gets 0.0164 and B 0.0161. The third repair lets the pre-ranker score all candidates with one model, which gives them a common unit. It is the most accurate and the most expensive.

Filtering after retrieval has a cost that is easy to compute. If 60% of the retrieved videos were already seen by a very active user, then 500 retrieved items leave only 200. To keep 500, the source must return $500/0.4=1{,}250$.

**Budgets.** The total number of candidates trades recall against the cost of downstream stages. The budget per source can be tuned by measuring each source's marginal contribution to final slates and engagement, and can be dynamic: a user with rich history gets more embedding candidates; a new user gets more popular and exploration candidates.

**Two-tower specifics in production.** Item embeddings are recomputed in batch and incrementally for new and updated items; the index is rebuilt periodically and updated incrementally with a fresh delta (Chapter 82). The query encoder and the index must come from the same model version and be switched atomically (Chapter 73). Training uses in-batch negatives with the logQ correction plus mined hard negatives (Chapter 72). Because retrieval scores from different sources are not comparable, fusion should not sort by raw retrieval scores across sources.

**Two different recalls.** An approximate index is fast because it does not check everything, so it sometimes misses. Keep this error apart from another one. Suppose the five items with the highest dot products are A, B, C, D and E, and the index returns A, B, C, D and F. The **index recall** is $4/5$, measured against exact search. Now suppose the user went on to buy D and G. The **recommendation recall** is $1/2$ for the index, and it would also be $1/2$ for exact search, because G does not have a high dot product at all. A better index cannot repair that. It takes better embeddings or another source. When somebody says "recall is only 80%", ask first: against exact search, or against what users wanted?

Chapter 82 explains how the indexes work. In one sentence each: IVF divides the vectors into groups and searches only the groups nearest to the query; HNSW links each vector to its neighbours and walks along the links towards the query; product quantization stores each vector in compressed form. All of them have a setting that trades time or memory for index recall.

## Pre-ranking

Between a few thousand retrieved candidates and the few hundred the heavy ranker can afford sits a **pre-ranker**: a light model, often a small two-tower or MLP model distilled from the heavy ranker, using cheap features. Its job is to keep the items the ranker would rank highly, so it is evaluated by the recall of the ranker's top items among its top outputs, not by its own accuracy. Distillation from the ranker's scores on the pre-ranker's candidate distribution keeps the two stages consistent.

A small example fixes the measure. The heavy ranker, if it could score everything, would choose A, B and C. The pre-ranker keeps A, C, D and E. Two of the three survive, so the recall of this stage is $2/3$. It does not matter that D and E are useless, because the ranker will discard them. It matters that B is gone. To measure this in production, let the heavy ranker score all the candidates for a small random share of requests, outside the live path.

### How much the pre-ranker must keep, derived

The pre-ranker's job can be stated as a number: the **stage recall** $R(N)$, the probability that an item the ranker would place in its top $k$ survives the pre-ranker's cut to $N$ candidates. A simple model of the two scores shows what controls it.

Only the order of the scores matters, so we may rescale each stage's scores without changing any ranking. Rescale them so that, over the candidates, each follows the standard normal distribution: mean 0, standard deviation 1. Call the ranker's score $s$ and the pre-ranker's score $t$. If the pre-ranker were perfect, $t$ would equal $s$. We describe an imperfect one by

```math
t=\rho s+\sqrt{1-\rho^2}\thinspace e ,
```

where $e$ is independent standard normal noise and $\rho$, between 0 and 1, is the correlation of the two scores. The factor on the noise keeps the variance of $t$ at $\rho^2+(1-\rho^2)=1$. This is the only assumption made. It is called a **Gaussian copula**: whatever the original scores looked like, their disagreement after rescaling has this shape.

Let $\Phi(x)$ be the probability that a standard normal number is below $x$, and $\varphi$ its density. Among $M$ candidates, the ranker's top $k$ are about the share $k/M$ with the highest $s$. They are the items above the threshold $s_k=\Phi^{-1}(1-k/M)$. In the same way the pre-ranker keeps the items with $t$ above $\tau_N=\Phi^{-1}(1-N/M)$. With $M=3{,}000$, $k=10$ and $N=100$, the thresholds are $s_k\approx2.71$ and $\tau_N\approx1.83$.

Take one item with ranker score $s=3$, clearly one of the best. With $\rho=0.9$ its pre-ranker score has mean $2.7$ and standard deviation $\sqrt{1-0.81}\approx0.436$. The cut at 1.83 is almost exactly 2 standard deviations below the mean, so the item survives with probability about 0.976. With $\rho=0.7$ the mean is 2.1 and the standard deviation 0.714. The cut is only 0.37 standard deviations below, and the item survives with probability about 0.65. In general the survival probability of an item with score $s$ is $\Phi\big((\rho s-\tau_N)/\sqrt{1-\rho^2}\big)$.

The stage recall is the average of this probability over the items above $s_k$. The integral below adds up the contributions, weighted by how common each $s$ is, and the factor $M/k$ divides by the share of items above the threshold, to make it an average:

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

Three videos show the effect. Let $V=p_{\text{click}}+0.02\times(\text{expected seconds})+5\thinspace p_{\text{like}}-20\thinspace p_{\text{hide}}$.

| Video | Click | Seconds | Like | Hide | $V$ |
|---|---:|---:|---:|---:|---:|
| X | 0.30 | 6 | 0.01 | 0.010 | $0.30+0.12+0.05-0.20=0.27$ |
| Y | 0.20 | 15 | 0.03 | 0.002 | $0.20+0.30+0.15-0.04=0.61$ |
| Z | 0.25 | 5 | 0.02 | 0.004 | $0.25+0.10+0.10-0.08=0.37$ |

By clicks the order is X, Z, Y. By value it is Y, Z, X, exactly the reverse. X attracts clicks but is hidden five times as often as Y.

**Follow the whole chain.** In a shop, a click is worth something only if a purchase follows. Product A is clicked in 20% of impressions, and 1% of the clicks lead to a purchase. Product B is clicked in 10%, and 8% of the clicks lead to a purchase. Per impression the purchase probabilities are $0.20\times0.01=0.002$ and $0.10\times0.08=0.008$. Ranking by clicks chooses A, and B sells four times as much. The chain does not end there. If B earns 20 USD per sale and half of the buyers return it, while a third product C has purchase probability 0.006, the same profit and 10% returns, then B is worth $0.008\times20\times0.5=0.08$ USD per impression and C is worth $0.006\times20\times0.9=0.108$. This leaves out the cost of handling a return, which makes B look even worse.

**How the heads are trained.** A **pointwise** loss looks at one impression at a time and asks for the right probability, for example with cross-entropy. A **pairwise** loss looks at two items shown to the same user and asks that the better one get the higher score. A **listwise** loss looks at the whole list. The last two are closer to the goal of a good order. But they care only about differences between scores: adding 10 to every score changes nothing for them, so their output is not a probability. A sum such as $V$ needs probabilities, and for this reason the heads of a feed ranker are usually trained pointwise, sometimes with a pairwise term added.

**Trees or a neural network?** If the inputs are a few hundred numbers, such as counts, prices and similarities computed elsewhere, gradient-boosted trees (Chapter 9) are strong, cheap on a CPU and quick to retrain. A neural network is worth its cost when it has to learn from raw sequences, texts, images or identifiers. Retrieval with embeddings does not force the ranker to be neural. Try both on the same data.

**Watch time** deserves special treatment. Regressing raw watch time is dominated by long videos and outliers; options include regressing log watch time, predicting completion probability, or the weighted logistic regression of YouTube's 2016 system, in which positive (clicked) impressions are weighted by their watch time and negatives by one. The learned odds then approximate the expected watch time per impression when the click rate is small: if $N$ impressions include $k$ clicks with watch times $T_j$, the weighted odds are $\sum_jT_j/(N-k)\approx\mathbb E[T]$, as the laboratory verifies. Duration bias (longer videos accumulate more watch time) is countered by normalizing watch time by duration or by predicting completion quantiles.

Check the approximation with counts. A video has 100 impressions and 4 clicks, with watch times 30, 60, 10 and 20 seconds. The sum is 120 seconds, so the mean watch time per impression is $120/100=1.2$. Weighted logistic regression with no features learns the odds "weight of the positives divided by weight of the negatives", which is $120/96=1.25$. The two differ by the factor $100/96$, that is $1/(1-0.04)$, where 0.04 is the click rate. With 4% clicks this is a small error. With 50% clicks the odds would be twice too large.

**Position bias** in training data is handled as in Chapters 54 and 72. A practical technique is a **shallow position tower**: during training, a small sub-network takes position (and device) as input and adds its output to the main logit, absorbing the effect of position; at serving, it is omitted or set to a fixed position, so the main model's score reflects relevance (Zhao et al., 2019).

A count shows what is being corrected. A was shown first 1,000 times and received 100 clicks. B was shown fifth 1,000 times and received 40. A looks better, 10% against 4%. But suppose earlier randomized swaps showed that only 30% of users look at the fifth place, and nearly all look at the first. Then B received 40 clicks from about 300 people who saw it, or 13%. B is the more attractive item. A model trained on the raw clicks would keep B low, collect more of the same data, and become surer of its mistake.

### Miscalibration as a reweighting, and when no reweighting repairs it

The weights of a value function are **exchange rates**: since multiplying all of them by a constant leaves the ranking unchanged, only their ratios matter, and $w_3/w_1$ says how many clicks one like is worth. This reading makes the effect of a miscalibrated head exact. Suppose head $j$ predicts $\hat p_j=a_j\thinspace p_j$ for every item, a **global** multiplicative error. Then

```math
\hat V(u,i)=\sum_j w_j\thinspace a_j\thinspace p_j(u,i),
```

which is the true value function with weights $w_ja_j$. The system ranks exactly as if someone had changed the exchange rate, and the loss is whatever that wrong exchange rate costs; an online weight search, or re-estimating the head's scale on fresh data, finds $w_j/a_j$ and recovers everything. If instead the error depends on a segment $g(i)$ of the item or user (new creators, a country, a device), $\hat p_j=a_j(g)\thinspace p_j$, the system ranks as if each segment had its own weights. No single weight vector reproduces the true ranking, because the comparison between an item of segment $A$ and one of segment $B$ uses different exchange rates, and the error **moves exposure between segments**. Retuning the global weights trades one segment's error against the other's and cannot remove it; only segment-wise calibration (per-segment correction factors or isotonic maps, monitored by predicted-to-observed ratios per segment) does.

Two items make this visible. Let $V=p_{\text{click}}+2\thinspace p_{\text{like}}$. X, from segment A, has click 0.10 and like 0.05, so its true value is 0.20. Y, from segment B, has click 0.12 and like 0.03, with true value 0.18. X should win. Now let the like head be 1.5 times too high for everybody. Dividing the weight by 1.5, from 2 to $4/3$, gives exactly the true values back. Next let it be too high only in segment B. The system computes $0.12+2\times0.045=0.21$ for Y, and Y wins wrongly.

Can another weight $w$ repair it? X wins when $0.10+0.05w>0.12+0.045w$, which means $w>4$. But a weight above 4 breaks other comparisons. Take two items of segment A, where nothing was wrong: one with click 0.20 and like 0.02, true value 0.24, and one with click 0.10 and like 0.06, true value 0.22. With $w=4$ they get 0.28 and 0.34, and the wrong one wins. The repair has to be made where the error is, in segment B.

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

Follow it once by hand, with $\lambda=0.7$. Four items have relevance A 0.90, B 0.85, C 0.60 and D 0.50. A and B are nearly the same (similarity 0.9), C and D are close to each other (0.8), B and C have similarity 0.2, A and C 0.1, and D is unlike A and B (0).

1. Nothing is selected yet, so the most relevant item, A, is taken.
2. B scores $0.7\times0.85-0.3\times0.9=0.325$, C scores $0.42-0.03=0.39$, and D scores $0.35-0=0.35$. C is taken, although B is much more relevant.
3. Now each remaining item is compared with the closest of A and C. B still has 0.9 to A and scores 0.325. D has 0.8 to C and scores $0.35-0.24=0.11$. B is taken.

The slate is A, C, B. The penalty of D appeared only after C was chosen, which is why the scores must be recomputed at every step. Also note that relevance and similarity need comparable scales. If relevance ranges from 0 to 100, the penalty has no effect.

Three words are often mixed up. **Diversity** means that the items on a page differ from each other. **Novelty** means that they are new to this user. **Serendipity** means that they are useful and also unexpected. Ten different old favourites are diverse and not novel.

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

which is non-negative, so adding an item never lowers $f$: the function is **monotone**. The gain can only shrink when $S$ grows, since the product acquires more factors no larger than one. Such a function is called **submodular**, the mathematical name for diminishing returns: $\Delta_i(S)\ge\Delta_i(T)$ whenever $S\subseteq T$.

Try it with two intents, cooking with probability 0.6 and football with 0.4. A and B are cooking videos that satisfy the first intent with probability 0.5 each. C is a football video that satisfies the second with probability 0.6. Alone they are worth 0.30, 0.30 and 0.24. After A is chosen, B adds $0.6\times0.5\times(1-0.5)=0.15$, because half of the time A has already satisfied the cook. C still adds its full 0.24. The slate A and C satisfies the user with probability 0.54, against 0.45 for A and B.

How good is it to add the item with the largest gain, one at a time? For a monotone submodular function that starts at zero, this **greedy** algorithm reaches at least $1-1/e\approx0.632$ of the best possible value for the same number of items $k$ (Nemhauser, Wolsey and Fisher, 1978). The proof has three steps. Let $S_t$ be the greedy set after $t$ steps and $O$ a best set of size $k$.

First, imagine adding all of $O$ to $S_t$. The result is worth at least $f(O)$, by monotonicity. By diminishing returns, adding the items of $O$ together gains at most the sum of their separate gains:

```math
f(O)\le f(S_t\cup O)\le f(S_t)+\sum_{o\in O}\Delta_o(S_t).
```

Second, the sum has at most $k$ terms and is at least the gap $f(O)-f(S_t)$. So at least one item of $O$ has a gain of at least one $k$-th of the gap. Greedy takes the largest gain of all, so it gains at least as much. Each step therefore leaves at most $1-1/k$ of the gap.

Third, repeat. The gap starts at $f(O)$ and after $k$ steps is at most $(1-1/k)^kf(O)$. For $k=2$ this is $1/4$, for $k=4$ it is about 0.316, and it approaches $1/e\approx0.368$ from below as $k$ grows. Greedy therefore has at least $1-1/e$ of the best value for every $k$.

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

A two-item example shows how easily this happens. A and B both have a true click rate of 5%. In its first 20 impressions A happens to get 2 clicks and B none. The system estimates 10% and 0%, and from now on shows only A. A's estimate falls towards 5% as data arrive, but it stays above zero, so B is never shown again and its estimate is never corrected. No amount of further data repairs the mistake, because none of the data concern B. For one user the same process narrows the topics on the page, often called a **filter bubble** (Chapters 54 and 137).

**Exploration** deliberately shows items with uncertain value. An exploration budget (a few percent of impressions) is allocated to candidates whose value is uncertain, chosen by Thompson sampling or upper-confidence bounds on their predicted engagement (Chapter 31), with **propensities logged** so that the data can be used for unbiased learning and evaluation. Exploration has a cost (some exploratory items disappoint) and a value (discovering good items, keeping estimates calibrated, reducing feedback-loop bias), and the budget is tuned by measuring both. **Safe exploration** restricts it to items that pass integrity filters and to users and contexts where a miss costs little.

**Cold-start items** have no interactions. They are represented by content embeddings (text, image, video and audio encoders), creator features, and the early engagement of a small exploration audience; **Bayesian smoothing** of their early rates (Chapter 73) prevents a few lucky impressions from promoting a poor item or a few unlucky ones from burying a good one. A dedicated fresh-content source and exploration budget ensure exposure. **Cold-start users** have no history: the system uses context (locale, device, time, referral source), onboarding interest selection, popular and trending content by segment, and learns quickly from the first session through real-time session features; exploration is especially valuable for them because each early interaction is very informative.

The smoothing is simple arithmetic. If items of this kind usually have a rate of 4%, start every new item as if it had already received 2 clicks in 50 impressions. After one impression with one click the estimate is $(2+1)/(50+1)\approx0.059$, not 100%. After 20 impressions without a click it is $2/70\approx0.029$, not 0. After 10,000 impressions the 50 imaginary ones no longer matter. The number 50 says how much evidence is needed to move away from the usual rate, and it is estimated from the past data of many items (Chapter 73).

Cold start is two problems. An item without a vector cannot be retrieved: this is a problem of representation, and content embeddings solve it. An item that can be retrieved but always loses against known items gathers no evidence: this is a problem of exploration, and only reserved impressions solve it.

**Long-term value.** Short-term engagement and long-term satisfaction can conflict: sensational content raises immediate engagement and may reduce return visits. Approaches include adding long-term predicted outcomes (probability of returning tomorrow, of unsubscribing) to the value function; using **surrogate metrics**, short-term signals validated as predictors of long-term outcomes; weighting explicit satisfaction signals (surveys, "show less") heavily; running **long-term holdout** experiments (Chapter 96); and, cautiously, reinforcement learning formulations that optimize discounted future engagement (for example, REINFORCE-based slate recommendation with off-policy correction, Chen et al., 2019). **Ecosystem health** is part of long-term value: if new creators never receive exposure, supply dries up, so guardrails track exposure concentration (for example, the Gini coefficient of impressions across creators) and the share of impressions given to new creators.

### The value of an exploration budget

Product teams see the cost of exploration directly (exploratory impressions engage less) and its benefit only indirectly, so the budget needs a model. Consider a feed that exploits a set of $K$ slots with the items of highest estimated rate and spends a share $\beta$ of impressions showing new items to learn their rates. Exploring one new item for $n$ impressions costs about $n(\bar c_K-\bar c_{\text{new}})$ engagements, where $\bar c_K$ is the rate of the exploited item it displaces and $\bar c_{\text{new}}$ the mean rate of new items. It pays off if the item turns out to be better than the weakest exploited item, with rate $c_K$: then it is exploited for the rest of its life, earning a surplus of $(c_i-c_K)$ per exploited impression. The expected value of exploring it is therefore

```math
P(c_i>c_K)\thinspace\mathbb E[c_i-c_K\mid c_i>c_K]\thinspace E_{\text{remaining}}-n(\bar c_K-\bar c_{\text{new}}),
```

where $E_{\text{remaining}}$ is the exploitation exposure over its remaining life. Three design rules follow. The budget has an **interior optimum**: the cost per explored item is roughly constant, but the benefit falls as exploration succeeds, because the items it finds raise $c_K$, which lowers both the probability that the next item beats it and the surplus if it does. Exploration should go to **young** items, since $E_{\text{remaining}}$ is largest for them; an item about to expire is worthless to learn about. And the optimal budget **grows with turnover**: a catalogue whose items live longer or whose new items are more variable (a larger $`P(c_i>c_K)`$) deserves more exploration, which is why short-video feeds, where most content is new, explore more than catalogues of durable products.

Put numbers in. The items now shown have a rate of 5%, and new items have 4% on average. Testing one new item with 1,000 impressions costs $1{,}000\times0.01=10$ clicks. Suppose 20% of new items are better than the weakest shown item, by 0.02 on average, and a successful item will still receive 100,000 impressions. The expected benefit is $0.2\times0.02\times100{,}000=400$ clicks, and the net value is 390. If the item expires soon and only 1,000 impressions remain, the benefit is 4 and the net value is $-6$. The test pays for itself from 2,500 remaining impressions.

Now suppose exploration has gone on for months and the shown items have reached 8%. Testing costs $1{,}000\times0.04=40$ clicks. Only 3% of new items beat 8%, by 0.01 on average, so the benefit is $0.03\times0.01\times100{,}000=30$. The net value is $-10$. The same test that was excellent is now a loss, which is what the first rule says.

The formula assumes that the test identifies the good items. With 1,000 impressions at a 5% rate, the standard error is $\sqrt{0.05\times0.95/1000}\approx0.007$. A surplus of 0.02 is seen clearly, and one of 0.005 is not. Methods such as Thompson sampling (Chapter 31) stop testing clearly bad items early, which lowers the cost.

The laboratory below also reports the **Gini coefficient**, which measures how unequally exposure is divided. Sort the $n$ items by impressions from smallest to largest, $x_1\le\cdots\le x_n$, and compute

```math
G=\frac{\sum_{i=1}^{n}(2i-n-1)\thinspace x_i}{n\sum_{i=1}^{n}x_i} .
```

With four items the multipliers are $-3,-1,1,3$. Equal exposure, 25 each, gives 0. Exposure 0, 0, 10, 90 gives $(10+270)/400=0.70$. If one item gets everything the result is $3/4$, and it approaches 1 when there are many items.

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

The decay is one line of arithmetic. Keep a number for the user's current interest in cooking. Halve it every 10 minutes, add 1 for a video watched to the end, and subtract 1 for a quick skip. A finished video gives 1. Ten minutes later that has decayed to 0.5, and a second finished video makes it 1.5. After ten more minutes it is 0.75, and a skip brings it to $-0.25$. The user has just said "enough cooking", and the next page can react at once, although the long-term profile still says that this person likes cooking. The state is one number and one timestamp per topic, so the update costs almost nothing. The model itself has not changed: only its input has.

The ranker receives both kinds of memory: a long-term vector, recomputed perhaps once a day, and the session state. A visitor without an account has only the second one. That is often enough to be useful after two or three clicks.

Continual learning needs guards against instability and manipulation. Parameter updates are **clipped**; prediction changes between versions are bounded and monitored; each update is validated on a fresh holdout and on a fixed **anchor dataset** that detects regressions on stable behaviour; **replay** of older data prevents forgetting. Bad data must not propagate: suspicious event streams (bot bursts, coordinated engagement) are **quarantined** before they reach training; contributions are **trust-weighted** by account reputation. Rollback must restore model weights, optimizer state, online parameters and caches together (Chapter 77). Notably, real-time personalization through state and features, without any real-time model updates, already captures most of the benefit in many systems.

## Social feeds

A social feed ranks content from accounts the user follows, plus recommended content from accounts they do not. The **follow graph** is the primary candidate source, assembled by fan-out on write for ordinary accounts and fan-out on read for very popular ones (Chapter 71). Ranking emphasizes social signals: closeness to the author (interaction history, messaging), engagement by friends, and the likelihood of meaningful interaction (comments and shares among friends). **Network effects** complicate experiments, because a change that alters what one user posts or comments affects their friends' feeds (Chapter 96). Integrity (misinformation, harassment, spam) is filtered and down-ranked in re-ranking with classifiers from Chapter 81.

Suggesting accounts, "people you may know", is a separate problem with its own candidates: friends of friends. If Ana and Ben are not connected but share three friends, Ben is a candidate for Ana, and the number of common friends is the simplest score. A shared friend with 20 contacts says more than one with 5,000, so each common friend is often weighted by one over the logarithm of its number of contacts. An exercise below builds this, and Chapter 83 treats learning on graphs. The suggestion must also respect blocks and privacy settings, because the list itself can reveal who knows whom.

## E-commerce recommendations

Product recommendation adds commerce-specific structure. **Complementary versus substitute**: on a product page, "frequently bought together" should suggest complements (a case for the phone), while "similar items" suggests substitutes; the two relations are learned from different signals (co-purchase versus co-view, with directionality). **Purchase suppression** avoids recommending what was just bought, except consumables with predictable repurchase cycles. **Inventory, delivery and price** are fresh constraints and features: recommending out-of-stock or slow-to-deliver items wastes the slot. **Returns** make purchase an imperfect label; purchases net of returns, available weeks later, are the better objective. **Seller fairness** in marketplaces means monitoring and sometimes guaranteeing exposure for smaller sellers. **Agentic and conversational recommendation**, where a language-model assistant helps a shopper choose, uses the retrieval and ranking stack as a tool rather than replacing it.

The purchase table shows why direction matters. Of 1,000 people who bought the phone, 300 also bought the case, so $P(\text{case}\mid\text{phone})=0.30$. If the case had 400 buyers in all, $P(\text{phone}\mid\text{case})=0.75$. The second number is larger, yet showing a phone worth 800 USD to someone who is buying a case is usually pointless, because that person already has the phone. Use the order of the purchases and not only the fact that both happened.

## Language models in recommendation

Language models enter recommendation in several ways. As **encoders**, they produce item and user text embeddings that improve cold start and cross-domain transfer. As **generative retrievers**, sequence models generate the next item's identifier directly: items are assigned **semantic IDs**, short sequences of discrete codes obtained by residual quantization of their content embeddings, so that similar items share prefixes, and a transformer trained on user histories generates the codes of the next items (TIGER). **Generative recommenders** such as HSTU model long user action sequences with a transformer for both retrieval and ranking and have shown scaling-law-like improvements with compute in production (Zhai et al., 2024). As **conversational front ends**, they elicit preferences and explain recommendations. A language model should not replace approximate nearest-neighbour retrieval over hundreds of millions of items by reading the catalogue: the catalogue does not fit in a context, generating identifiers for unseen items requires constrained decoding over a valid-ID trie, and the cost per request would be orders of magnitude higher. Language models complement the cascade; they rarely replace it.

### Generative recommenders and their costs, 2024–2026

Several large deployments now report recommendation models that scale with compute in the way language models do. The claims below are taken from the papers' abstracts (checked 17 November 2026) and are the authors' measurements on their own platforms, not independent replications. Zhai et al. (2024) reformulate retrieval and ranking as sequential transduction over a user's action stream (HSTU); their abstract reports a 1.5-trillion-parameter model improving online metrics by 12.4%, deployment on several surfaces, and model quality scaling as a power law of training compute across three orders of magnitude. Zhang et al. (2024, Wukong) obtain a scaling law from stacked factorization machines rather than a transformer, which indicates that the scaling comes from architecture choices that let capacity grow usefully, not from attention as such. Deng et al. (2025, OneRec) replace the retrieve-and-rank cascade at Kuaishou with one encoder–decoder model that generates videos' semantic identifiers, with mixture-of-experts scaling and preference alignment, and report a 1.6% gain in watch time. Han et al. (2025, MTGR) report that dropping the hand-built cross features of conventional rankers degraded a generative model so much that scaling did not compensate, and keep them inside an HSTU-style model; the lesson is that the features carrying information about the user–item pair are not made obsolete by scale.

For a system designer the new question is cost. A generative recommender reads a long history (a long prefill) and emits a short, fixed-length output (a few semantic-ID tokens per item) with a wide beam, because many items must be produced per request; Sun et al. (2025, xGR) describe this workload as differing from LLM serving in exactly these respects, with decode steps made expensive by the beam width and the sorting of beams over a large item space. The capacity arithmetic of the "Serving, capacity, and cost" section therefore changes form: the per-request cost is dominated by the user-history prefill, which can be cached across a session, and by beam decoding, which grows with the number of items returned, rather than by per-candidate scoring. Whether one generative model replaces the cascade or becomes its first or last stage depends on that arithmetic, on freshness (new items need identifiers before they can be generated), and on the constrained decoding that keeps outputs inside the live catalogue.

## Evaluation

**Offline evaluation** uses temporally held-out interaction logs. Retrieval is measured by recall at $K$ of later-engaged items; ranking by NDCG, AUC and log loss per head, and calibration. Offline metrics have known limitations: logs contain only items the old policy showed, so a model that would surface different items cannot be evaluated on them; sampled metrics (ranking the positive among a few random negatives) can reverse model comparisons (Chapter 54); and per-item accuracy does not measure slate quality or long-term effects. **Counterfactual evaluation** with logged propensities estimates how a new policy would have performed on logged traffic using inverse propensity scoring or doubly robust estimators (Chapter 96); for slates it is much harder, since the probability of a whole slate under the logging policy is tiny, so estimators assume per-position or per-item independence (pseudo-inverse estimators) at the cost of bias. **Replay** evaluation of candidate generators asks how often the items users later engaged with appear in each source's output.

**Inverse propensity scoring by hand.** The old policy showed A with probability 0.75 and B with 0.25. We want to know how a new policy that shows A with 0.25 and B with 0.75 would have done. There are four logged requests.

| Shown | Old probability | New probability | Weight | Click |
|---|---:|---:|---:|---:|
| A | 0.75 | 0.25 | 1/3 | 1 |
| A | 0.75 | 0.25 | 1/3 | 0 |
| A | 0.75 | 0.25 | 1/3 | 0 |
| B | 0.25 | 0.75 | 3 | 1 |

The weight is the new probability divided by the old one. The estimate is the mean of weight times click, $(1/3+0+0+3)/4\approx0.833$. It is easy to see why this is sensible. In these data A was clicked one time in three and B every time, and $0.25\times\frac13+0.75\times1=0.833$. The weights rebuild the mixture that the new policy would have produced.

The weakness is visible too. A single row contributes nine tenths of the result, so with little data the estimate is very unstable. And if the old policy never showed B, there is no row to weight. The method needs a logging policy that gave every relevant item some chance, and a log that stored the probability at the time of the decision.

**Online evaluation** remains decisive. Experiments randomize by **user**, not by request, because a user's experience accumulates across requests and request-level randomization would mix policies within a session. Metrics include engagement, satisfaction surveys, retention and guardrails, measured long enough to pass **novelty effects** (users react to change itself) and to capture delayed outcomes. **Long-term holdouts** keep a small population on an older system for months to measure cumulative effects. **Interference** arises when treatment affects control: a ranking change that boosts certain creators changes what those creators post, which every user sees; creator-side or cluster randomization addresses it (Chapter 96). Interleaving compares rankers quickly for preference.

Here is what goes wrong with randomization by request. A user opens the feed ten times, and each time a coin chooses the old or the new ranker. The new one shows a series on photography. The user follows two photographers, and afterwards the old ranker also shows photography, because it uses the same user history. The improvement caused by the new ranker appears in both groups, and the measured difference is too small. With randomization by user, each history belongs to one ranker only.

A novelty effect also has a recognizable shape. If the gain is 4% in the first week, 2% in the second and 1% in the third, the average of 2.3% describes no week and is not a forecast. Look at the curve over time since the user first saw the change, and continue until it is flat.

## Serving, capacity, and cost

Divide the time first. The following is one possible plan for a limit of 150 ms at the server.

| Step | Time | Remark |
|---|---:|---|
| Read the request and the user state | 10 ms | |
| Retrieval, all sources in parallel | 35 ms | sources that are late are dropped |
| Merge, remove duplicates, filter | 10 ms | |
| Read item features | 25 ms | many items per call |
| Pre-ranker | 10 ms | 3,000 candidates |
| Ranker | 40 ms | 500 candidates, in batches |
| Compose the page and send | 10 ms | |
| Reserve | 10 ms | |

The steps follow one another, so the times add to 150. Ten sources of 35 ms each still count as 35, because they run at the same time. If the ranker becomes slower and takes 60 ms, the plan is broken, and the choice is between fewer candidates, a smaller model, and a faster machine. Chapter 69 explains why 99th percentiles of single steps do not simply add up, so a plan of this kind is a starting point and must be measured.

The latency budget for a feed request of perhaps 150 ms at p99 is divided among parallel retrieval (tens of milliseconds, with per-source timeouts so that a slow source is dropped rather than delaying the request), merging and feature fetch, pre-ranking, ranking and re-ranking. Capacity estimates follow Chapter 69. For 350,000 requests per second at peak, each ranking 500 candidates, the ranker performs $1.75\times10^8$ candidate evaluations per second; at $10^8$ FLOPs per candidate that is $1.75\times10^{16}$ FLOP/s, about 60 accelerators at 30% utilization of $10^{15}$, before redundancy. An index of 500 million items with 128-dimensional 8-bit embeddings takes 64 GB per replica before index overhead. Feature traffic is the product of candidates and per-candidate features, served by co-located rows and caches (Chapter 73). Impression logging at 10 items per request and 300 bytes per item produces $1.5\times10^{10}\times10\times300\approx45$ TB per day.

Each of these numbers is a product, and it is worth doing them slowly once. The ranker scores $350{,}000\times500=1.75\times10^8$ candidates per second. At $10^8$ operations each, that is $1.75\times10^{16}$ operations per second. An accelerator with a peak of $10^{15}$ that is really used at 30% delivers $3\times10^{14}$, and $1.75\times10^{16}/(3\times10^{14})\approx58$. If each candidate needs 1 kB of features, the feature traffic is $1.75\times10^8$ kB, or 175 GB per second. This is the largest number on the page, and it explains why popular items' features are kept in memory next to the ranker. Writes count too. If 10 million active users each have their long-term vector recomputed once per hour, that is only about 2,800 updates per second. If the vector were recomputed after every event and there were 2 million events per second, it would be 700 times more.

**When something fails, serve something simpler.** Decide the order in advance. If the session state is missing, use the long-term profile. If that is missing as well, use what is popular in the region. If the ranker does not answer in time, show the order of the pre-ranker. If the vector index is down, use the stored item-to-item lists and followed accounts. If everything fails, show a list prepared an hour ago. The rules about blocked, illegal and age-restricted items are the exception: they apply to every fallback, also to the last one. A prepared list that skips the safety filter is a common mistake.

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

This section collects short answers to questions that interviewers often add, and advice for organizing the conversation. The figures are assumptions made for the example.

**"Design a recommendation system for a large shop."** Ask first which one. The home page, "customers also bought" on a product page, the ranking of search results and the weekly email are four different products. The home page starts from the person, "also bought" starts from an item, search starts from a query, and the email can be computed at night. If the interviewer leaves the choice to you, take the home page and fix the numbers aloud: 100 million daily users, 500 million active products, 100,000 requests per second at the peak, 20 products per page, 100 ms at the 99th percentile, and an effect of the session within seconds.

**Two storage numbers for this shop.** An index of 500 million vectors with 256 numbers of 2 bytes takes $5\times10^8\times512=256$ GB before links and tables, and three copies take 768 GB. It has to be spread over several machines. The log of what was shown is larger than most people expect: 100,000 requests with 20 products are 2 million impressions per second, and at 200 bytes each this is 400 MB per second, or 34.6 TB per day.

**"Why not one huge transformer for everything?"** A model that reads user and product together must run once for each pair, and 500 million pairs do not fit in 100 ms. Large models are still useful at two points: to turn the user's history into a vector, once per request, and to compare the last few hundred candidates carefully. The question is where the cost is spent, not whether large models are good.

**"Why not let a language model choose?"** For the same reason, and one more: the catalogue changes every minute, and prices and stock must be right. Let retrieval supply a short list of products that exist and are available. A language model can then compare them, explain the choice or ask the shopper a question.

**"Why not show the most popular products?"** Build this first. It is cheap, it works for new visitors, and it is the fallback when personalization fails. If a personalized system does not beat it in an experiment, the personalized system has a problem. Its weakness is that everybody sees the same page, and that items already on it keep their advantage.

**"Why not update the user's vector after every click?"** Ask what it brings. Updating a small session state is nearly free and carries most of the immediate information. Running a large user model after each click may cost more than the ranking itself. Measure whether hourly, by session or by click makes a difference in an experiment, and pay for freshness only where users notice it.

**"Why must the encoders and the index be released together?"** The user encoder and the item encoder were trained as a pair. Another training run may give a space in which the axes mean something else. If a new user encoder searches vectors made by the old item encoder, the dot products are still numbers, the service returns results without any error, and the results are close to random. Treat the two encoders and the index as one release with one version, and check the version when a query arrives.

**"Index recall is only 80%."** Say against what, as above. If it is exact search, increase the search effort of the index until the time limit is reached, and look at which items are missed. If exact search also misses what users wanted, the vectors are the problem, or a source is missing. Measure exact search on a sample of a few thousand requests to tell the two cases apart.

**"Click rate went up, revenue went down."** Follow the chain from impression to click, cart, purchase and return, and find the first step that got worse. Often the new model shows cheaper or more curious products: more clicks, fewer or smaller purchases. The model did what it was asked, so change what it is asked: predict purchases net of returns, or profit, as in the example of products A, B and C.

**"Recommendation latency doubled overnight."** Compare the time of each step before and after, at the 99th percentile. Then check what changed: the number of candidates, the version of the model, the hit rate of the caches, the number of index parts asked per request. Making the ranker faster does not help if the time was lost in reading features.

**"It recommends only popular products."** Several causes are possible. The training data contain what the old system showed. If negatives are drawn from all products equally, popular items appear mostly as positives, and the model learns popularity itself. The personal features may be weak or missing. Or popular products are simply what sells. Measure how impressions are divided and how often less popular products are found for people who later wanted them, then decide whether this is a problem for the product. Exercise 78.23 works through it.

**"Retrieval looks unchanged but the page is worse."** An equal average can hide different candidates. Compare the overlap of old and new candidate sets, look at segments, and then check the ranker: missing features, a wrong version, or probabilities that are no longer calibrated.

**"Traffic grows ten times in a few minutes."** New machines need minutes to start, so first do less per request: serve the stored candidates of the last visit, reduce the candidates for the heavy ranker, skip the most expensive step, and give background work the lowest priority. Exercise 78.24 puts numbers on this.

**Should ranker and retrieval be trained together?** The ranker should at least be trained on the candidates that the current retrieval returns, and be updated when retrieval changes. In the other direction, retrieval can learn from the ranker's scores as well as from clicks. The price is dependence: a change in one part now requires a test of both.

**Bandit or ordinary supervised ranking?** The log contains only the outcome of what was shown. In this sense every recommender works with **bandit feedback**. A supervised ranker is stable and easy to operate, and with a small share of exploration it is enough for most surfaces. A full bandit is worth the effort when items are new all the time and the result is known quickly, as in news. If the outcome is a purchase two weeks later, it learns too slowly.

**Using the 45 minutes.** Spend about five minutes on the surface, the goal and the numbers. Draw the cascade in another five and explain why the size of the catalogue requires it. Spend ten on data and retrieval, ten on the ranker and its objective, five on capacity and latency, and the rest on evaluation, feedback loops, new items and failures. If the interviewer wants to stay longer on one part, follow. A recital of index algorithms is a poor use of the time.

**What is really being tested.** Many candidates say "two-tower model" in the first minute. A stronger answer derives it: there are 500 million products, so not everything can be scored; so there must be a cheap first search; so the item side must be computable in advance; so the score must be a product of a user vector and an item vector. The interviewer can then change an assumption, for example a catalogue of 3,000 films, and you can see which parts of the design are no longer needed.

## Graded practice: from candidates to a page

The first exercises need only the definitions and a pencil. The later ones are at interview level. Their themes are common in published question collections, but no company is named because we have not confirmed where a given question was asked. For the design questions, say your answer aloud before reading the solution.

### Warm-up

**Exercise 78.8.** A tent was bought by 9 customers, a sleeping bag by 4 and a water bottle by 100. Three customers bought the tent and the sleeping bag, and six bought the tent and the bottle. Which product goes better with the tent by the cosine? What changes with the repair factor $C_{ij}/(C_{ij}+m)$ and $m=3$?

*Solution.* Sleeping bag: $3/\sqrt{9\times4}=0.5$. Bottle: $6/\sqrt{9\times100}=0.2$. The bag wins, although the bottle shares more customers. With the factor, the bag gets $0.5\times3/6=0.25$ and the bottle $0.2\times6/9\approx0.133$. The order stays, but the lead shrinks, because the evidence for the bag comes from fewer people.

**Exercise 78.9.** Retrieval keeps 90% of the items a user would really like. Of those, the pre-ranker keeps 95%. Of those, the ranker puts 80% on the page. What share reaches the page? What would a perfect ranker reach, and what would perfect retrieval reach?

*Solution.* $0.9\times0.95\times0.8=0.684$. With a perfect ranker it is $0.855$, and with perfect retrieval $0.95\times0.8=0.76$. The ranker is the better place to work here. The second answer assumes that the additional items pass the later stages as often as the old ones, which is optimistic: items that were hard to retrieve are often hard to rank too.

**Exercise 78.10.** An offer P has click probability 0.08, and 5% of clicks end in a purchase with a profit of 10 USD. Offer Q has 0.03, 10% and 15 USD. Which should be shown if profit is the goal?

*Solution.* P: $0.08\times0.05\times10=0.04$ USD per impression. Q: $0.03\times0.10\times15=0.045$. Q is slightly better, with less than half of the clicks. The difference is small enough that errors in the three predictions could reverse it.

**Exercise 78.11.** A video has 50 impressions, 5 clicks and 200 seconds of total watch time. What odds does weighted logistic regression learn without features? What is the mean watch time per impression?

*Solution.* The odds are $200/45\approx4.44$ and the mean is $200/50=4$. The ratio is $1/(1-0.1)\approx1.11$, because the click rate is 10%. If all videos had the same click rate, the order would not be affected.

**Exercise 78.12.** Items start with 3 imaginary clicks in 60 impressions. Item P has 4 clicks in 20 impressions and item Q has 45 in 500. Compare the raw and the smoothed rates.

*Solution.* Raw: 0.20 and 0.09. Smoothed: $7/80=0.0875$ and $48/560\approx0.0857$. They are nearly equal. The estimate of P will still move a lot with more data, so an exploration method would show P more often.

**Exercise 78.13.** An index holds 200 million vectors with 128 numbers of one byte, in four copies. A ranker scores 400 candidates for each of 50,000 requests per second, with $2\times10^7$ operations per candidate, on machines that really deliver $2.5\times10^{13}$ operations per second. How much memory and how many machines?

*Solution.* One copy takes $2\times10^8\times128=25.6$ GB and four take 102.4 GB, before the links of the index. The ranker needs $50{,}000\times400\times2\times10^7=4\times10^{14}$ operations per second, so 16 machines, plus spares.

### Interview level

**Exercise 78.14 (coding).** Given the purchases of each customer, build an item-to-item recommender with the cosine and the repair factor. Do not compare all pairs of items. Recommend for a customer by adding the similarities to the items they own.

*Solution.* Go through the customers and count each pair they bought. Pairs never bought together are never touched. The work is the sum over customers of $n(n-1)/2$ for a history of $n$ items. Histories longer than `cap` are cut to their most recent items. The popularity counts must come from the same cut histories, otherwise the cosine is wrong. The check compares the result with the direct formula on the full table for random data.

```python
import math, random, heapq
from collections import defaultdict, deque
from itertools import combinations, permutations

def g78_item_item(histories, m=0.0, cap=1000):
    count, both = defaultdict(int), defaultdict(int)
    for items in histories:
        items = sorted(set(items[-cap:]))
        for i in items:
            count[i] += 1
        for i, j in combinations(items, 2):
            both[i, j] += 1
    sim = defaultdict(dict)
    for (i, j), c in both.items():
        sim[i][j] = sim[j][i] = c / math.sqrt(count[i] * count[j]) * c / (c + m)
    return sim

def g78_recommend(sim, owned, k):
    score = defaultdict(float)
    for i in owned:
        for j, s in sim.get(i, {}).items():
            if j not in owned:
                score[j] += s
    return sorted(score, key=lambda j: (-score[j], j))[:k]

g78_shop = [["phone", "case", "book"], ["phone", "case"], ["phone", "charger", "book"],
            ["book", "lamp"], ["book"]]
g78_sim = g78_item_item(g78_shop)
print({j: round(s, 3) for j, s in g78_sim["phone"].items()})
print(g78_recommend(g78_sim, {"phone", "case"}, 2))

_g78rng = random.Random(78)
for _ in range(200):
    hist = [[i for i in range(6) if _g78rng.random() < 0.4] for _ in range(8)]
    sim = g78_item_item(hist, m=2)
    for i, j in combinations(range(6), 2):
        ci, cj = sum(i in h for h in hist), sum(j in h for h in hist)
        c = sum(i in h and j in h for h in hist)
        want = c / math.sqrt(ci * cj) * c / (c + 2) if c else 0.0
        assert abs(sim.get(i, {}).get(j, 0.0) - want) < 1e-12
```

Good follow-up questions are what happens with a new item (it has no neighbours, so use content), with a gift bought once (use several signals and let old purchases fade), and with the direction of the relation (count pairs in time order).

**Exercise 78.15 (coding).** Merge ranked lists from several sources. Items the user has seen are removed, duplicates are merged, and at least `quota[s]` items must come from source `s` if it has that many eligible ones. Fill the remaining places by reciprocal rank fusion. Return at most `n` items.

*Solution.* Filter first. Otherwise a quota could be filled with items that are removed afterwards. Give each item the sum of $1/(60+r)$ over its sources. Then reserve the best eligible items of each source with a quota, and fill the rest by score. An item reserved for one source may also appear in another list, and counts for both. If the quotas alone exceed `n`, the request is contradictory and an error is better than silently ignoring a rule.

```python
def g78_merge(sources, seen, quota, n):
    if sum(quota.values()) > n:
        raise ValueError("quotas exceed the page")
    clean = {s: list(dict.fromkeys(i for i in items if i not in seen))
             for s, items in sources.items()}
    score = defaultdict(float)
    for items in clean.values():
        for r, i in enumerate(items, start=1):
            score[i] += 1 / (60 + r)
    chosen = set()
    for s, q in quota.items():
        chosen.update(clean[s][:q])
    for i in sorted(score, key=lambda i: (-score[i], i)):
        if len(chosen) >= n:
            break
        chosen.add(i)
    return sorted(chosen, key=lambda i: (-score[i], i))

g78_src = {"embedding": ["A", "B", "C", "S"], "item": ["D", "A", "E"], "fresh": ["S", "N1", "N2"]}
print(g78_merge(g78_src, seen={"S"}, quota={"fresh": 1}, n=4))
for _ in range(300):
    src = {s: _g78rng.sample(range(15), _g78rng.randint(0, 6)) for s in "xyz"}
    seen, quota = set(_g78rng.sample(range(15), 4)), {"x": 1, "z": 2}
    out = g78_merge(src, seen, quota, 6)
    eligible = set().union(*src.values()) - seen
    assert len(out) == len(set(out)) == min(6, len(eligible)) and set(out) <= eligible
    for s, q in quota.items():
        assert len(set(src[s]) & set(out)) >= min(q, len(set(src[s]) - seen))
```

The final order comes from the ranker, not from this score. The function only decides who is allowed to compete.

**Exercise 78.16 (coding).** Each video has a score and a creator. Build a page of `k` videos, always taking the best remaining video whose creator did not appear in the previous `w` positions. Make it efficient. Can this rule fail to fill a page that could be filled?

*Solution.* Keep the videos of each creator in descending order, and a heap with the best remaining video of each creator who is allowed now. After a creator is used, put them into a waiting line, and return them to the heap after `w` further positions. Each position costs one removal and at most one insertion, so the work is $O(n\log n)$ for sorting and $O(k\log n)$ for building.

```python
def g78_space_creators(videos, k, w):            # videos: (score, creator)
    queues = defaultdict(list)
    for v in sorted(videos):
        queues[v[1]].append(v)                   # best video last
    heap = [(-q[-1][0], c) for c, q in queues.items()]
    heapq.heapify(heap)
    waiting, page = deque(), []                  # waiting: (first allowed position, creator)
    while len(page) < k:
        if waiting and waiting[0][0] <= len(page):
            c = waiting.popleft()[1]
            heapq.heappush(heap, (-queues[c][-1][0], c))
        if not heap:
            break
        c = heapq.heappop(heap)[1]
        page.append(queues[c].pop())
        if queues[c]:
            waiting.append((len(page) + w, c))
    return page

def _g78_valid(page, w):
    return all(page[a][1] != page[b][1] for a in range(len(page))
               for b in range(a + 1, min(len(page), a + w + 1)))

print(g78_space_creators([(10, "b"), (9, "a"), (8, "a")], 3, 1))
for _ in range(300):
    n, k, w = _g78rng.randint(1, 6), _g78rng.randint(1, 5), _g78rng.randint(0, 2)
    vids = [(s, _g78rng.choice("abc")) for s in _g78rng.sample(range(100), n)]
    every = [p for r in range(min(n, k) + 1) for p in permutations(vids, r) if _g78_valid(p, w)]
    assert tuple(g78_space_creators(vids, k, w)) == max(every)
```

The check confirms, on small random cases, that the page is the best one when pages are compared position by position from the top. The printed example shows the failure: b with score 10, then a with 9, and the last video is again by a and is not allowed. The order a, b, a would have filled the page. A feed with thousands of candidates rarely meets this. A small module may, and then the usual choice is to relax the distance rather than leave a hole.

**Exercise 78.17 (coding).** For "people you may know", rank the people who are not yet connected to a user by their common friends, giving each common friend the weight $1/\log d$, where $d$ is that friend's number of contacts. Exclude blocked pairs. What is the cost?

*Solution.* Walk from the user to each friend, and from the friend to their friends. A common friend has at least two contacts, so the logarithm is positive. The cost is the sum of the numbers of contacts of the user's friends. One friend with a million contacts would dominate it, and has the smallest weight, so such accounts are skipped or sampled.

```python
def g78_people(friends, user, blocked=frozenset(), k=10):
    score = defaultdict(float)
    for f in friends[user]:
        for p in friends[f]:
            if p != user and p not in friends[user] and frozenset((user, p)) not in blocked:
                score[p] += 1 / math.log(len(friends[f]))
    return sorted(((round(s, 6), p) for p, s in score.items()), key=lambda x: (-x[0], x[1]))[:k]

for _ in range(200):
    g = {v: set() for v in range(8)}
    for a, b in combinations(range(8), 2):
        if _g78rng.random() < 0.35:
            g[a].add(b); g[b].add(a)
    want = []
    for p in range(1, 8):
        common = g[0] & g[p]
        if common and p not in g[0] and p != 1:
            want.append((round(sum(1 / math.log(len(g[c])) for c in common), 6), p))
    got = g78_people(g, 0, blocked={frozenset((0, 1))})
    assert got == sorted(want, key=lambda x: (-x[0], x[1]))
print("friends of friends agree with the direct formula")
```

The usual follow-up is about harm. The list can reveal a contact somebody wanted to keep private, such as a doctor or a former partner. Blocks must work in both directions, contacts uploaded from an address book need consent, and people must be able to say that they do not want to be suggested.

**Exercise 78.18 (coding).** A log stores the item shown, the probability with which it was shown, and the outcome. Estimate the click rate of a new policy. Show by enumeration, not by simulation, that the estimate is right on average, and compute how variable it is.

*Solution.* With one logged request there are only a few possible cases: each item, clicked or not. Multiply each case's probability by its estimate and add. This gives the exact mean and variance of one term, and the average of $n$ independent requests has the same mean and a variance $n$ times smaller.

```python
def g78_ips(rows, new):                          # rows: (item, logged probability, outcome)
    for item, p, _ in rows:
        if p <= 0:
            raise ValueError("a logged probability must be positive")
    return sum(new.get(item, 0.0) / p * y for item, p, y in rows) / len(rows)

def g78_exact(old, new, rate):
    if any(new[i] > 0 and old.get(i, 0) == 0 for i in new):
        raise ValueError("the old policy never shows an item that the new one needs")
    cases = [(old[i] * (rate[i] if y else 1 - rate[i]), g78_ips([(i, old[i], y)], new))
             for i in old if old[i] > 0 for y in (0, 1)]
    mean = sum(p * v for p, v in cases)
    return mean, sum(p * (v - mean) ** 2 for p, v in cases)

g78_log = [("A", .75, 1), ("A", .75, 0), ("A", .75, 0), ("B", .25, 1)]
print(round(g78_ips(g78_log, {"A": .25, "B": .75}), 3))
g78_rate = {"A": 0.04, "B": 0.06}
for old_b in (0.5, 0.25, 0.01):
    m, v = g78_exact({"A": 1 - old_b, "B": old_b}, {"A": .25, "B": .75}, g78_rate)
    assert abs(m - (0.25 * 0.04 + 0.75 * 0.06)) < 1e-12
    print(f"old share of B {old_b}: mean {m:.3f}, requests for a standard error of 0.001: {v / 1e-6:,.0f}")
```

The mean is the true value, 0.055, in all three cases. The number of requests needed grows from about 70,000 to more than 3 million when B was rarely shown. Being right on average is not enough: the old policy must also have tried the new policy's favourites often enough.

**Exercise 78.19 (coding).** For each request you know which items users later wanted, and which candidates left each stage. Report for each stage the share of the wanted items that entered it and were lost there.

*Solution.* Follow the set of wanted items through the stages. The denominator of each stage is what arrived, not the original number, so that a late stage is not blamed for an early loss. An item that appears in a later stage without having been in the earlier one points to a logging error or a hidden side path, and should raise an error.

```python
def g78_losses(requests, stages):
    entered, lost = [0] * len(stages), [0] * len(stages)
    for wanted, sets in requests:
        alive, previous = set(wanted), None
        for s, name in enumerate(stages):
            if previous is not None and not sets[name] <= previous:
                raise ValueError(f"{name} contains items that the stage before did not return")
            entered[s] += len(alive)
            survivors = alive & sets[name]
            lost[s] += len(alive) - len(survivors)
            alive, previous = survivors, sets[name]
    return {name: (lost[s], entered[s]) for s, name in enumerate(stages)}

g78_requests = [({1, 2, 3}, {"retrieval": {1, 2, 7, 8, 9}, "pre-ranker": {1, 7, 8}, "page": {1, 7}}),
                ({4, 5}, {"retrieval": {4, 5, 6, 7}, "pre-ranker": {4, 5}, "page": {4}})]
print(g78_losses(g78_requests, ["retrieval", "pre-ranker", "page"]))
```

Retrieval lost 1 of 5, the pre-ranker 1 of 4 and the page rules 1 of 3. Remember the limit of this measurement: "wanted" items are known only if the user met them somehow. Run the same report separately for new items, new users and each country, because the total hides them.

**Exercise 78.20 (debugging).** The offline AUC of a new ranker is 0.93, far above the 0.78 of the old one. In the online test nothing improves. Find the problems in this code.

```python
# fragment
stats = log.groupby("item").agg(clicks=("click", "sum"), views=("click", "size"))
rows = log.merge(stats, on="item")
rows["item_ctr"] = rows.clicks / rows.views
extra = random_items(users, per_user=4).assign(click=0)
train, test = train_test_split(concat([rows, extra]), test_size=0.2)
# at serving time
page = [i for i in index.search(user, 100) if i not in seen[user]][:20]
```

*Solution.* There are four problems. First, `item_ctr` is computed over the whole log. It contains clicks that happened after the impression, even the very click to be predicted. For an item with few views, the feature almost gives away the label. Compute it from events before the impression, and also delay it by as much as the online counters are delayed.

Second, the split is random. The same user, and even the same session, is in both parts, and the model is tested on moments that lie before some of its training data. Split by time.

Third, random items are added as negatives, also to the test set. A cooking fan is easily separated from a random video about tractors, so the AUC rises without any better ordering of the items that really compete. A ranker should be trained and tested mainly on impressions. Random negatives belong to the training of retrieval, and they need a correction (Chapter 54). It may be that the AUC on impressions alone did not improve at all.

Fourth, the index returns 100 items and the seen ones are removed afterwards. For an active user, 90 of them may be seen, and then the page has 10 items instead of 20. Ask for more items when the user has seen much, or filter inside the search. Chapter 72 treats the first three errors in detail.

**Exercise 78.21.** After a new ranker, the click rate rises from 4% to 5%, and revenue falls. For one million impressions, the old system had 5% purchases per click and 50 USD per order, and the new one has 3.6% and 48 USD. Explain the change step by step and say what you would do.

*Solution.* The old system gave 40,000 clicks, 2,000 orders and 100,000 USD. The new one gives 50,000 clicks, 1,800 orders and 86,400 USD. As factors: clicks $\times1.25$, purchases per click $\times0.72$, order value $\times0.96$, and the product is $0.864$, a loss of 13.6%. The conversion of clicks is the main cause.

There are two different explanations for the lower conversion. The new model may bring additional curious clicks, while the old buyers still buy. Then the number of orders would not fall. Here it falls by 10%, so products that people would have bought were replaced on the page. Look at which product types gained and lost impressions, at price, availability and returns. Do not release the model. Add a purchase head and a return head, rank by expected profit per impression, and keep the click only as a small term or a feature. Before this, check the uncertainty: with 2,000 orders the random variation is about 45, so a difference of 200 is large, but revenue varies more than the number of orders because a few orders are very large.

**Exercise 78.22.** "The user has just skipped five cooking videos in a row, but the feed keeps showing cooking. Why, and what do you change?"

*Solution.* Follow the signal along its path. Was the skip recorded and sent at once, or in a batch every minute? Did it reach the session state before the next page was requested? The client may also have loaded the next ten videos in advance, chosen before the skips. Is a skip a negative event for the state, or is only watching counted? Does the ranker give the session any weight against a long-term profile full of cooking? And do several candidate sources return cooking, so that lowering one score is not enough?

The changes follow in the same order. The client sends its last actions with each request and drops preloaded videos when the state has changed strongly. The state counts quick skips as negative, with decay. The ranker is trained with session features as they were at the time, so that it learns to use them. The page rules limit the number of videos on one topic. Do not conclude too much from five skips: the user may be tired of this style of cooking video, or in a hurry. Reduce the topic for this session, keep the long-term profile, and try cooking again later with one video. Test it by looking at sessions with several quick skips and comparing how long they continue.

**Exercise 78.23.** "Your recommender shows only popular products. Is it a problem, and how do you find the cause?"

*Solution.* First measure it. Compute the share of impressions that go to the top 1% of products, the Gini coefficient, and the overlap between the pages of different users. Compare with the share of purchases that these products have when people search by themselves. If popular products receive 60% of impressions and 58% of such purchases, the page only reflects demand. If they receive 90%, it narrows it.

Then look for the stage. If the candidates are already popular items, the problem is in retrieval. A frequent cause is the training of the two towers with uniformly drawn negatives: then popular items are positives far more often than they are negatives, and popularity alone separates the two. (Using the other items of the batch as negatives without a correction has the opposite effect. Popular items are then negatives too often and are pushed down.) If the candidates are varied and the ranker removes the variety, test the ranker without the user features. If nothing changes, the personal features are missing, late or broken at serving time. If the ranker is good, look at missing exploration: less popular items have uncertain estimates that never improve.

Repair the cause that was found. Broken features need a fix, not a diversity rule. For the rest, mix in negatives from the batch with the correction of Chapter 72, add an item-to-item source that divides by popularity, reserve some impressions for uncertain items, and limit repetition on the page. In the experiment, look at purchases and return visits as well as at the distribution of impressions. A flatter distribution alone is not a success.

**Exercise 78.24.** The normal peak is 50,000 requests per second, and each request ranks 500 candidates. The ranker has capacity for one and a half times that. During a live event the traffic is ten times the normal peak for 20 minutes. New machines need 15 minutes to start. What does the system do?

*Solution.* The ranker can score $75{,}000\times500=3.75\times10^7$ candidates per second. At 500,000 requests per second this is 75 candidates each. Suppose 60% of the requests come from people whose list was computed in the last 10 minutes. Serve the next part of that stored list to them, after a fresh check of blocked and unavailable items. The remaining 200,000 requests can then have about 187 candidates each, chosen by the pre-ranker, which is a much smaller loss of quality.

Now check the other parts, because the ranker is only one of them. Feature reads fall with the number of candidates. Retrieval does not: it runs once per request that is not served from storage, so 200,000 times per second, four times its normal load. Turn off the most expensive sources and keep item-to-item lists and popular items, for which the answers can be cached. Many users will look at the same event, so its items must be stored on many machines. The log grows ten times, so its queue needs room for 20 minutes, and training jobs should pause. Start the new machines immediately anyway, since the event may last longer. All these switches must be prepared, automatic and tested under load. Finally, mark the data of this period: the pages were made by a simpler system, and a model trained on them should know it.

**Exercise 78.25.** Shown items have a click rate of 6%, and new items have 4% on average. One new item in ten is better than the weakest shown item, by 0.015 on average. You test each new item with 500 impressions. How long must an item still live for the test to be worthwhile, if a successful item gets 2,000 impressions per day? What is wrong with this plan?

*Solution.* The test costs $500\times0.02=10$ clicks. The benefit is $0.1\times0.015=0.0015$ clicks per remaining impression. The two are equal at 6,667 impressions, or about 3.3 days. An item that lives for a week is worth testing.

The weakness is the size of the test. With 500 impressions at 6%, the standard error is $\sqrt{0.06\times0.94/500}\approx0.011$. The surplus we hope to see is only 0.015, about 1.4 standard errors. Since nine of ten new items are worse, many items that look good after 500 impressions are lucky ones, and some good ones are discarded. The calculation counted all good items as found, so the true benefit is smaller. Continue testing the promising items and stop the clearly bad ones early, use the content of the item as prior information, and use watch time or completion as well, which carry more information per impression than a click.

**Exercise 78.26 (design).** Design the home page of an online shop: 100 million daily users, 500 million products, 100,000 requests per second at the peak, 20 products, 100 ms. Give the answer you would give in the first fifteen minutes, before the interviewer chooses a part.

*Solution.* *Goal.* Help people find products they buy and keep. I optimize the expected profit after returns per visit, and watch how often people come back, the share of impressions for small sellers and new products, and latency. A click is only a signal.

*Why several stages.* Even 10 microseconds per product would be 83 minutes per request. So: retrieval to about 1,500 candidates, a small model to 300, a large model for those, then the page rules.

*Candidates.* Vector search with the long-term profile and with the session; item-to-item from the last viewed and bought products; categories the person visits; products bought repeatedly, such as coffee, at the right time; new products by content; popular ones by region. Remove what is out of stock, cannot be delivered, or was just bought and is not bought repeatedly.

*Ranker.* One row per product shown. Heads for click, purchase after click, and return after purchase. Features about the person, the product, the price compared with what the person usually pays, delivery time, and the session. The purchase label is complete only after some days and the return label after weeks, so I train the click head on fresh data, and correct for purchases and returns that have not arrived yet (Chapter 80 treats delayed conversions). The probabilities must be calibrated by product type, because they are multiplied by prices.

*Page.* The best 20 single products may be 20 pairs of shoes. I choose one at a time with a penalty for similarity, limit products per brand, and reserve one or two places for exploration, with the probability stored.

*Capacity.* 100,000 requests with 300 candidates are 30 million scores per second. The vectors, 256 numbers of one byte each, take 128 GB per copy. The time limit is split into 5 ms for the user state, 25 for retrieval, 20 for features, 5 for the small model, 25 for the ranker and 5 for the page, with 15 in reserve.

*Evaluation and failure.* Offline: recall by source on later purchases, calibration and log loss of each head, all on later days than the training data. Online: an experiment by user for several weeks, long enough to see returns. If a stage fails: stored list, then popular products by region, always with the check of stock and rules.

*Offer a choice.* "I could now go deeper into the training data for returns, the first page of a new visitor, or the capacity of the feature store. Which is most useful to you?"

**Exercise 78.27 (design).** The interviewer changes one thing: "Now it is a film service with 3,000 titles and 5 million users, and recommendations may be a day old." Which parts of your design disappear?

*Solution.* Retrieval disappears first. With 10 microseconds per title, all 3,000 titles take 30 ms on one core, so there is nothing to approximate, no vector index, and no problem of matching index versions. All pages can be computed at night: 5 million users with 3,000 titles are $1.5\times10^{10}$ scores, and at 10 microseconds each this is 150,000 core-seconds, about 42 core-hours, or less than an hour on 50 cores. Serving becomes a lookup by user. Matrix factorization is a sensible first model, since the titles are few and each has many views.

Other parts become more important. A film takes two hours, so a bad suggestion costs more than a bad short video. People watch few titles, so the data per user are few. The same titles are suggested for weeks, and repetition must be handled. Several people may use one account. New titles are rare and important, so their first position can be decided by content and by a planned exposure instead of a general exploration system. The daily update also has a cost: somebody who finished a film this evening should not see it suggested. A small filter at request time solves that, without making the whole system real-time. If the interviewer asks which row of films to show first, this is a ranking problem again, with rows as items.

The next block recomputes the small examples of this chapter, so that a wrong digit in the text would stop it.

```python
def g78_check_examples():
    from statistics import NormalDist
    near = lambda a, b, tol=6e-4: abs(a - b) <= tol
    N = NormalDist()
    # scale and the purchase table
    assert near(5e8 * 1e-5, 5000) and near(5000 / 60, 83.3, 0.1)
    ph = g78_sim["phone"]
    assert near(ph["case"], .816) and near(ph["book"], .577) and near(ph["charger"], .577)
    rep = g78_item_item(g78_shop, m=1)["phone"]
    assert near(rep["case"], .544) and near(rep["book"], .385) and near(rep["charger"], .289)
    assert near(ph["book"] + g78_sim["case"]["book"], .931) and g78_sim["case"].get("charger") is None
    assert 10_000 * 9_999 // 2 == 49_995_000
    assert near(1 / 61 + 1 / 62, .0325, 6e-5) and near(1 / 61, .0164, 6e-5) and near(1 / 62, .0161, 6e-5)
    # pre-ranker thresholds and survival of one item
    s, t = N.inv_cdf(1 - 10 / 3000), N.inv_cdf(1 - 100 / 3000)
    assert near(s, 2.71, .005) and near(t, 1.83, .005)
    assert near(N.cdf((2.7 - t) / .19 ** .5), .976) and near(N.cdf((2.1 - t) / .51 ** .5), .65, .006)
    # value function, funnel, watch time
    V = lambda c, sec, l, h: c + .02 * sec + 5 * l - 20 * h
    assert near(V(.3, 6, .01, .01), .27) and near(V(.2, 15, .03, .002), .61) and near(V(.25, 5, .02, .004), .37)
    assert near(.008 * 20 * .5, .08) and near(.006 * 20 * .9, .108)
    assert near((30 + 60 + 10 + 20) / 96, 1.25) and near(1.25 / 1.2, 100 / 96)
    # calibration by segment
    assert near(.12 + 2 * .045, .21) and near(.10 + 4 * .05, .12 + 4 * .045)
    assert near(.2 + 4 * .02, .28) and near(.1 + 4 * .06, .34)
    # maximal marginal relevance
    rel = {"A": .9, "B": .85, "C": .6, "D": .5}
    sm = {"AB": .9, "AC": .1, "AD": 0, "BC": .2, "BD": 0, "CD": .8}
    S = []
    while len(S) < 3:
        S.append(max((i for i in rel if i not in S), key=lambda i: .7 * rel[i] - .3 * max(
            (sm["".join(sorted(i + j))] for j in S), default=0)))
    assert S == ["A", "C", "B"]
    # coverage, greedy bound
    assert near(.6 * .5 + .4 * .6, .54) and near(.6 * .75, .45) and near(.75 ** 4, .316)
    # smoothing, exploration, Gini
    assert near(3 / 51, .059) and near(2 / 70, .029) and near((.05 * .95 / 1000) ** .5, .007)
    assert near(.2 * .02 * 1e5 - 10, 390) and near(.2 * .02 * 1e3 - 10, -6) and near(10 / (.2 * .02), 2500)
    assert near(.03 * .01 * 1e5 - 1000 * .04, -10)
    gini = lambda x: sum((2 * i - len(x) - 1) * v for i, v in enumerate(sorted(x), 1)) / (len(x) * sum(x))
    assert near(gini([25] * 4), 0) and near(gini([0, 0, 10, 90]), .7) and near(gini([0, 0, 0, 1]), .75)
    # session state, off-policy estimate
    st = 1.0
    st = st / 2 + 1; assert near(st, 1.5)
    st = st / 2 - 1; assert near(st, -.25)
    assert near(g78_ips(g78_log, {"A": .25, "B": .75}), .833)
    # capacity
    assert 10 + 35 + 10 + 25 + 10 + 40 + 10 + 10 == 150
    assert near(1.75e16 / 3e14, 58.3, .1) and near(1e7 / 3600, 2778, 1) and near(2e6 / 2778, 720, 1)
    assert 5e8 * 512 == 256e9 and near(2e6 * 200 * 86400 / 1e12, 34.56)
    # exercises
    assert near(3 / 6, .5) and near(6 / 30, .2) and near(.2 * 6 / 9, .133)
    assert near(.9 * .95 * .8, .684) and near(48 / 560, .0857) and near(2e8 * 128, 25.6e9)
    assert near(50_000 * 400 * 2e7 / 2.5e13, 16) and near(1.25 * .72 * .96, .864)
    assert near(50_000 * .036, 1800) and near(1800 * 48, 86_400)
    assert near(75_000 * 500 / 500_000, 75) and near(75_000 * 500 / 200_000, 187.5)
    assert near(10 / .0015, 6667, .5) and near((.06 * .94 / 500) ** .5, .011) and near(.015 / .0106, 1.4, .02)
    assert 5 + 25 + 20 + 5 + 25 + 5 + 15 == 100 and near(5e6 * 3000 * 1e-5 / 3600, 41.7, .1)
    return "small examples confirmed"

print(g78_check_examples())
```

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
