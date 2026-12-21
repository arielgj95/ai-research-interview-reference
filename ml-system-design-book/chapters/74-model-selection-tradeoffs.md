# Model selection and architecture trade-offs

A faster model scores worse on the offline test. A slower model handles new users better. Which one should you ship? Ask how common those users are, how much delay the product can tolerate, and what the simpler baseline already achieves. With those answers you can decide which measurements would change the choice.

We will compare models by what they do for a particular request, how their costs change with traffic, and whether a combination of models can satisfy constraints a single model would miss.

## Selection as constrained optimization

Write the choice as

```math
m^\star=\arg\max_{m\in\mathcal M}\ \text{Quality}(m)\quad\text{subject to}\quad
\text{Latency}_{p99}(m)\le L,\ \ \text{Cost}(m)\le C,\ \ \text{Memory}(m)\le M,\ \dots
```

where quality is measured on the metric that predicts the online objective, and the constraints come from the requirements (Chapter 69). When several objectives compete without hard limits, the useful object is the **Pareto frontier**: the set of models not dominated by any other in all of quality, latency and cost. A model off the frontier should never be chosen; among frontier models, the choice depends on the exchange rate between quality and cost.

That exchange rate can be estimated. If an improvement $\Delta$ in an offline metric translates, through an online experiment or a historical calibration, into an improvement $v\Delta$ in value per request, and the system serves $Q$ requests per year, the model is worth adopting when

```math
v\thinspace\Delta\thinspace Q > \Delta\text{Cost}_{\text{serving}}+\Delta\text{Cost}_{\text{training}}+\Delta\text{Cost}_{\text{maintenance}}.
```

A 0.1% relative gain in conversion is worth a great deal in a store with billions of sessions and nothing in a low-traffic internal tool; a model that doubles serving cost to obtain it may still be worthwhile in the first case. Interviewers rarely expect exact numbers, but they reward the habit of asking what incremental accuracy is worth and what it costs.

## Always establish a baseline

Every design should begin with the simplest model that could work, for three reasons. A baseline calibrates expectations: if a popularity ranker achieves most of the attainable quality, an elaborate model is not worth its cost. A baseline is a fallback when the complex model fails. And a baseline exposes data problems quickly: if logistic regression achieves an implausibly high AUC, the features probably leak.

Typical baselines are heuristics (popularity, recency, most-recently-viewed, business rules), **logistic regression** on well-engineered features, and **gradient-boosted decision trees**. Logistic regression remains important in interviews and in production because it is fast to train and serve, its calibrated probabilities follow from its loss, its coefficients are interpretable, it scales to billions of sparse features with online learning (as in classic ads click prediction), and it is easy to debug. Its weakness is that it cannot represent interactions unless they are supplied as crosses.

## Comparing candidates statistically

Every selection in this chapter ends with a comparison of measured quality, and the measurement has an error that an expert is expected to quantify. Three results cover most interview follow-ups.

**Pair the comparison.** Two models evaluated on the same test examples have per-example losses $\ell_A$ and $\ell_B$ that are strongly correlated, because hard examples are hard for both. The variance of the estimated difference of means is

```math
\mathrm{Var}\big(\bar\ell_A-\bar\ell_B\big)=\frac{\sigma_A^2+\sigma_B^2-2\rho\thinspace\sigma_A\sigma_B}{n},
```

so with correlation $\rho$ near one the paired difference is far more precise than the two means compared as if they came from separate test sets. The standard error of the difference is computed from the per-example differences $\ell_{A,i}-\ell_{B,i}$, and a bootstrap that resamples examples (not models) gives an interval for any metric, including ones that are not averages, such as AUC, for which DeLong's method gives the paired variance in closed form (Chapter 11). Two refinements matter in production data. If examples are clustered (many examples per user, query or session) the effective sample size is the number of clusters, not of examples, and the standard error must be computed from cluster-level means or a cluster bootstrap. And if the comparison will drive a launch, the test set must come from the deployment distribution and time period, not a random split of history (Chapter 72).

The laboratory compares two models on 20,000 examples whose per-example log losses have correlation 0.980: model B is better by 0.0038, with a paired standard error of 0.00050 against 0.00355 if the two means were treated as independent, seven times larger, and a paired bootstrap interval of 0.0029 to 0.0047. When the examples come from 2,000 users with a per-user effect on the difference, the standard error is 0.00061 if examples are treated as independent and 0.00121 computed over user clusters, twice as large.

```python
import numpy as np, math
# Comparing two models on the same test set. Per-example log losses of the two models are strongly
# correlated (they fail on the same hard examples), so the paired difference has a much smaller variance.
cm_rng = np.random.default_rng(7401)
n = 20_000
hard = cm_rng.gamma(1.0, 0.35, n)                        # per-example difficulty shared by both models
lossA = hard + cm_rng.normal(0, 0.05, n)
lossB = hard * 0.99 + cm_rng.normal(0, 0.05, n)         # model B is 1% better on every example
diff = lossA - lossB
se_paired = diff.std(ddof=1) / math.sqrt(n)
se_unpaired = math.sqrt(lossA.var(ddof=1) / n + lossB.var(ddof=1) / n)
print(f"mean log loss A {lossA.mean():.4f}, B {lossB.mean():.4f}, difference {diff.mean():.4f}")
print(f"standard error of the difference: paired {se_paired:.5f}, as if from independent test sets {se_unpaired:.5f} "
      f"(ratio {se_unpaired / se_paired:.1f}); correlation of per-example losses {np.corrcoef(lossA, lossB)[0, 1]:.3f}")
boot = [diff[cm_rng.integers(0, n, n)].mean() for _ in range(1000)]
print(f"paired bootstrap 95% interval for the difference [{np.quantile(boot, 0.025):.4f}, {np.quantile(boot, 0.975):.4f}]")
# Examples are often not independent: 2,000 users with 10 examples each and a per-user effect on the difference.
users = np.repeat(np.arange(2000), 10)
diff_c = diff + cm_rng.normal(0, 0.05, 2000)[users]
naive = diff_c.std(ddof=1) / math.sqrt(n)
per_user = np.bincount(users, diff_c) / 10
cluster = per_user.std(ddof=1) / math.sqrt(2000)
print(f"with a per-user effect: standard error assuming independent examples {naive:.5f}, by user clusters {cluster:.5f}")
```

**Selection inflates the winner.** Choosing the best of $k$ candidates (hyperparameter settings, architectures, checkpoints, prompt variants) by their validation scores selects partly on noise. If all candidates had the same true quality and each validation estimate had standard error $\sigma$, the winner's measured advantage would be $\sigma\thinspace m_k$, where $m_k$ is the expected maximum of $k$ standard normals ($m_k\le\sqrt{2\ln k}$, and about 1.54, 2.51 and 3.24 for $k=10$, 100 and 1,000). Real candidates differ, but the optimism remains, by the same mechanism as the optimizer's curse of Chapter 68. The remedy is procedural: keep a **confirmation set** untouched by selection and report the winner's score on it, or correct for the number of comparisons. Repeatedly reusing one test set for model selection turns it into a validation set and makes its scores optimistic in the same way.

**Offline gains are attenuated online.** Across many launches, regress the online effect of each change on its offline effect. Even if online effects were exactly proportional to true offline effects, $y=\beta d$, the regression on noisy offline estimates $\hat d=d+e$ has slope

```math
\beta\thinspace\frac{\mathrm{Var}(d)}{\mathrm{Var}(d)+\mathrm{Var}(e)},
```

the classical attenuation of errors-in-variables. The slope fitted on history is the right factor for translating the next offline gain into an online expectation, and it is smaller than the "true" transfer for two reasons that compound: the offline metric measures something different from the online objective, and it is noisy.

The laboratory gives all candidates equal true quality and a validation standard error of 0.004. The winner of 10, 100 and 1,000 candidates shows a validation gain of 0.0062, 0.0101 and 0.0129, matching $\sigma m_k$ (0.0062, 0.0100 and 0.0129) and below the $\sigma\sqrt{2\ln k}$ approximation; on a confirmation set its gain is zero within 0.0001. Across 400 simulated launches with a true transfer of 0.5 and offline noise as large as the true effects, the fitted slope of online on offline effects is 0.280, against the predicted 0.25.

```python
# Selecting the best of k candidates on a noisy validation set. All candidates have the same true quality;
# the winner's validation score is optimistic by about sigma * E[max of k standard normals].
wc_rng = np.random.default_rng(7402)
sigma = 0.004                                            # standard error of each validation estimate
for k in [10, 100, 1000]:
    val = wc_rng.normal(0, sigma, (2000, k))
    best = val.max(axis=1)
    fresh = wc_rng.normal(0, sigma, 2000)                 # the winner re-measured on a confirmation set
    m_k = wc_rng.standard_normal((4000, k)).max(axis=1).mean()
    print(f"k={k:5d}: winner's validation gain {best.mean():+.4f} (sigma * E[max] = {sigma * m_k:.4f}; "
          f"sigma*sqrt(2 ln k) = {sigma * math.sqrt(2 * math.log(k)):.4f}); "
          f"on a confirmation set {fresh.mean():+.4f}")
# Offline-online attenuation: true effects d ~ N(0, 0.01^2); offline estimates add noise of sd 0.01; online
# effects equal 0.5 d plus noise. The regression slope of online on offline is 0.5 * 0.5 = 0.25.
d = wc_rng.normal(0, 0.01, 400); off = d + wc_rng.normal(0, 0.01, 400); on = 0.5 * d + wc_rng.normal(0, 0.002, 400)
slope = np.polyfit(off, on, 1)[0]
print(f"slope of online on offline effects across 400 launches: {slope:.3f} (true transfer 0.5, attenuation "
      f"factor Var(d)/(Var(d)+noise) = 0.5, predicted slope 0.25)")
```

## Matching model families to problem shapes

The shape of the input and of the decision suggests a family; the constraints then select within it.

| Problem shape | Typical first choice | Why |
|---|---|---|
| Tabular features, up to millions of rows, heterogeneous types | Gradient-boosted trees | Handle heavy tails, missing values and interactions with little tuning |
| Billions of examples with high-cardinality IDs | Embeddings plus MLP or cross network (DLRM, DCN) | Learn representations of IDs; scale with data |
| Retrieval from millions to billions of items | Two-tower model with approximate nearest-neighbour search | Item embeddings precomputed; sublinear search |
| Precise ordering of tens to hundreds of candidates | Cross-encoder or feature-rich ranker | Joint modelling of query and candidate |
| Ordered user behaviour | Sequence models (transformers, attention over history) | Use order and content of recent actions |
| Relational data (social graph, transaction graph) | Graph features, graph neural networks | Information flows along edges |
| Text, images, audio | Pretrained encoders, fine-tuned or frozen | Transfer from large-scale pretraining |
| Open-ended generation and reasoning | Large language models with retrieval and tools | Generality; tools and retrieval supply facts |
| Sequential decisions with delayed outcomes | Bandits, then reinforcement learning when justified | Exploration and credit assignment |

**Why trees often win on tabular data.** Gradient-boosted trees fit piecewise-constant functions by greedily choosing informative splits, are invariant to monotone transformations of features, handle missing values natively, ignore uninformative features well, and capture interactions through successive splits. Neural networks are biased toward smooth functions, are sensitive to feature scaling and heavy tails, and are more easily distracted by uninformative features; on medium-sized tabular benchmarks, tuned tree ensembles usually match or beat them (Grinsztajn et al., 2022). **Why neural networks become attractive at scale.** With very large data, high-cardinality categorical variables learned as embeddings, sequences, text and images, multi-task objectives, and the need to share representations across tasks and surfaces, neural networks overtake trees: they learn representations rather than relying on engineered features, and their training scales on accelerators. Large recommendation and ads systems are therefore neural, while many fraud, risk and pricing systems with rich engineered features use trees, often combined with neural embeddings as features.

### Choose a model when the traffic mix changes

Suppose an established-user request can use a small linear scorer, which adds weighted input features. A larger interaction model can learn that one feature matters only when another feature is present. In offline tests the larger model improves accuracy from 90% to 91% for existing users and from 60% to 72% for new users. To use it, you have a capacity limit of 120 large-model calls per second at a peak of 1,000 requests per second.

If 100 of those requests come from new users each second, send those 100 to the larger model first. The expected gain is $100(0.72-0.60)=12$ more correct results per second. Sending 100 established requests would gain only $100(0.91-0.90)=1$ on the tested mix. If spare capacity can serve 20 established requests, it adds $0.2$ expected correct results per second. This arithmetic assumes the two measured gains apply to the requests you route and gives each correct result the same value.

Now the launch doubles new-user traffic to 200 requests per second at the same total peak. Serving all of them with the larger model would exceed capacity by 80 requests per second. One feasible design routes 120 and gives the rest the linear scorer. If routing is random within the new-user group, accuracy for that group is $`(120\cdot0.72+80\cdot0.60)/200=67.2\%`$. A better policy might select the cases most likely to benefit, but you would need held-out outcomes and a routing-time signal to support that claim. Measure latency and quality for both routes during canary, including cases that unexpectedly fall back.

```python
from fractions import Fraction

large_calls = 120
new_requests = 200
routed_accuracy = (large_calls * Fraction("0.72")
                   + (new_requests - large_calls) * Fraction("0.60")) / new_requests
assert routed_accuracy == Fraction("0.672")
```

## Retrieval and ranking architectures

**Matrix factorization** represents users and items by vectors whose inner product predicts affinity (Chapter 54). It captures collaborative signal well, but it cannot use content or context, and it cannot represent new users or items. **Two-tower models** generalize it: a user tower encodes user and context features, an item tower encodes item features, and the score is the inner product $u^\top v$. Because the item tower does not see the user, item embeddings can be computed once and indexed, so retrieval over a billion items costs an index lookup, not a billion model evaluations. That separability is also the limitation: features interact only through the final dot product, so the model cannot express rich interactions between a specific user and a specific item.

**Cross-encoders** feed the user (or query) and the candidate jointly into one model, typically a transformer over the concatenated query and document text, so every feature can interact with every other. They are much more accurate for fine distinctions and much more expensive: scoring $N$ candidates requires $N$ forward passes, none precomputable. **Late-interaction models** (ColBERT) sit between the two: they precompute per-token document embeddings and score with a cheap interaction (the sum over query tokens of the maximum similarity to document tokens), trading storage for accuracy.

**Cascades** use these differences. Cheap, separable models narrow the candidate set with high recall; expensive, interaction-rich models order the few that remain. A cascade beats one large model because the expensive model's cost is paid only on a small set, and the small set loses little if early stages have high recall (Chapter 68). Cascades have their own failure modes: an early stage with poor recall caps quality; stages trained on different distributions disagree (the ranker learns on impressions, the retriever on interactions); optimizing one stage can hurt the system (a retriever tuned for its own metric may supply candidates the ranker scores poorly); and the system is harder to debug. Joint evaluation of the whole cascade and stage-wise recall measurements are necessary.

**Ranking models** in large systems predict several engagement probabilities from rich features. Factorization machines model all pairwise interactions with factorized weights; DeepFM adds an MLP; DCN adds explicit cross layers; DLRM computes pairwise dot products of embeddings and feeds them to an MLP (Chapter 54). An MLP ranker over embeddings outperforms a tree ranker when IDs and sequences matter and data is plentiful; a tree ranker is competitive when features are well engineered and data is moderate, and it is cheaper to serve on CPUs.

## Sequence and graph models

When the order and content of recent behaviour matter, **sequence models** outperform aggregates. Recurrent networks process histories step by step and are cheap to update incrementally; transformers attend over the whole history in parallel, train faster on accelerators, and capture long-range dependencies, at a cost quadratic in sequence length (Chapters 15–17). In recommendation, transformer-based sequential models (SASRec, BERT4Rec, and generative recommenders such as HSTU) have become standard for histories of hundreds to thousands of events. Aggregates remain cheaper and more robust where histories are short or noisy.

**Graph models** help when relationships carry information that individual records do not: fraud rings sharing devices and cards, social recommendations, knowledge graphs. Graph features (degrees, shared neighbours, community labels, propagated risk scores) are cheap and often capture most of the value; graph neural networks learn from neighbourhoods directly but raise systems problems: neighbourhood explosion with depth, the cost of fetching neighbours at serving time, and keeping embeddings fresh as the graph changes (Chapter 83).

## One model or many

Systems serving many regions, surfaces or categories must choose between **one global model**, **many specialized models**, and intermediates. A global model with region or surface features shares statistical strength (small regions benefit from large ones) and is cheaper to maintain, but it may underfit distinct segments. Separate models fit each segment but multiply maintenance and starve small segments of data. **Shared backbones with specialized heads** and **mixtures of experts** with segment-dependent gating are common intermediates. **Hierarchical models** formalize partial pooling: a segment's parameters are shrunk toward a shared mean in proportion to how little data it has, as with smoothed ratios in Chapter 73.

**Multi-task learning** trains one model on several related objectives (click, like, share, long watch, purchase), sharing representations. Benefits are data efficiency for sparse tasks, a single model to serve, and consistent features. The main risk is **negative transfer**: tasks that conflict degrade each other through shared parameters. Architectures such as multi-gate mixture of experts (MMoE) and progressive layered extraction (PLE) give each task its own gated combination of shared experts, which reduces interference. **Loss weighting** matters because tasks have different scales and noise levels; fixed weights tuned on validation data are common, and adaptive schemes weight tasks by learned homoscedastic uncertainty (Kendall et al., 2018) or balance gradient norms (GradNorm). **Cascaded conversion modelling** handles tasks defined on nested populations: modelling $P(\text{click})$ and $P(\text{click and convert})$ on all impressions and deriving $P(\text{convert}\mid\text{click})$ as their ratio allows both model heads to use impression-level data. The ratio identifies the conditional probability where the click probability is positive, which can still be unstable when it is very small. It does not identify what would happen if currently unexposed items were shown. That needs information about the logging policy, exploration data, or other identifying assumptions.

## Objectives: what the model is trained to predict

**Pointwise, pairwise and listwise ranking.** Pointwise losses (logistic loss on clicks) predict a score per item independently; pairwise losses (RankNet, BPR) train the model to order pairs correctly; listwise losses (softmax cross-entropy over a list, LambdaRank's metric-weighted gradients) optimize a whole list's ordering (Chapter 54). Pointwise models remain dominant in large production rankers because their outputs are calibrated probabilities that can be combined across tasks and used in auctions, because they train on the natural unit of logged data, and because they scale easily; pairwise and listwise objectives help when only the order matters and labels are relative judgments, as in search relevance.

**Regression, classification, or distributions.** Predicting a delivery time as a single number by minimizing squared error yields the conditional mean, which is not what a delivery promise needs: a promise must be met with high probability, which requires a quantile. Training with the **pinball loss** $\rho_\tau(y-\hat y)=\max\big(\tau(y-\hat y),(\tau-1)(y-\hat y)\big)$ yields the $\tau$-quantile directly; predicting a full distribution (mixture densities, discretized bins) supports several decisions from one model. Classification of a continuous outcome into buckets is sometimes easier to train and calibrate. The choice follows from how the prediction is consumed (Chapter 84).

**Calibration versus ranking.** Discrimination (ranking quality, measured by AUC) and calibration (whether predicted probabilities match frequencies) are different properties; a model can have excellent AUC and badly wrong probabilities (Chapter 11). Calibration matters whenever probabilities are consumed as probabilities: auctions, expected-value combinations of several heads, thresholds derived from costs, and inventory decisions. Post-hoc **calibration methods** map scores to probabilities on held-out data: Platt scaling (a logistic regression on the score), isotonic regression (a monotone step function, more flexible, needs more data), and temperature scaling for neural networks. Calibration should be checked by segment, since a globally calibrated model can be miscalibrated for each region in opposite directions.

## Efficiency: size, latency, and hardware

A model's serving cost is not its parameter count or its FLOPs alone. **Memory-bound** computations, such as embedding lookups, small-batch matrix–vector products, and autoregressive decoding, are limited by bytes moved, not arithmetic; **compute-bound** ones, such as large-batch matrix multiplications and prompt processing, by arithmetic (Chapter 98). A model with fewer FLOPs but irregular memory access, many small kernels, or poor batchability can be slower than a larger, regular one. **Batchability** matters because accelerators are efficient only with batches: a ranker scoring 500 candidates per request batches naturally; a model called once per request with variable shapes does not.

Efficiency techniques change the frontier (Chapter 45). **Knowledge distillation** trains a small student to match a large teacher's outputs, often recovering most of the teacher's quality at a fraction of the cost; a common pattern is **teacher offline, student online**, where the teacher labels data in batch (including unlabeled data) and only the student serves. In search, a cross-encoder teacher distilled into a two-tower or smaller cross-encoder student is standard. **Quantization** reduces precision (to 8 or 4 bits), reducing memory traffic and size with small quality loss when calibrated; it is complementary to distillation (a distilled model can also be quantized). **Pruning** removes weights or structures; unstructured sparsity rarely speeds up dense hardware, while structured pruning (heads, channels, layers) does.

**Mixtures of experts** (Chapter 20) activate a subset of parameters per token, so compute per token is that of a much smaller dense model while capacity is that of a much larger one. The system costs are memory (all experts must be resident), communication (tokens routed to experts on other devices, all-to-all exchanges), load imbalance (popular experts become hot spots, which load-balancing losses mitigate), and serving complexity at small batch sizes, where expert parallelism is inefficient. MoE is attractive when training compute is the binding constraint and serving can batch heavily.

**Ensembles** average several models and reliably improve accuracy, because errors that are not perfectly correlated partially cancel: averaging $k$ predictors with error variance $\sigma^2$ and pairwise correlation $\rho$ gives variance $\sigma^2(\rho+(1-\rho)/k)$. They multiply serving cost, so production systems often distill an ensemble into one model, or use ensembles only offline.

**Why not use the largest model?** Because its marginal quality may not be worth its marginal cost at the system's volume; because it may violate the latency budget at the tail; because its accuracy gain may be in a stage that does not bind (a better ranker cannot fix poor retrieval); because the bottleneck may be missing information, which no model size fixes; because larger models are slower to retrain, slowing iteration; and because the same budget may produce more value as a smaller model plus better features, more training data, or a distilled student with a large teacher offline. A strong answer identifies which of these applies.

### Routing between a small and a large model

When two models differ in cost, the best system often uses both. Let a request's quality under the small model be $q_s(x)$ and under the large one $q_\ell(x)$, with gain $g(x)=q_\ell(x)-q_s(x)$ and extra cost $c$ per large call, expressed in the same units as quality. A router sees a score $s(x)$, an estimate of the gain. Maximizing expected quality minus cost, the optimal rule calls the large model exactly when

```math
\mathbb E\big[g(x)\mid s(x)\big]>c,
```

which is a threshold on the score if the conditional expected gain increases with it. The value of routing depends on how **concentrated** the gain is: if most requests are easy and a few gain a lot, routing a small fraction captures most of the large model's benefit; if the gain is spread evenly, routing is no better than random. It also depends on the router's **discrimination**: the curve of quality against the fraction routed lies between the random-routing line and the oracle curve, and the router's quality is the area it recovers. Calibrating the router (estimating $\mathbb E[g\mid s]$ on held-out data) turns a cost change into a threshold change without retraining. The same analysis covers cascades with early exits and model escalation on low confidence (Chapter 76); FrugalGPT (Chen et al., 2023) learns which combination of language-model APIs to call per query, and RouteLLM (Ong et al., 2024) trains routers between a strong and a weak model from preference data, reporting cost reductions of more than half in some settings without loss of response quality (both from their abstracts).

The laboratory draws gains for 200,000 requests, 20% of which gain substantially from the large model. With the small model alone, quality is 0.7000; with the large model on every request, 0.7581. An oracle router reaches 0.7423 by routing 10% of requests and 0.7533 by routing 30%; a router whose score has noise of standard deviation 0.10 reaches 0.7384 and 0.7476; with noise 0.30, 0.7249 and 0.7383; random routing 0.7059 and 0.7176. With a cost of 0.05 quality units per large call, the rule routes 16.0% of requests and achieves a net value of 0.7347, against 0.7000 for the small model alone and 0.7081 for the large model everywhere.

```python
# Cost-aware routing between a small and a large model. Per request, the large model's quality gain g
# over the small one is heavy-tailed (most requests are easy); a router sees a noisy estimate of g.
# Rule: route to the large model when the expected gain given the router's score exceeds the extra cost c.
ro_rng = np.random.default_rng(7403)
n = 200_000
g = np.where(ro_rng.random(n) < 0.2, ro_rng.exponential(0.25, n), ro_rng.exponential(0.01, n))   # gain per request
q_small = 0.70
def frontier(score, fracs=(0.1, 0.2, 0.3, 0.5)):
    order = np.argsort(-score)
    return [q_small + g[order[:int(f * n)]].sum() / n for f in fracs]
fracs = (0.1, 0.2, 0.3, 0.5)
for name, score in [("oracle router", g), ("noisy router (noise sd 0.10)", g + ro_rng.normal(0, 0.10, n)),
                    ("noisy router (noise sd 0.30)", g + ro_rng.normal(0, 0.30, n)), ("random routing", ro_rng.random(n))]:
    print(f"{name:30s}: mean quality when routing " + ", ".join(f"{int(f*100)}% -> {v:.4f}" for f, v in zip(fracs, frontier(score))))
print(f"all requests to the large model: {q_small + g.mean():.4f}")
# Threshold from the cost: with c = 0.05 quality units per large call, route if E[g | score] > c.
c = 0.05; score = g + ro_rng.normal(0, 0.10, n)
bins = np.quantile(score, np.linspace(0, 1, 51)); idx = np.clip(np.searchsorted(bins, score) - 1, 0, 49)
cond = np.bincount(idx, g, 50) / np.bincount(idx, minlength=50)          # E[g | score bin], estimated
route = cond[idx] > c
print(f"cost {c}: route {route.mean():.1%} of requests; net value {q_small + (g * route).mean() - c * route.mean():.4f} "
      f"vs all-small {q_small:.4f} and all-large {q_small + g.mean() - c:.4f}")
```

## Rules, bandits, and reinforcement learning

**Rules plus models.** Rules encode known invariants and policies exactly; models estimate uncertain quantities. Rules belong **before** the model when they define eligibility (exclude out-of-stock items, blocked users, prohibited content) and **after** it when they constrain the final decision (diversity quotas, frequency caps, legal requirements), implemented as constrained re-ranking. Rules should not compensate for model errors on an ad hoc basis, which accumulates brittle logic; and models should not learn invariants, which they would only approximate. The decision layer that combines them is described in Chapter 68.

**Supervised ranking versus bandits.** A supervised ranker learns from logged data and exploits it; it never deliberately tries uncertain options, so it cannot learn about options its predecessor never showed. **Contextual bandits** choose actions to balance expected reward against information gain (Chapter 31): Thompson sampling, upper-confidence bounds, or $\epsilon$-greedy with logged propensities. They are appropriate when the action space is moderate, rewards arrive quickly, and exploration is affordable, as with new-item exposure, notification timing, or creative selection.

**When reinforcement learning is justified.** Full reinforcement learning is warranted when decisions are sequential and current actions change future states and rewards substantially, when long-term outcomes differ from immediate ones, and when there is a way to learn safely: a simulator, a large exploration budget, or reliable off-policy data. Robotics, game playing, data-centre control and language-model post-training meet these conditions (Chapters 91 and 94). Many product problems do not: their per-request decisions affect the future mainly through slow feedback loops that are better handled by long-term objectives, exploration and experimentation. Using reinforcement learning without a credible way to evaluate policies offline or explore online safely is a common overreach.

## Pretraining, fine-tuning, and retrieval augmentation

For text, vision and audio, the first choice is usually a pretrained model. **Frozen backbone** plus a task head is cheapest, shares one representation across tasks, and suits small labelled datasets. **Full fine-tuning** gives the best task quality with enough data but produces a separate model per task. **Parameter-efficient fine-tuning** (adapters, LoRA) trains small additions, storing one shared backbone and many small task modules, which suits multi-tenant serving.

For language-model applications, the recurring choice is among **retrieval-augmented generation**, **fine-tuning**, and **long context**. Retrieval supplies fresh, attributable, permission-controlled facts at query time; it suits knowledge that changes, must be cited, or differs by user or tenant (Chapter 88). Fine-tuning changes behaviour, style, format and domain skills; it is poor for injecting facts that change, because updating them requires retraining and the model cannot cite or forget them reliably. Long context puts entire documents in the prompt; it avoids retrieval errors for moderate corpora but costs compute that grows with context length and suffers from degraded use of information in long contexts. Combinations are common: fine-tune for behaviour, retrieve for facts.

## Data regimes and scaling

**Label scarcity** favours simpler models, strong priors, pretrained representations, transfer from related tasks, weak supervision and active learning (Chapter 72); complex models overfit. **Massive data** favours models whose capacity grows with data, embedding-based neural networks and transformers, and makes training throughput and data quality the binding constraints. **Scaling laws** describe how loss falls as a power law in parameters, data and compute (Chapter 12). For language-model pretraining under a fixed compute budget $C\approx6ND$, the compute-optimal allocation grows parameters $N$ and tokens $D$ roughly in proportion, about 20 tokens per parameter in the Chinchilla analysis; models intended for heavy inference use are deliberately trained on more tokens than that, because a smaller model is cheaper to serve (Chapter 90). Diagnosing whether a system is **data-limited** (more data helps, bigger models do not) or **model-limited** (the reverse) is a matter of learning curves: train at several data and model sizes and look at which dimension moves validation loss.

### Extrapolating a learning curve

Whether more data will help is answered by fitting the learning curve and extrapolating it, and the fit has a theoretical anchor in simple cases. For a well-specified model with $d$ parameters fitted by maximum likelihood, the expected test log loss approaches the Bayes loss as

```math
\mathbb E[\ell_n]\approx\ell_{\text{Bayes}}+\frac{d}{2n},
```

because the estimate is asymptotically normal around the truth with covariance $I^{-1}/n$ ($I$ the Fisher information), and the excess loss is half the resulting quadratic form, whose expectation is $\mathrm{tr}(I\thinspace I^{-1})/(2n)=d/(2n)$. Real models are misspecified and over-parameterized, and their curves are better described empirically by $a+b\thinspace n^{-\alpha}$ (Chapter 12 develops scaling laws), but the three parameters carry the decision. The asymptote $a$ is the error that no amount of data removes with this model family, so a large gap between $a$ and the target says to change the model or the features, not to collect data. The exponent says how fast data pays. And the uncertainty of the extrapolation says how much to trust both: fits on small samples, where variance dominates, can place the asymptote anywhere in a wide range, so the curve should be measured at sizes spanning at least a decade, with repeated runs, before it is extrapolated by more than another decade.

The laboratory fits a logistic regression with 100 features, whose Bayes loss is 0.3283. At 1,000, 2,000, 4,000 and 8,000 examples the measured test losses are 0.3944, 0.3592, 0.3426 and 0.3339, against the asymptotic prediction of 0.3783, 0.3533, 0.3408 and 0.3346: the formula is accurate from about 4,000 examples, forty per parameter. A fit of $a+b\thinspace n^{-\alpha}$ gives $\alpha=1.04$, close to the theoretical 1, and an asymptote of 0.3262, below the Bayes loss, which is impossible and shows how loosely four points pin the asymptote; its prediction at 64,000 examples is 0.3271, against a measurement of 0.3284 and the theory's 0.3291.

```python
# Learning-curve extrapolation. Well-specified logistic regression with d = 100 features: asymptotic theory
# predicts test log loss = Bayes loss + d/(2n). Fit a + b n^(-alpha) on n <= 8,000 and extrapolate to 64,000.
lc_rng = np.random.default_rng(7404)
d = 100; w_true = lc_rng.normal(0, 0.3, d)
def lc_data(n):
    X = lc_rng.normal(size=(n, d)); p = 1 / (1 + np.exp(-X @ w_true))
    return X, (lc_rng.random(n) < p).astype(float)
Xte, yte = lc_data(100_000)
p_true = 1 / (1 + np.exp(-Xte @ w_true))
bayes = -np.mean(p_true * np.log(p_true) + (1 - p_true) * np.log(1 - p_true))
def lc_loss(n):
    X, y = lc_data(n); w = np.zeros(d)
    for _ in range(25):                                    # Newton's method with a fixed, small ridge
        q = 1 / (1 + np.exp(-X @ w)); H = X.T @ (X * (q * (1 - q))[:, None]) + np.eye(d)
        w += np.linalg.solve(H, X.T @ (y - q) - w)
    p = np.clip(1 / (1 + np.exp(-Xte @ w)), 1e-12, 1 - 1e-12)
    return -np.mean(yte * np.log(p) + (1 - yte) * np.log(1 - p))
ns = np.array([1000, 2000, 4000, 8000]); obs = np.array([np.mean([lc_loss(n) for _ in range(3)]) for n in ns])
def fit(ns, ls):                                           # grid over alpha, least squares for a and b
    best = None
    for alpha in np.linspace(0.3, 2.0, 171):
        A = np.c_[np.ones(len(ns)), ns ** -alpha]; coef = np.linalg.lstsq(A, ls, rcond=None)[0]
        r = np.sum((A @ coef - ls) ** 2)
        if best is None or r < best[0]: best = (r, coef[0], coef[1], alpha)
    return best[1:]
a, b, alpha = fit(ns, obs)
actual = lc_loss(64_000)
print(f"Bayes loss {bayes:.4f}; observed: " + ", ".join(f"n={n}: {l:.4f} (theory {bayes + d / (2 * n):.4f})" for n, l in zip(ns, obs)))
print(f"fit a + b n^-alpha: a={a:.4f}, alpha={alpha:.2f}; prediction at n=64,000 {a + b * 64000 ** -alpha:.4f}; "
      f"theory {bayes + d / 128000:.4f}; measured {actual:.4f}")
```

### Research on selection and routing

Two recent lines change how selection is done in practice. For tabular data, the evidence that tuned tree ensembles match or beat neural networks on medium-sized benchmarks (Grinsztajn et al., 2022) has been followed by pretrained tabular foundation models that predict in context, which make the baseline comparison of this chapter more important, not less. For language models, routing and cascading across models of different cost has become a design pattern of its own, with learned routers (RouteLLM), learned cascades (FrugalGPT), and quality–cost frontiers reported per task. The statistical points of this chapter apply to them unchanged: compare routers on paired traffic, keep a confirmation set, and expect offline gains to shrink online.

## Uncertainty, abstention, and humans in the loop

Some decisions should not be made automatically when the model is unsure. **Uncertainty estimates** come from calibrated probabilities, ensembles (disagreement among members), Bayesian approximations, or conformal prediction, which gives prediction sets with guaranteed coverage under exchangeability (Chapter 11). **Abstention** routes uncertain cases to a fallback: a human reviewer, a more expensive model, or a conservative default. The routing threshold is chosen by the cost of review against the cost of errors, and the reviewed cases become labelled data, which creates an **active learning** loop with the selection bias discussed in Chapter 72. Moderation, fraud review, medical triage and enterprise support are typical human-in-the-loop systems.

## Operational considerations

Models differ in how they live in production. **Retraining cost** and **iteration velocity** matter: a model that takes a week to train can be improved a few times a quarter; one that trains in an hour can be improved daily. **Hyperparameter search** multiplies training cost, which favours robust model families and transfer of hyperparameters across scales. **Interpretability** requirements (regulated credit decisions, medical support, content-policy appeals) favour models whose decisions can be explained, or require explanation tooling and documentation; explainability (post-hoc explanations of a black box) is weaker than interpretability (a model whose mechanism is understood). **Robustness** matters in adversarial domains (fraud, spam, abuse), where models relying on features adversaries can manipulate cheaply degrade quickly; ensembles of diverse signals and features that are costly to fake are more robust (Chapter 81). **Privacy** constraints may require on-device models (Chapter 87). **Compatibility** with the serving stack (supported operators, hardware, runtime) limits choices; an architecture that the serving system cannot run efficiently is not a real option.

Models enter production through a lifecycle covered in Chapter 76: a **model registry** stores versions with lineage and evaluation results; a **champion–challenger** process compares new candidates with the current model offline, in **shadow** (receiving real traffic without affecting decisions), and in online experiments; and the correlation between offline and online gains is tracked over time, because it determines how much offline improvements should be trusted. Every model needs a **fallback**: a simpler model or heuristic that serves when it fails.

### Practice with a latency budget and a release contract

A recommendation request retrieves candidates in 12 ms and fetches independent user and candidate features in 9 ms and 16 ms. It then scores 80 candidates. One ranker batch holds 32 candidates and takes 6 ms. The service budget is 55 ms. Estimate execution time when the two feature fetches can overlap. Then decide how to compare a challenger ranker that takes 9 ms per batch.

The two feature calls take $\max(9,16)=16$ ms on the critical path if they overlap and do not contend. Scoring needs $\lceil80/32\rceil=3$ batches, including the final 16 candidates. If all three run serially and the partial batch takes the same time, baseline execution takes $12+16+3\cdot6=46$ ms and the challenger takes 55 ms. That leaves no allowance for queueing, network variation or serialization in the challenger estimate. Stage percentiles cannot be added to establish the end-to-end p99. Replay requests with real candidate counts and measure that percentile under peak offered load. If the challenger reranks only the first 32 candidates, measure both quality on that smaller candidate set and the loss of relevant items excluded before reranking.

Store the candidate-generation version, feature schema, ranker, calibration and fallback together in the promoted bundle. Shadow the new bundle on identical requests to check score and latency changes without changing decisions. Use a randomized rollout for user outcomes and a tested rollback to a whole compatible bundle. A fast ranker on the wrong candidate set is a different experiment from a ranker-only comparison.

### Practice separating candidate count from request latency

A service narrows 500 million candidates to 1,000. It retains $1000/(500\cdot10^6)=2\times10^{-6}$ of the catalogue, a 500,000-fold reduction in the input count for the next stage. This is not a request speedup estimate. Candidate generation still has a cost, and the alternative design may never have intended to score the whole catalogue. Give both designs the same quality target and measure retrieval, feature calls and the final ranker on the same traffic.

Suppose retrieval keeps 95 of 100 judged relevant items, and the ranker keeps 90 of those survivors. The ranker kept $90/95$ of the items it was able to rank, and the end-to-end recall is $90/100$. The product $(95/100)(90/95)$ works because the second denominator counts the first stage's survivors. A stronger ranker can raise 90 to at most 95 with the same candidate set. If you also need higher end-to-end recall, change retrieval or add another candidate source.

## Worked examples

**A product-ranking model for an online store.** Requirements: rank 500 candidates per request within 40 ms at 100,000 requests per second, optimizing purchases with click and add-to-cart as auxiliary signals; billions of training examples; rich features including IDs, sessions and text. A gradient-boosted tree baseline on engineered features is built first. The main model is a multi-task neural ranker with embeddings for user, item, brand and query IDs, attention over the session sequence with the candidate as query, explicit feature crosses, and heads for click, add-to-cart and purchase, combined in a value function with calibrated outputs. Serving cost is controlled by batching all candidates of a request, quantizing embeddings, and caching item-side computations. A cross-encoder over query and product text is too expensive for 500 candidates, so it is distilled: its scores, computed offline, become a training target or a feature for the top candidates. The fallback is the tree model.

**A low-latency robotic grasp predictor.** Requirements: predict grasp success from a depth image and a candidate grasp on the robot's onboard computer in under 20 ms, with limited labelled data from real trials and abundant simulation. A small convolutional network pretrained in simulation and fine-tuned on real data, quantized for the onboard accelerator, fits the budget; a large vision transformer would not. The model outputs calibrated probabilities with an uncertainty estimate so that the planner can abstain and request a different view when unsure, and real-world failures are logged for retraining. The choice is driven by the latency and data constraints, not by benchmark accuracy.

## Implementation laboratory

The laboratory computes a Pareto frontier with the value of incremental accuracy, compares trees and a neural network on heavy-tailed tabular data, and compares calibration methods.

```python
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, log_loss
rng = np.random.default_rng(6)

# 1. Pareto frontier and the value of incremental quality.
models = {  # name: (relative conversion gain vs baseline, p99 ms, cost per 1M requests in $)
    "baseline GBDT": (0.000, 8, 2.0), "small MLP": (0.004, 10, 3.5), "DLRM-style": (0.009, 18, 9.0),
    "transformer ranker": (0.012, 45, 40.0), "transformer distilled": (0.010, 20, 12.0),
    "ensemble of three": (0.011, 50, 60.0),
}
def dominated(a, b):  # b dominates a
    return b[0] >= a[0] and b[1] <= a[1] and b[2] <= a[2] and b != a
frontier = [m for m, v in models.items() if not any(dominated(v, w) for w in models.values())]
print("Pareto frontier:", frontier)
requests_per_year, value_per_request = 3e10, 0.02     # $ of margin per request at baseline
for m in frontier:
    gain, p99, cost = models[m]
    net = gain * value_per_request * requests_per_year - (cost - 2.0) * requests_per_year / 1e6
    print(f"{m:22s} p99 {p99:3d} ms  net annual value vs baseline ${net/1e6:7.2f}M  within 40 ms: {p99 <= 40}")
```

```python
# 2. Trees vs a neural network on heavy-tailed tabular data with interactions and noise features.
n = 40_000
X = np.column_stack([rng.lognormal(0, 2, n), rng.lognormal(1, 1.5, n), rng.normal(size=n),
                     rng.integers(0, 50, n), *[rng.normal(size=n) for _ in range(10)]])
logit = (1.5 * (np.log1p(X[:, 0]) > 2) - 1.0 * (X[:, 1] > 20) * (X[:, 2] > 0)
         + 0.8 * np.isin(X[:, 3], [3, 7, 11, 19]) - 1.0)
y = rng.random(n) < 1 / (1 + np.exp(-logit))
tr, te = slice(0, 30_000), slice(30_000, None)
gbdt = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05).fit(X[tr], y[tr])
scaler = StandardScaler().fit(X[tr])
mlp = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=200, early_stopping=True,
                    random_state=0).fit(scaler.transform(X[tr]), y[tr])
mlp_log = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=200, early_stopping=True, random_state=0)
Xl = X.copy(); Xl[:, :2] = np.log1p(Xl[:, :2])
scaler_l = StandardScaler().fit(Xl[tr]); mlp_log.fit(scaler_l.transform(Xl[tr]), y[tr])
for name, p in [("GBDT, raw features", gbdt.predict_proba(X[te])[:, 1]),
                ("MLP, raw features", mlp.predict_proba(scaler.transform(X[te]))[:, 1]),
                ("MLP, log-transformed", mlp_log.predict_proba(scaler_l.transform(Xl[te]))[:, 1])]:
    print(f"{name:22s} AUC {roc_auc_score(y[te], p):.3f}")
```

```python
# 3. Calibration: a well-ranking but overconfident score, fixed by Platt scaling and isotonic regression.
n = 60_000
z = rng.normal(size=n)
p_true = 1 / (1 + np.exp(-(-2.0 + 1.2 * z)))
y = rng.random(n) < p_true
score = 1 / (1 + np.exp(-(-0.5 + 3.0 * z)))           # same ranking, wrong probabilities
cal, test = slice(0, 30_000), slice(30_000, None)
logit_s = np.log(score / (1 - score))
platt = LogisticRegression().fit(logit_s[cal, None], y[cal])
iso = IsotonicRegression(out_of_bounds="clip").fit(score[cal], y[cal])
def ece(p, y, bins=15):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(p[idx == b].mean() - y[idx == b].mean()) * np.mean(idx == b) for b in range(bins) if np.any(idx == b))
for name, p in [("raw score", score[test]), ("Platt", platt.predict_proba(logit_s[test, None])[:, 1]),
                ("isotonic", np.clip(iso.predict(score[test]), 1e-6, 1 - 1e-6))]:
    print(f"{name:9s} AUC {roc_auc_score(y[test], p):.4f}  log loss {log_loss(y[test], p):.4f}  ECE {ece(p, y[test]):.4f}")
```

The first block removes dominated models (the undistilled ensemble is worse than the transformer on every axis) and shows that, at 30 billion requests per year, several models' quality gains outweigh their extra serving costs, but only those within the 40 ms budget are eligible, so the distilled transformer is the best feasible choice. The second shows gradient-boosted trees outperforming an MLP (AUC 0.649 against 0.618) on data whose signal consists of sharp thresholds, an interaction and membership in a set of category values, mixed with ten uninformative features. Log-transforming the heavy-tailed inputs did not close the gap (0.606): the network's difficulty here is the irregular, axis-aligned shape of the target function and the noise features, the two explanations Grinsztajn et al. give for the advantage of trees, not only the scale of the inputs. One synthetic dataset proves nothing general; it illustrates why a tree baseline should always be run. The third shows that recalibration leaves AUC unchanged (Platt exactly, isotonic nearly, since its steps create ties) while sharply reducing log loss and calibration error.

## Interview questions with model answers

**"XGBoost or a neural network for this problem?"** Trees for moderate tabular data with engineered, heterogeneous features; neural networks for very large data with high-cardinality IDs, sequences, text or images, or when representations are shared across tasks. Start with trees as a baseline either way.

**"Why not use a cross-encoder for retrieval?"** It needs one forward pass per candidate, and nothing can be precomputed, so it cannot search millions of items. Use it to re-rank the top tens to hundreds, or distil it into the retriever.

**"How do you choose between one global model and per-region models?"** A global model with region features shares data and is cheaper to run; per-region models fit distinct regions but starve small ones. Check per-region performance of the global model; add specialized heads or experts for regions where it underperforms and data suffices.

**"Pointwise or listwise ranking loss?"** Pointwise when calibrated probabilities are needed downstream (combining heads, auctions) and labels are per-impression outcomes; listwise or pairwise when only the order matters and labels are relative judgments.

**"When would you use reinforcement learning instead of supervised learning?"** When decisions are sequential, they change future states and rewards, the long-term outcome differs from the immediate one, and there is a safe way to explore or simulate. Otherwise, supervised learning with exploration and long-term metrics is simpler and safer.

**"RAG or fine-tuning for a support assistant?"** Retrieval for product facts, policies and account data, which change and must be cited and permission-filtered; fine-tuning for tone, format and procedures. Usually both.

## Hard interview questions with worked answers

**Q1 (value of accuracy). "A new ranker improves offline NDCG by 2% and costs four times as much to serve. Should you ship it?"** It depends on what 2% NDCG is worth online and on whether the cost fits. First, measure the online effect in an experiment, because the offline-to-online relationship is uncertain; historically calibrated ratios between offline and online gains help predict it. Second, compute net value: online gain times value per request times volume, minus the serving-cost increase. Third, look for cheaper paths to most of the gain: distil the new ranker into the old architecture, apply it only to the top candidates or to high-value traffic, or cache its outputs. Ship the version on the frontier that maximizes net value within the latency budget.

**Q2 (multi-task). "Adding a 'share' head to a multi-task ranker improved shares but reduced purchases. Diagnose and fix."** Negative transfer through shared parameters: the share task pulled shared representations toward signals that do not help purchases, or its loss scale dominated the gradients. Check the loss weights and per-task gradient norms; move to an architecture with task-specific gating (MMoE, PLE) or separate towers for conflicting tasks; tune weights by the online objective rather than offline losses. Also check the value function: if the share head's output now receives weight in ranking, purchases may fall because ranking changed, not because the purchase head degraded, which is a policy question rather than a modelling one.

**Q3 (calibration drift). "A conversion model's AUC is stable but advertisers' costs rose 15% last month. What happened?"** Costs depend on predicted probabilities, not only their order, so the model's calibration likely drifted upward: a change in traffic mix, a new surface with lower conversion, a change in negative sampling rate, or a label pipeline change (attribution window, deduplication). Compare predicted and observed conversions by segment and time; recalibrate (a calibration layer retrained frequently on recent data is common in ads); add calibration ratio monitors by segment with alerts. AUC cannot detect this because it is invariant to monotone distortions.

**Q4 (MoE). "Your team proposes replacing a 7B dense model with a 47B mixture-of-experts model of similar per-token compute for a latency-sensitive chat product. What do you check?"** Memory: all 47B parameters must be resident, which needs several times more accelerator memory than the dense model, reducing room for KV caches and therefore concurrency. Communication: if experts are spread across devices, every layer needs all-to-all exchanges whose latency adds to time per token. Load balance: skewed routing creates stragglers. Batch efficiency: at small batch sizes, each expert sees few tokens, so expert matrix multiplications are inefficient and memory-bound. Quality per unit of serving cost, not per unit of training compute, decides; MoE often wins for high-throughput batched serving and loses for small-batch latency-critical serving.

**Q5 (offline comparison). "Model B beats model A by 0.3% in offline log loss on 50,000 test examples. Is that real?"** It depends on the paired standard error, not on the size of the test set alone. Compute the per-example differences in loss on the same examples and their standard error; because per-example losses of two similar models are highly correlated, this is often several times smaller than the error of either mean. If the test set has many examples per user or per query, compute it over clusters, since the effective sample size is the number of clusters. Then ask how B was chosen: if it was the best of many variants tried against this test set, its advantage is inflated by selection, and it should be confirmed on data not used for selection. Finally, use the historical slope between offline and online effects to say what to expect online, which is usually a fraction of the offline gain.

**Q6 (routing). "We pay for a large model on every request. How would you decide which requests need it?"** Estimate the gain of the large model per request on a labelled or judged sample, and measure how concentrated it is: if a small fraction of requests accounts for most of the gain, routing pays. Train a router to predict the gain from features available before the call (request length and type, retrieval confidence, the small model's own uncertainty), calibrate it to estimate the expected gain, and route when the expected gain exceeds the cost difference in the same units. Evaluate the router by its quality–cost curve against random routing and an oracle on paired traffic, keep a fallback to the large model for request types the router has not seen, and monitor the routed fraction and quality by segment after launch, since a router that drifts toward the small model saves money while losing quality where it matters.

## Exercises

**Exercise 74.1.** Five models have (quality, cost) of (0.80, 1), (0.82, 3), (0.81, 4), (0.85, 6), (0.84, 8). Which are on the Pareto frontier?

*Solution.* (0.80, 1), (0.82, 3) and (0.85, 6). (0.81, 4) is dominated by (0.82, 3); (0.84, 8) by (0.85, 6).

**Exercise 74.2.** An ensemble averages five models with error variance 1 and pairwise error correlation 0.6. What is the ensemble's error variance?

*Solution.* $\sigma^2(\rho+(1-\rho)/k)=0.6+0.4/5=0.68$.

**Exercise 74.3.** A delivery-time model must support a promise met 95% of the time. What loss should it be trained with, and what does squared error give instead?

*Solution.* The pinball loss with $\tau=0.95$, which yields the conditional 95th percentile. Squared error yields the conditional mean, which would be met only about half the time for symmetric distributions.

**Exercise 74.4.** A compute budget of $10^{23}$ FLOPs is available for pretraining a language model. Using $C=6ND$ and 20 tokens per parameter, what model size and data size are compute-optimal?

*Solution.* $6N\cdot20N=10^{23}$ gives $N=\sqrt{10^{23}/120}\approx2.9\times10^{10}$ parameters and $D\approx5.8\times10^{11}$ tokens.

**Exercise 74.5.** Retrieval returns 1,000 candidates; a cross-encoder costs 4 ms per candidate on one accelerator, batched 64 at a time in 12 ms per batch. How long does re-ranking all 1,000 take on one accelerator, and how many candidates fit a 30 ms budget?

*Solution.* 16 batches of 64 take $16\times12=192$ ms, too slow. In 30 ms, two batches (128 candidates) fit, so re-rank the top 128 after a cheaper pre-ranker, or parallelize across accelerators.

**Exercise 74.6.** Two models' per-example losses have standard deviations 0.4 and correlation 0.95 on a test set of 10,000 independent examples. What is the standard error of the difference in mean loss, paired and unpaired?

*Solution.* Paired: $\sqrt{(0.16+0.16-2\times0.95\times0.16)/10^4}=\sqrt{0.016/10^4}\approx0.00126$. Unpaired: $\sqrt{0.32/10^4}\approx0.00566$, 4.5 times larger.

**Exercise 74.7.** Twenty hyperparameter settings of equal true quality are compared on a validation set with standard error 0.002. What validation advantage does the winner show on average?

*Solution.* About $\sigma m_{20}$ with $m_{20}\approx1.87$, so 0.0037, entirely due to selection.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "Model Selection and Architecture Trade-Offs" contained 20 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Why Logistic Regression Is Still Important in Interviews.** Suppose the problem contains 50 stable tabular features and strict sub-millisecond latency requirements. A candidate who immediately chooses a large neural model may actually demonstrate weaker judgment than one who begins with logistic regression or trees. You should be comfortable saying: “I would start with logistic regression because the cost is negligible, it establishes whether the engineered features already separate the classes, and it provides an interpretable calibrated baseline.” Then explain what evidence would justify replacing it. That is better than treating simple models as obsolete.

**Why Two-Tower Models Are So Important.** The crucial property is separability. Item vector: $v_i=g_\phi(x_i)$ does not depend on the current user. Therefore item embeddings can be precomputed. At serving time: $u=f_\theta(x_u)$ is computed once. Then the system performs ANN search over $\lbrace v_i\rbrace _{i=1}^{N}$. Without this decomposition, retrieval across hundreds of millions or billions of items would usually be impossible under strict latency. The architectural importance of two-tower models comes from systems scalability, not merely model accuracy.

**Two-Tower Limitation: Weak Cross-Feature Interaction.** The largest modeling limitation is that user and item are encoded independently before similarity is computed. Suppose relevance depends on a complex interaction: “This specific feature in the query should match this specific phrase in the product description.” A dot product of independently generated vectors must compress all that interaction into fixed-dimensional representations. A cross-encoder can model it directly. Thus:

```math
\text{two-tower} = \text{high scalability, weaker interactions}
```

while:

```math
\text{cross-encoder} = \text{richer interactions, poor retrieval scalability}
```

This trade-off is central to search and recommendation interviews.

**Why Cascades Are Better Than One Huge Model.** Suppose the catalog contains: 500M items. A huge model might achieve excellent quality per pair but cannot score all pairs. A smaller retrieval model can reduce the space to 1000 items. The expensive model now processes only $\frac{1000}{500M} = 2\times10^{-6}$ of the catalog. That is a reduction of approximately $500,000\times$. The system obtains much of the large model's quality without paying its cost globally.

**Why Graph Models Help Fraud Detection.** Suppose five user accounts use the same device. Individually, each account looks normal. But the shared device connects them. Then the graph may reveal:

```math
\text{many accounts} \rightarrow \text{one device} \rightarrow \text{known fraud cluster}
```

A tabular transaction model may miss this. Graph representations can capture relational patterns. This is a good example of architecture being determined by data structure rather than fashion.

**GNN Challenges.** Large graphs create major systems problems. Suppose $N=1B$ nodes and tens of billions of edges. You cannot load the full graph on one GPU. Neighborhood expansion can explode. If average degree is d, a k-hop neighborhood can grow approximately like $O(d^k)$ before duplicate nodes are considered. Therefore large-scale GNN training typically requires neighborhood sampling, partitioning, distributed graph stores, or precomputed embeddings. Serving online graph features is another challenge. The system architecture can be harder than the GNN mathematics.

**Cascaded Conversion Modeling.** Suppose:

```math
P(\text{purchase}) = P(\text{click}) P(\text{purchase}\mid\text{click})
```

under an appropriate event structure. You can train separate models or heads for the components. This can exploit dense click labels while modeling deeper conversion. However, the factorization makes assumptions about the event path. If users can purchase without clicking in the observed channel, the decomposition must reflect that. Model structure should match causal event flow.

**Why Pointwise Models Still Work Well.** Even though ranking is relational, pointwise probability estimates can rank effectively if $s_i\approx P(Y_i=1\mid x_i)$. Sorting by probability yields a sensible ordering. Pointwise models are also easier to calibrate. Therefore the fact that a problem is called “ranking” does not automatically mean you must use pairwise or listwise losses. You should justify the extra complexity.

**A Difficult Interview Question: “Why Not Use the Largest Model?”.** A strong answer is that predictive quality has diminishing returns while serving cost, latency, memory, training cost, failure complexity, and iteration time increase. The optimal production model lies on a Pareto frontier. Suppose models have (Q,C) where Q is quality and C is cost. A model is dominated if another model has $Q'\geq Q$ and $C'\leq C$ with at least one strict inequality. You should choose among non-dominated solutions based on product constraints. This is a useful conceptual way to discuss model trade-offs.

**Champion-Challenger Architecture.** Production can maintain a champion model: $M_C$ and challenger: $M_N$. The challenger receives shadow traffic or a small experimental fraction. Compare online metrics. If successful: $M_N\rightarrow M_C$. This allows safe model iteration. Model selection therefore continues after initial deployment.

**Architecture Search Should Follow Bottleneck Analysis.** Suppose inference is memory-bound. Making the network slightly shallower but keeping the same parameter footprint may not help much. Quantization could. Suppose inference is compute-bound. Reducing FLOPs may matter more. Suppose network feature retrieval dominates. Changing the model does almost nothing. Before changing architecture, identify the bottleneck. This is the systems version of model optimization.

**Exact Softmax Versus Sampled Objectives.** If vocabulary is modest, exact softmax is simpler and unbiased. If $N=500M$, exact softmax per example is infeasible. Sampling becomes necessary. The model-design decision is therefore forced by output cardinality. This is another example of scale determining mathematical objective.

**Binary Classification Versus Retrieval.** Suppose you need to find 20 products among 500M. You could conceptually classify every user-item pair. But that requires 500M scores per request. Therefore the actual problem should be decomposed into retrieval and ranking. This is one of the most important reframings in system design. A formulation that is statistically valid may still be computationally impossible.

**Direct Regression Versus Distribution Modeling.** Suppose delivery time has uncertain multimodal outcomes. Predicting only mean: $E[Y\mid X]$ may hide risk. You might instead predict quantiles: $Q_{0.5}(Y\mid X), Q_{0.9}(Y\mid X)$. Or a full probability distribution. This is useful when downstream decisions depend on uncertainty. Prediction target should match how the output will be used.

**Model Selection Under Label Scarcity.** Suppose human labels cost USD 10 each. You have only 20,000. Using a huge model from scratch is unlikely to work well. Potential strategies include transfer learning, weak supervision, self-supervised pretraining, synthetic augmentation, active learning, and simpler models with strong domain features. Data budget constrains architecture.

**Model Selection Under Massive Data.** Suppose you have $10^{12}$ training examples. Then the bottleneck may become training throughput rather than overfitting. Model architecture must support highly efficient distributed training. A slightly more expressive model that requires irregular communication may be inferior to a simpler dense architecture that scales cleanly across thousands of accelerators. At frontier scale, hardware efficiency becomes part of model science.

**Data-Limited Versus Model-Limited Regime.** Suppose adding model capacity no longer improves validation performance. Perhaps data is limiting. Then collecting better data may yield more value than scaling the model. Conversely, if training and validation loss remain high and more model capacity consistently helps, the model may be limiting. Strong system design does not assume architecture is always the bottleneck.

**A Decision Framework You Should Internalize.** When choosing a model, begin by asking what data modality dominates. If the problem is small-to-medium structured tabular data, linear models and gradient boosting deserve serious consideration. If it is dominated by enormous categorical IDs, embeddings become natural. If order matters, use sequence models. If relational topology matters, consider graph models. If text, image, audio, or multimodal inputs dominate, use pretrained neural representations or foundation models. Then ask whether the candidate space is huge. If yes, the model may need a decomposable retrieval representation such as a two-tower architecture. If the candidate set is already small, richer interaction models become possible. Then ask whether latency is interactive or offline. Then ask whether score calibration, interpretability, uncertainty, or continual adaptation matters. The answer emerges from this sequence.

**A Compact Mathematical View.** You can think of increasingly expressive scoring functions as follows. Linear model: $s(x)=w^\top x$. Tree ensemble: $s(x)=\sum_m f_m(x)$. Matrix factorization: $s(u,i)=u^\top v_i$. Two-tower: $s(u,i)=f_\theta(u)^\top g_\phi(i)$. General pairwise ranker: $s(u,i)=h_\psi(u,i)$. Sequence-aware ranker: $s(u,i)=h_\psi(H_u,i)$, where $H_u=f(i_1,\ldots,i_t)$. Multimodal ranker:

```math
s(u,i) = h( H_u, E_{\text{text}}(i), E_{\text{image}}(i), x_i )
```

Each successive formulation can represent richer interactions. But computational and operational cost generally increases. That is the progression you should see mentally.

**The Single Most Important Model-Selection Interview Skill.** When the interviewer asks: “Why this model?” Do not answer with a property of the model alone. For example: “Because Transformers are good at sequences.” That is incomplete. Instead connect the property to the system: “Recent event order contains information that our aggregate features discard, so I would test a sequence model. Because the user history is only around 100 events and the ranker scores only several hundred candidates, a relatively small Transformer is computationally feasible within the ranking stage. I would keep the two-tower retrieval stage because the sequence-aware cross-interaction model cannot search the full 500-million-item catalog efficiently.” Now you have explained the data, model, scale, and placement simultaneously. That is the level expected in strong ML system design.

## Fundamentals and follow-up

### Model cost under constraints

**Fundamentals.** A linear model scores 0.83 and a larger model scores 0.84. Their evaluation uses the same fixed metric. What is the absolute score gain?

**Follow-up.** A larger model satisfies the average latency budget but violates the 99th-percentile budget. Propose a selective routing design and an experiment.

### Worked solutions

**Fundamentals.** The larger model gains 0.01 score units. To choose between them, measure whether the gain is reliable and valuable given the serving constraints.

**Follow-up.** Score every request with the smaller model, then route ambiguous requests to the larger model when there is time and capacity. Tune the routing threshold using held-out data and replay realistic bursts. Compare against both single-model baselines on quality, tail latency, route rate and per-slice outcomes.

## Further reading

Léo Grinsztajn, Edouard Oyallon and Gaël Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?" (NeurIPS 2022 Datasets and Benchmarks). Maxim Naumov et al., "Deep learning recommendation model for personalization and recommendation systems" (2019), introduces DLRM. Jiaqi Ma et al., "Modeling task relationships in multi-task learning with multi-gate mixture-of-experts" (KDD 2018), and Hongyan Tang et al., "Progressive layered extraction" (RecSys 2020), address negative transfer. Omar Khattab and Matei Zaharia, "ColBERT" (SIGIR 2020), introduces late interaction. Geoffrey Hinton, Oriol Vinyals and Jeff Dean, "Distilling the knowledge in a neural network" (2015). Jordan Hoffmann et al., "Training compute-optimal large language models" (2022). Alex Kendall, Yarin Gal and Roberto Cipolla, "Multi-task learning using uncertainty to weigh losses" (CVPR 2018). Patrick Lewis et al., "Retrieval-augmented generation for knowledge-intensive NLP tasks" (NeurIPS 2020). Chapters 9, 11, 20, 45 and 54 develop the models, metrics and compression methods compared here. For the theory added in this edition: Elizabeth DeLong, David DeLong and Daniel Clarke-Pearson (Biometrics, 1988) on paired AUC comparison; Lingjiao Chen, Matei Zaharia and James Zou, "FrugalGPT" ([arXiv:2305.05176](https://arxiv.org/abs/2305.05176)); and Isaac Ong et al., "RouteLLM" ([arXiv:2406.18665](https://arxiv.org/abs/2406.18665)), the last two read at the level of their abstracts; the asymptotic excess-loss result is standard large-sample theory (Chapter 4).

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D04: CMU 10-414/714 Deep Learning Systems: Algorithms and Implementation, Fall 2026 slides](source:D04); [D05: MIT 6.5940 TinyML and Efficient Deep Learning Computing, Fall 2024 slides](source:D05).
