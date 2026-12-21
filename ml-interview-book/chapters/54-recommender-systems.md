# Recommender systems

A listener plays one track all the way through and skips another. We know the platform showed both tracks, but the absence of a play on a third track may only mean the listener never saw it. Recommenders have to learn from this uneven record while still finding suitable items in a large collection. We will start with explicit ratings, where the model's target is clear, and then examine the assumptions needed when the system learns from exposure, clicks, and other indirect feedback.

## Collaborative filtering

### Explicit matrix factorization

Let $r_{ui}$ be the rating given by user $u$ to item $i$, observed for pairs in a set $\Omega$. A model with $k$ latent features predicts

```math
\hat r_{ui}=\mu+b_u+c_i+p_u^\top q_i.
```

The reference level $\mu$ is a global mean. The scalar offsets $b_u$ and $c_i$ account for users who generally rate high or low and items that are generally rated high or low. The columns $p_u,q_i\in\mathbb R^k$ describe user and item features that the model learns from the ratings. Their dot product lets the same item receive different predictions from different users.

One training objective is

```math
\sum_{(u,i)\in\Omega}(r_{ui}-\hat r_{ui})^2
 +\lambda\left[
   \sum_u(\|p_u\|^2+b_u^2)+\sum_i(\|q_i\|^2+c_i^2)
 \right].
```

The regularizer here charges each learned user and item once, independently of how many ratings it has. Variants weighting it by the number of ratings are different objectives. Unobserved ratings add no squared-error term. Treating them as zeros would train the model to predict zero even for pairs for which it has no rating.

To see an alternating least-squares update, fix the item factors and all offsets. For a single user, stack the rows $q_i^\top$ for the items they rated into $Q_u$ and collect the corresponding residual ratings $r_{ui}-\mu-b_u-c_i$ into a column $y_u$. The objective involving $p_u$ is $\Vert Q_up_u-y_u\Vert^2+\lambda\Vert p_u\Vert^2$. Expanding and differentiating gives $2Q_u^\top(Q_up_u-y_u)+2\lambda p_u$. Setting it to zero yields

```math
(Q_u^\top Q_u+\lambda I)p_u=Q_u^\top y_u.
```

For $\lambda>0$, the coefficient matrix is positive definite because the quadratic form on any $v\ne0$ is $\Vert Q_uv\Vert^2+\lambda\Vert v\Vert^2>0$. Therefore the equation has a unique solution, which you can compute with a linear solver. All user factors can be updated independently with the item factors fixed. Swapping the roles gives item-factor updates. Each exact block update can only lower or keep the objective. The joint problem is nonconvex because of $p_u^\top q_i$, so this argument does not guarantee a globally optimal factorization.

**Quick exercise.** With one latent coordinate, item factors 1 and 2, residual ratings 3 and 1, and $\lambda=1$, find the user factor.

**Solution.** The coefficient is $1^2+2^2+1=6$. The right-hand side is $1\cdot3+2\cdot1=5$. The updated user factor is $5/6$. A user with no observed ratings would have a zero factor under this objective, since only its regularizer remains.

### Implicit feedback

Most real signals are implicit: clicks, views, purchases, and watch time. Here missing does not mean negative. A missing entry may mean the user disliked the item or never saw it. **Weighted matrix factorization** (Hu, Koren, and Volinsky, 2008) treats every pair as a binary preference $p_{ui}=\mathbb{1}[r_{ui}>0]$ with confidence $c_{ui}=1+\alpha r_{ui}$ and minimizes $\sum_{u,i}c_{ui}(p_{ui}-x_u^\top y_i)^2+\lambda(\cdots)$ over all pairs. ALS stays efficient despite the dense sum, because $Y^\top C_uY=Y^\top Y+Y^\top(C_u-I)Y$, and only the second term involves the user's few nonzero entries.

**Bayesian personalized ranking.** Turn an interaction into an ordering example: for a user $u$, choose an observed item $i$ and an unobserved item $j$. If their scores are $s_i,s_j$, model the probability of the sampled order $i\succ j$ as $\sigma(s_i-s_j)$, where $\sigma$ is the logistic sigmoid. Its negative log-likelihood is

```math
-\log \sigma(s_i-s_j)=\log(1+e^{s_j-s_i}).
```

A zero-mean Gaussian prior over the latent factors adds a squared-norm penalty to this loss, yielding the regularized Bayesian personalized ranking (BPR) objective. With a fixed set of score parameters, the derivative with respect to the margin $\Delta=s_i-s_j$ is $-\sigma(-\Delta)$. If $s_i=0.2$ and $s_j=0.8$, the gradient with respect to $\Delta$ is about $-0.646$. An update increases the score gap in favor of $i$. If the scores differ by $+3$, the gradient magnitude is only about 0.047. Compute the loss with a stable softplus. [Rendle et al., 2009](https://proceedings.mlr.press/r7/rendle09a.html).

The sampled order is supervision derived from exposure and behavior. An unobserved item may be a good recommendation. A uniform proposal over unobserved items yields a smooth surrogate for pairwise ordering in that set, closely related to per-user AUC. A hard-negative proposal spends more updates around the current decision boundary and weights a different set of pairs. If a batch contains another known positive for the same context, the sampler needs an explicit rule for it.

**Neighbourhood methods** (item–item collaborative filtering with cosine similarity over co-occurrence) remain strong, interpretable baselines. Linear autoencoders such as EASE ($\hat X=XB$ with a closed-form $B$ constrained to a zero diagonal) are competitive with deep models on many benchmarks. Rendle et al. (2020) also showed that well-tuned dot-product MF beats an MLP-based "neural collaborative filtering" scorer, because MLPs approximate dot products poorly.

## Two-tower retrieval

A large catalogue (millions to billions of items) cannot be scored with an expensive model per request. **Two-tower** (dual-encoder) models encode the user and context into $u=f(\text{user},\text{context})$ and each item into $v=g(\text{item})$, and score by $s=u^\top v$. Item embeddings are precomputed and indexed for approximate nearest-neighbour search (Chapter 34), which returns the top hundreds of candidates in milliseconds. Towers take rich features: IDs, histories, text, and images.

### Train on a sampled candidate list

Normalizing scores over the entire catalogue is often too expensive. Instead, put one logged positive and several sampled negatives into a list. Call the distribution of logged positives for this query $p$, and the negative proposal $Q$. An item that is common as a negative gives less evidence that its slot is the logged positive. In the independent-draw experiment, subtracting $\log Q(i)$ from the training logit can let the underlying score represent $\log p(i)$ up to a shared constant. That training correction depends on how the list was formed. It does not repair how the logging policy selected what the user saw. [Yi et al., 2019](https://research.google/pubs/sampling-bias-corrected-neural-modeling-for-large-corpus-item-recommendations/).

### Handle repeated items in the batch

In-batch training uses other rows' positive items as candidates. If two rows contain the same item, each sees an additional slot containing its own positive item. For an item-only tower, those slots have the same item score. With exponentiated scores $(3,3,2)$ for $(A,A,B)$, a single-slot label on the first $A$ gives probability $3/8$. Marking both $A$ slots as positive and summing their mass gives $6/8$. Dropping the duplicate entirely gives $3/(3+2)=3/5$. These can all be valid objectives for different candidate experiments. If serving returns unique items, decide whether training should operate over unique items or over sampled slots with multiplicity. Mask or group by an item identifier, not by whether embeddings happen to be equal.

Other known positives can also appear in a batch under different identifiers. Whether they are positives for a given row depends on that row's context, target and observation window. For instance, listening to two tracks in the same session may justify a multi-positive target for that session, while a task that predicts the next track assigns a specific timestamp and label. In distributed training, apply the rule to the entire gathered batch and account for how workers selected their examples when estimating $Q$.

**Limits.** A single dot product cannot express all interactions between user and item features, because features interact only through the final inner product. Multiple retrieval sources (collaborative embeddings, content similarity, social graph, trending items, and recently viewed items) are therefore merged into the candidate set, and a more expressive ranker follows.

## The ranking cascade

A production system is a funnel. **Candidate generation** takes millions of items to thousands through several retrievers. **Pre-ranking** takes thousands to hundreds with a light model. **Ranking** takes hundreds to tens with a heavy model and many features. **Re-ranking** then applies business logic, diversity, freshness, deduplication, and policy constraints. Each stage is trained on a different distribution (what the previous stage passes), and the stages must be consistent. The ranker can only reorder the items it receives, so retrieval recall limits the recall available to the rest of the cascade.

**Worked example.** Suppose 30 eligible held-out positives are evaluated across requests. The retriever returns 24 of them and the final slate contains 18. Retrieval recall is $24/30=0.80$. Conditional on a retrieved positive, final retention is $18/24=0.75$. Final recall is their product, 0.60, because every final positive is also an earlier positive. A ranker-only improvement can recover at most six more positives on these requests. Fixing retrieval eligibility or coverage addresses the other six. This decomposition requires tracking the same positive IDs through every stage. An average of per-request ratios can differ from a ratio of pooled counts.

**Ranking models** predict engagement probabilities, often several at once (click, like, share, long watch, or skip), and combine them in a value function such as $\sum_kw_k\hat p_k$. Multi-task architectures share bottom layers with task-specific heads or gates (MMoE and PLE). Feature interactions are the core modelling problem. Logistic regression with hand-crafted crosses, factorization machines (all pairwise interactions with factorized weights, computed in $O(kn)$ using $\sum_{i< j}\langle v_i,v_j\rangle x_ix_j=\frac12\big[\Vert\sum_iv_ix_i\Vert^2-\sum_i\Vert v_ix_i\Vert^2\big]$), Wide & Deep (a memorizing linear part plus a generalizing deep part), DCN (explicit cross layers $x_{l+1}=x_0\odot(W_lx_l+b_l)+x_l$), and DLRM (pairwise dot products of embeddings fed to an MLP) are the main families. **Embedding tables** for sparse IDs (users, items, and categorical features) dominate model size, reaching terabytes. They are sharded across devices (model parallelism for tables, data parallelism for the MLP), use the hashing trick or compositional embeddings to bound vocabulary, and are trained with sparse optimizers (row-wise Adagrad). Feature freshness matters: real-time counters and recent history often contribute more than architecture.

**Sequential and generative recommenders.** A user's interaction history is a sequence, and recent items matter more. GRU4Rec models sessions with RNNs. SASRec and BERT4Rec apply causal or masked self-attention to item sequences (Chapter 16). **Generative retrieval** assigns each item a short code of discrete tokens ("semantic IDs", from residual quantization of content embeddings, as in Chapter 52's codecs) and trains a sequence model to generate the next item's code (TIGER), so that similar items share prefixes. Hierarchical sequential transducers (HSTU) frame ranking and retrieval as generative sequence modelling over very long histories and showed scaling-law-like gains with compute in production (Zhai et al., 2024).

## Learning to rank

**Pointwise** losses (regression or classification per item) ignore that only relative order within a list matters. **Pairwise** RankNet (Burges et al., 2005) models $P(i\succ j)=\sigma(s_i-s_j)$ and minimizes cross-entropy over pairs with known preferences, whose gradient with respect to $s_i$ is $\lambda_{ij}=-\sigma(-(s_i-s_j))$ for $i\succ j$. **LambdaRank** observed that one can define the gradients directly. Multiplying each pair's RankNet gradient by $`|\Delta\mathrm{NDCG}_{ij}|`$, the change in NDCG from swapping $i$ and $j$, focuses learning on pairs that matter at the top of the list, and empirically it optimizes NDCG (LambdaMART uses these as gradient-boosting targets, and it long dominated web search ranking). **Listwise** losses (ListNet's softmax cross-entropy between score and label distributions, or ApproxNDCG) operate on whole lists. For engagement prediction feeding a value function, calibrated pointwise probabilities are needed, because downstream logic, auctions in advertising, and multi-objective combination rely on them, so pointwise models with calibration remain common (Chapter 11).

## Bias, feedback, and exploration

### Position bias and counterfactual learning

Clicks depend on both relevance and exposure: users click top-ranked items more regardless of quality. Under the **examination hypothesis**, $P(\text{click}\mid i,\text{position }k)=P(\text{examined}\mid k)\cdot P(\text{relevant}\mid i)=\theta_k\gamma_i$. Training naively on clicks learns $\theta_k\gamma_i$, which confounds relevance with past ranking, and the model then reinforces whatever was ranked highly before. Remedies follow. **Inverse propensity weighting** of clicks by $1/\theta_k$ gives an unbiased estimate of relevance-based objectives (Joachims et al., 2017), with $\theta_k$ estimated from randomized interventions (swapping results between positions) or from natural variation across rankers (intervention harvesting). **Position as a feature** during training is set to a fixed value at serving time, or modelled in a separate shallow tower whose output is dropped at serving. Click models (cascade and dependent click models) describe examination more richly. The same logic applies to off-policy evaluation of a new recommender from logs (Chapter 31): IPS and doubly robust estimators reweight logged rewards by the ratio of new to logging propensities, which requires logging the propensities, that is, a stochastic logging policy.

### Feedback loops and exploration

A recommender trained on data that it generated sees only outcomes for what it chose to show. Items it never shows cannot prove their worth, and its estimates for shown items are biased by selection. This produces popularity bias (the rich get richer) and filter bubbles, which can narrow what users see. Exploration addresses this: epsilon-greedy or Thompson sampling over candidates, contextual bandits with uncertainty bonuses (Chapter 31), dedicated exploration traffic, and boosting new items. The cost is short-term engagement. The benefit is long-term learning and fairness to new items and creators.

**Cold start.** New users have no history: use onboarding preferences, context (location, device, and referrer), popular and diverse items, and fast adaptation from the first interactions. New items have no interactions: use content features (text, image, and audio encoders) in the item tower so that embeddings exist from day one, and give them exploration exposure.

**Long-term objectives.** Optimizing immediate clicks can reward clickbait and reduce long-term satisfaction and retention. Systems add explicit satisfaction signals (surveys, "not interested", and long dwell), model delayed outcomes (return visits), use reinforcement learning formulations over sessions (with off-policy corrections, as in YouTube's REINFORCE recommender; Chen et al., 2019), and constrain for quality and integrity. Aligning proxy metrics with real value is the hardest problem here (Goodhart's law).

## Evaluation

Offline metrics include Recall@$`k`$ and HitRate@$`k`$ (whether held-out positives appear in the top $k$), NDCG@$`k`$ and MAP for graded or positional relevance (Chapter 11), MRR, AUC per user, and, beyond accuracy, catalogue coverage, diversity (intra-list dissimilarity), novelty, serendipity, and calibration (whether the recommendations reflect the proportions of a user's interests). Several practices matter. **Temporal splits**, which hold out each user's latest interactions or a later time period, prevent training on the future, unlike random splits. **Full ranking** should be used instead of sampled metrics. Ranking the positive among 100 sampled negatives is common, but Krichene and Rendle (2020) showed that sampled metrics can reverse the order of models compared with full-catalogue metrics. The laboratory demonstrates such an inconsistency. **Leakage** through features built from post-interaction data must be avoided.

Offline–online gaps are endemic, because offline data come from the old policy (exposure bias), and metrics such as NDCG need not track business outcomes. Online A/B tests (Chapter 4) on engagement, retention, and satisfaction are the final arbiter. Network effects (in marketplaces or social systems, treatment of some users affects others) and novelty effects (users react to change itself) complicate them. Interleaving experiments, which merge two rankers' results in one list and credit clicks to each, detect ranking differences with far less traffic.

## System design sketch

**Problem.** Design a feed for 100 million daily users and 50 million items, with p99 latency under 200 ms.

**Design.** Offline, the system trains two-tower retrieval models daily on logged interactions with logQ-corrected sampled softmax, exports item embeddings to an ANN index (sharded, refreshed hourly for new items with content-tower embeddings), and trains a multi-task ranker on the last weeks of impressions with labels joined after the conversion windows close. Online, a request fetches user features from a feature store (long-term profile, real-time counters, and the recent sequence), computes the user embedding, queries several retrievers in parallel (about 1,000 candidates in total), runs a light pre-ranker (down to 300), runs the heavy ranker on GPUs (batching the 300 candidates per request), combines task predictions into a value score, applies re-ranking for diversity, freshness, policy, and creator fairness, and logs impressions with propensities and features as served. Logging features as served avoids training–serving skew, because recomputing features offline from different code paths yields different values. A share of traffic is reserved for exploration. The capacity estimate is 100 million users times 20 sessions per day, about 23,000 requests per second on average and several times that at peak. Each request makes about 300 ranker inferences, so about 7 million model evaluations per second at the average rate, which determines the GPU fleet size. The embedding table of 50 million items with 128 dimensions in FP16 is 12.8 GB per index replica. Monitoring covers feature distributions, prediction calibration by segment, coverage and diversity, and guardrail metrics.

### Meet a tighter feed deadline

Suppose the interviewer keeps the 100 million users and 50 million items but gives you 100 ms end to end. With 128 BF16 coordinates at two bytes each, the raw vectors take $50{,}000{,}000\times128\times2=12.8$ decimal GB per full index copy. That total leaves room to budget separately for item IDs, index metadata, replicas and the period when old and new copies coexist. Sharding spreads the bytes across machines. Replication multiplies them.

One provisional budget is 15 ms for feature fetch and the user tower, 25 ms for parallel candidate retrieval, 15 ms for pre-ranking, 30 ms for the heavy ranker and 15 ms for queueing, re-ranking and the response. The sum is 100 ms. These are engineering budgets. Measure the p99 of the full request under peak load, including the slowest shard it waits for. With 20 sessions per daily user and one feed request per session, the average is about $2\text{ billion}/86{,}400\approx23{,}148$ requests per second. Ranking 300 items per request at that average requires about 6.94 million item scores per second. Session activity, peak traffic and measurements of a real batch determine fleet size.

A new item can be relevant yet absent from a stale index. If the combined retrievers return 80 of 100 held-out relevant items, the ranker cannot recover any of those 20 missing items on those requests. Where appropriate, add a freshness source or a content index with more frequent updates, then measure candidate recall for new items separately. Apply eligibility filters before serving them. For the pre-ranker, a heap of size $k$ can maintain the highest $k$ scores seen so far by comparing a new candidate with the lowest score in the heap. Each replacement takes $O(\log k)$. Include a stable secondary key so equal scores yield reproducible selections.

## Mechanisms in depth: what the training objective actually learns

Recommender-system interviews quickly move from architecture boxes to questions about the data: what a model trained on in-batch negatives converges to, how click propensities are measured, why two offline metrics disagree, and how much a design costs. This section derives those answers on examples small enough to compute exactly.

### What in-batch sampled softmax converges to, and why logQ fixes it

Fix a user context $u$ with true next-item distribution $p(i\mid u)$, and suppose negatives are drawn from a proposal $Q(i)$, which for in-batch negatives is the item's frequency in the training stream. In the limit of many negatives, the expected sampled-softmax loss for scores $s_i$ behaves like

```math
\mathcal L(s)=-\sum_ip(i\mid u)s_i+\log\sum_jQ(j)e^{s_j},
```

because the normalizing sum over sampled negatives estimates $\sum_jQ(j)e^{s_j}$ up to a constant factor. (The theory part below shows that the conclusion holds for any number of negatives, not only in this limit.) Setting the gradient to zero gives $p(i\mid u)=Q(i)e^{s_i}/\sum_jQ(j)e^{s_j}$, hence

```math
e^{s_i}\propto\frac{p(i\mid u)}{Q(i)}.
```

When $Q$ equals the corpus item marginal, the uncorrected score measures a log probability ratio against that marginal. Two items both chosen in proportion to their general frequencies receive the same score for that context. Dividing by a larger $Q(i)$ reduces the score of a frequent item relative to a less frequent item with the same $p(i\mid u)$. With the logQ correction, the training logits are $s_i-\log Q(i)$, and the same calculation gives $Q(i)e^{s_i-\log Q(i)}=e^{s_i}\propto p(i\mid u)$: the serving score $s_i$ is now the log-probability up to a user-dependent constant, which is what retrieval needs.

A three-item example makes the size concrete. Let $p(\cdot\mid u)=(0.5,0.3,0.2)$ and $Q=(0.7,0.2,0.1)$. Uncorrected scores are proportional to $p/Q=(0.71,1.5,2.0)$, so the model ranks the user's *least* likely item first and the most likely last. Corrected scores are proportional to $(0.5,0.3,0.2)$ and give the right order. The size and direction of changes to any particular ranking depend on the proposal and on the conditional positive distribution learned by the model. The correction must use the actual negative sampling probabilities, including any mixture of in-batch and uniform negatives. If training subtracts $\log \hat Q(i)$ but samples from $Q(i)$, then $e^{s_i-\log\hat Q(i)}\propto p(i\mid u)/Q(i)$. Multiplying by $\hat Q(i)$ gives $e^{s_i}\propto p(i\mid u)\hat Q(i)/Q(i)$. If a stale estimate understates the proposal for a trending item, its serving score is pushed down relative to the correctly adjusted value.

### Weighted ALS cost and why the trick matters

In implicit ALS, solving for user $u$ requires $(Y^\top C_uY+\lambda I)x_u=Y^\top C_up_u$. Forming $Y^\top C_uY$ naively costs $O(nk^2)$ for $n$ items and $k$ factors. Precomputing $Y^\top Y$ once per sweep, $O(nk^2)$ in total, and adding the correction $Y^\top(C_u-I)Y$ over the user's $n_u$ nonzero items reduces the per-user cost to $O(n_uk^2+k^3)$. With $n=10^7$ items, $k=128$, and a user with $n_u=200$ interactions, the naive formation would take about $1.6\times10^{11}$ multiply-adds per user, while the trick takes about $3.3\times10^6$ plus a $128\times128$ solve. The whole sweep then costs time proportional to the number of observed interactions times $k^2$, plus $k^3$ per user and item, which is why implicit ALS scales to large catalogues without sampling negatives at all.

### The factorization-machine identity

The pairwise-interaction term of a factorization machine is computed in linear time by

```math
\sum_{i< j}\langle v_i,v_j\rangle x_ix_j=\frac12\Big[\Big\Vert\sum_iv_ix_i\Big\Vert^2-\sum_i\Vert v_ix_i\Vert^2\Big].
```

The square of the sum contains every ordered pair $(i,j)$, including $i=j$; subtracting the diagonal and halving leaves each unordered pair once. The identity is the same algebra as the variance formula $\mathbb E[X^2]-(\mathbb EX)^2$ and is why FM layers in DeepFM-style models cost $O(nk)$ rather than $O(n^2k)$. It also shows the limitation: every interaction is a single inner product of fixed vectors, so an FM cannot represent an interaction that depends on a third feature without explicit higher-order terms.

### Estimating position propensities from swaps

Under the examination hypothesis, $P(\text{click}\mid i,k)=\theta_k\gamma_i$. Training a relevance model with clicks weighted by $1/\theta_k$ is unbiased: for an item shown at position $k$,

```math
\mathbb E\Big[\frac{\text{click}}{\theta_k}\Big]=\frac{\theta_k\gamma_i}{\theta_k}=\gamma_i.
```

The propensities must be measured. A swap intervention randomly exchanges the items at positions 1 and $k$ for a small fraction of traffic. Because the *same* items appear at both positions across the two arms, relevance cancels in the click-rate ratio:

```math
\frac{\mathrm{CTR}(\text{position }k)}{\mathrm{CTR}(\text{position }1)}=\frac{\theta_k\bar\gamma}{\theta_1\bar\gamma}=\frac{\theta_k}{\theta_1}.
```

With true propensities $(1,0.5,0.25)$ and swapped items of average relevance $0.2$, the expected click rates at positions 1 and 3 are $0.2$ and $0.05$, and the ratio recovers $\theta_3/\theta_1=0.25$. Swaps cost engagement, since good items are moved down, so intervention harvesting reuses natural variation in positions across past ranker versions instead. Two caveats are frequently tested. The weights $1/\theta_k$ are large for low positions, so clicks far down the list dominate the variance; clipping at a maximum weight trades bias for variance. And the examination hypothesis is itself a model: if users examine positions differently depending on what is shown above (cascade behaviour), a single $\theta_k$ per position is misspecified and the correction is approximate.

### Why sampled metrics can reverse a comparison

Suppose the full catalogue has $N=10{,}000$ eligible items and there is one held-out positive at rank $r$, where rank 1 is best. Among the $N-1$ other items, $r-1$ outrank the positive. Draw $m=100$ distinct items uniformly without replacement. The number $J$ that outrank the positive has a hypergeometric distribution:

```math
\Pr(J=j)=\frac{\binom{r-1}{j}\binom{N-r}{m-j}}{\binom{N-1}{m}}.
```

The first factor chooses the better-ranked items and the second chooses the rest. The sampled rank is $J+1$. If sampling instead uses independent draws with replacement and every slot is retained, $J$ has a binomial distribution with success probability $(r-1)/(N-1)$. Both rules give $\mathbb E[J]=m(r-1)/(N-1)$, but their tails are generally different.

Consider two models scored by full-catalogue hit rate at 10 and by hit rate at 10 in the sampled list:

| Model | Full-catalogue ranks of positives | Full | Sampled |
|---|---|---:|---:|
| A | rank 1 for half the requests, rank 5,000 for the others | 0.50 | about 0.50 |
| B | rank 50 for every request | 0.00 | about 1.00 |

For B, $\mathbb E[J]=100\cdot49/9999\approx0.49$, so almost every sampled list puts the positive in the top ten. For A on the rank-5,000 requests, the expected number of better sampled items is about 50, so those rarely count as hits. The sampled metric prefers B, although A gets half the positives into the actual top ten. Report the full eligible-catalogue metric for the retriever when feasible. For a ranker, scoring on the serving candidate set answers a different question: how well that ranker orders candidates it is actually given. [Krichene and Rendle, 2020](https://research.google/pubs/on-sampled-metrics-for-item-recommendation/).

### Calibration in the value function

A value function such as $\sum_kw_k\hat p_k$ combines task probabilities with different business weights. Doubling a share probability can change the overall rank even when the share head still orders items identically. AUC would miss that change because it depends on order. Compare head calibration by segment and check how score changes affect the combined ranking.

When training keeps all positives and a random fraction $\rho$ of negatives, a population positive rate $p$ becomes $\hat p=p/(p+\rho(1-p))$ in the sampled set. Divide positive by negative probability to see that sampled odds equal population odds divided by $\rho$. Solving gives

```math
p=\frac{\rho\hat p}{\rho\hat p+(1-\hat p)}.
```

For $\rho=0.1$, a sampled probability of 0.5 corresponds to a population probability of $1/11\approx0.091$. This correction assumes the retention rates that apply to the scored context are known. If difficulty or metadata changes which negatives are kept, one global rate need not restore calibration.

### A worked investigation: offline gain, online loss

A new ranker improves offline NDCG by 3 percent on logged impressions, but the online A/B test shows a 1 percent drop in long-term engagement. The interviewer asks what could explain it and how to tell the explanations apart.

The logged data contain only items the old system chose to show, so the offline metric rewards agreement with the old policy's exposure; a model that ranks unexposed but good items highly gets no credit for them. Comparing offline gains on a randomized-exposure slice, if one exists, tests this. The offline label may be a proxy, clicks, that the new model exploits by promoting clickbait; checking whether the gain comes from short-dwell clicks and whether "not interested" feedback rose distinguishes proxy gaming. Training-serving skew can make online inputs differ from logged ones: comparing feature distributions and predicted click rates between offline replay and online serving for identical requests detects it. Finally, the new ranker might change the candidate mix downstream, for example by reducing diversity, which affects session length rather than per-impression clicks; slicing online metrics by session depth and measuring intra-list diversity reveals that mechanism.

The answer should propose a decision: keep the model out of full deployment, add the guardrail metric that would have caught the regression offline (for example a satisfaction or dwell-weighted label), and rerun with exposure logging and propensities so that later offline evaluations can use off-policy estimators.

### Executable recommender checks

```python
# Recommender derivation checks: logQ optimum, FM identity, swap propensities, sampled metrics.
def recommender_derivation_checks():
    import numpy as np
    from scipy.optimize import minimize
    from scipy.stats import hypergeom
    p, Q = np.array([.5, .3, .2]), np.array([.7, .2, .1])
    loss = lambda s, corr: -(p @ s) + np.log((Q * np.exp(s - (np.log(Q) if corr else 0))).sum())
    for corr, expected in [(False, p / Q), (True, p)]:
        s = minimize(lambda s: loss(s, corr), np.zeros(3), method='BFGS').x
        learned = np.exp(s - s.max())
        assert np.allclose(learned / learned.sum(), expected / expected.sum(), atol=1e-5)
    assert np.argmax(p / Q) == 2 and np.argmax(p) == 0           # uncorrected ranking is inverted
    rng = np.random.default_rng(0)
    V, x = rng.normal(size=(6, 4)), rng.normal(size=6)
    brute = sum(V[i] @ V[j] * x[i] * x[j] for i in range(6) for j in range(i + 1, 6))
    fast = 0.5 * (np.sum((V * x[:, None]).sum(0)**2) - np.sum((V * x[:, None])**2))
    assert np.isclose(brute, fast)
    theta, gamma = np.array([1., .5, .25]), .2
    assert np.isclose((theta[2] * gamma) / (theta[0] * gamma), .25)
    N, m = 10000, 100
    sampled_hit = lambda r: hypergeom.cdf(9, N - 1, r - 1, m)  # at most 9 negatives above
    hr_a = .5 * sampled_hit(1) + .5 * sampled_hit(5000); hr_b = sampled_hit(50)
    assert hr_b > .99 and abs(hr_a - .5) < 1e-6
    # In a six-item catalogue, two of five negatives rank above rank 3.
    # Of the ten pairs of negatives, only one has both better-ranked items.
    np.testing.assert_allclose(hypergeom.cdf(1, 5, 2, 2), 9/10)

    mass = np.array([3., 3., 2.])
    np.testing.assert_allclose(
        [mass[0]/mass.sum(), mass[:2].sum()/mass.sum(), mass[0]/mass[[0, 2]].sum()],
        [3/8, 6/8, 3/5],
    )
    assert np.isclose((24/30) * (18/24), 18/30)

    target = np.array([.75, .25])
    q_true = np.array([.2, .8])
    q_wrong = np.array([.9, .4])
    logging = np.array([.95, .05])
    incorrect_logging = np.array([.4, .6])

    def expected_dr(reward_model, estimated_logging):
        return target @ reward_model + (logging * target / estimated_logging) @ (q_true - reward_model)

    np.testing.assert_allclose(expected_dr(q_wrong, logging), target @ q_true)
    np.testing.assert_allclose(expected_dr(q_true, incorrect_logging), target @ q_true)
    supported = target[0] * q_true[0]
    np.testing.assert_allclose([supported, supported + target[1]], [.15, .40])
    rho, phat = .1, .5
    assert np.isclose(phat / (phat + (1 - phat) / rho), 1 / 11)
    print('Recommenders: sampled HR@10 A, B', hr_a, hr_b, 'FM identity error', abs(brute - fast))
recommender_derivation_checks()
```

The optimizer recovers the stated population optima. The hypergeometric calculation reproduces the hit-rate reversal, and a small case checks the count independently. The value checks compare the expected doubly robust estimate with the known value under each correct nuisance component.

## Theory in depth: what can be learned from feedback data

The sections above describe what recommender systems do. Expert interviews then ask what the data permit: when a sparse matrix of preferences can be recovered at all, what a loss computed on observed interactions estimates when observation itself depends on preference, whether a sampled softmax is consistent, what a conversion model trained on clicked impressions predicts for impressions nobody clicked, how a new policy can be evaluated from logs of an old one, why a greedy system stops learning, and what the generative recommenders of 2023–2025 change. Each section below derives the answer and tests it in a CPU laboratory with its own random generator; together the laboratories run in about 20 seconds.

### When can a rating matrix be completed?

Let $M\in\mathbb R^{n_1\times n_2}$ have rank $r$, and suppose each entry is observed independently with probability $p$, on the index set $\Omega$. Write $P_\Omega(M)$ for the matrix that keeps observed entries and sets the others to zero.

**Counting.** A rank-$`r`$ matrix is $UV^\top$ with $U\in\mathbb R^{n_1\times r}$ and $V\in\mathbb R^{n_2\times r}$, but $(UA,VA^{-\top})$ gives the same product for any invertible $r\times r$ matrix $A$, so the set of rank-$`r`$ matrices has dimension $r(n_1+n_2)-r^2=r(n_1+n_2-r)$. No method can recover $M$ from fewer observations than that. A second necessary condition comes from coverage: a user with no observed rating cannot be recovered, and when entries are sampled uniformly at random, every row and column is observed only once the expected number of observations reaches the coupon-collector level of order $n\log n$. A third condition concerns the matrix itself. The rank-one matrix $e_1e_1^\top$ is zero except in one entry, and no algorithm can recover it unless that entry happens to be observed. **Incoherence** excludes such matrices: with $M=U\Sigma V^\top$ the compact SVD, the coherence $\mu(U)=\frac{n_1}{r}\max_i\lVert U^\top e_i\rVert^2$ lies between 1 (energy spread evenly over rows) and $n_1/r$ (concentrated on a few rows), and similarly for $V$.

**The theorem.** Candès and Recht (2009) proved that if $M$ is incoherent and the number of observations is of order $\mu\thinspace r\thinspace n\log^cn$ (for $n=\max(n_1,n_2)$ and a small power $c$; the original exponent of $n$ was $1.2$, and later work by Candès and Tao, Gross and Recht brought it to $rn$ times a polylogarithm), then the solution of the convex programme

```math
\min_X\ \lVert X\rVert_\ast\quad\text{subject to}\quad X_{ij}=M_{ij}\ \text{for}\ (i,j)\in\Omega
```

equals $M$ with high probability. The nuclear norm $\lVert X\rVert_\ast=\sum_k\sigma_k(X)$ is the convex envelope of the rank on the unit spectral-norm ball (Fazel, 2002), which is why it replaces the intractable rank constraint. The theorem does not cover data missing not at random (next section), and with noise it gives error bounds proportional to the noise level rather than exact recovery.

**Regularised factorisation is nuclear-norm regularisation.** For any $X$ of rank at most $k$, $\min_{PQ^\top=X}\tfrac12(\lVert P\rVert_F^2+\lVert Q\rVert_F^2)=\lVert X\rVert_\ast$, attained by the balanced factors $P=U\Sigma^{1/2}$, $Q=V\Sigma^{1/2}$; the inequality $\lVert X\rVert_\ast=\mathrm{tr}(U^\top PQ^\top V)\le\lVert P\rVert_F\lVert Q\rVert_F\le\tfrac12(\lVert P\rVert_F^2+\lVert Q\rVert_F^2)$ (Cauchy–Schwarz, then the arithmetic–geometric mean) gives the other direction. The ALS objective $\lVert P_\Omega(M-PQ^\top)\rVert_F^2+\lambda(\lVert P\rVert_F^2+\lVert Q\rVert_F^2)$ therefore has the same minimisers as $\lVert P_\Omega(M-X)\rVert_F^2+2\lambda\lVert X\rVert_\ast$ over matrices of rank at most $k$. With every entry observed, the solution soft-thresholds the singular values, $\sigma_k\mapsto(\sigma_k-\lambda)^+$: the regulariser shrinks every retained direction by $\lambda$ and deletes the directions weaker than $\lambda$.

**The saddle at zero.** The origin is a stationary point of the factorised objective for every $\lambda$, because each term of the gradient contains a factor $P$ or $Q$. Near it, the ALS update for a user is $p_u=(Q_u^\top Q_u+\lambda I)^{-1}Q_u^\top r_u\approx Q_u^\top r_u/\lambda$, since $Q_u^\top Q_u$ is quadratic in the small factors. Stacking users, $P'\approx P_\Omega(M)\thinspace Q/\lambda$, and then $Q'\approx P_\Omega(M)^\top P'/\lambda$. One sweep therefore applies $P_\Omega(M)^\top P_\Omega(M)/\lambda^2$ to $Q$, which is a power iteration: after the components along weaker singular vectors have died out, each factor grows by $(\sigma_1/\lambda)^2$ per sweep and the product $\lVert P\rVert_F\lVert Q\rVert_F$ by $(\sigma_1/\lambda)^4$, where $\sigma_1$ is the top singular value of the zero-filled matrix $P_\Omega(M)$. If $\lambda>\sigma_1$, the origin is a local minimum and ALS returns zero factors whatever the data say. If $\lambda$ is just below $\sigma_1$, escape is slow, which is what the main laboratory's 10-sweep run from a small initialisation showed. The remedy is a **spectral initialisation**: $P_\Omega(M)/p$ is an unbiased estimate of $M$, its top-$`r`$ singular subspace is close to that of $M$ when enough entries are observed (by a matrix Bernstein inequality), and alternating minimisation started there converges linearly to $M$ under incoherence and a sample size of order $r^{c}\mu\thinspace n\log n$ (Jain, Netrapalli and Sanghavi, 2013, whose proof uses fresh samples at each step).

The laboratory uses a $300\times300$ matrix of rank 3. With 10% of the entries observed, the zero-filled matrix has $\sigma_1=39.4$. Started at scale $10^{-12}$, the product of the factor norms grew by 15.966 in the eighth sweep at $\lambda=0.5\sigma_1$ (prediction 16.000), by 1.522 at $\lambda=0.9\sigma_1$ (prediction 1.524), and shrank by the factor 0.679 at $\lambda=1.1\sigma_1$ (prediction 0.683). The recovery experiment counts samples in units of the 1,791 degrees of freedom. With spectral initialisation and 30 sweeps of nearly unregularised ALS, the relative error was 83.9 at 1.0 times the degrees of freedom and 10.9 at 1.5 times (the factors fit the observed entries and are unconstrained elsewhere), $1.9\times10^{-3}$ at 2.5 times, and $1.5\times10^{-7}$ and $4.2\times10^{-8}$ at 4 and 7.5 times. Recovery changes from failure to exactness within a factor of about three in the sample size, as the theory of a sharp threshold predicts; the spectral initialisation alone had relative error between 0.51 and 2.31, so the alternating steps do most of the work once they start in the right basin.

```python
# Low-rank completion: the saddle of regularised ALS at zero, and recovery against the sampling rate.
import numpy as np
def r54_als(M, mask, r, lam, P, Q, sweeps):
    norms = []
    for _ in range(sweeps):
        for u in range(M.shape[0]):
            m = mask[u]; Qm = Q[m]; P[u] = np.linalg.solve(Qm.T @ Qm + lam * np.eye(r), Qm.T @ M[u, m])
        for i in range(M.shape[1]):
            m = mask[:, i]; Pm = P[m]; Q[i] = np.linalg.solve(Pm.T @ Pm + lam * np.eye(r), Pm.T @ M[m, i])
        norms.append(np.linalg.norm(P) * np.linalg.norm(Q))
    return P, Q, norms
r54_rng = np.random.default_rng(5401)
n1, n2, r = 300, 300, 3
U = r54_rng.normal(size=(n1, r)); V = r54_rng.normal(size=(n2, r)); M = U @ V.T
mask = r54_rng.random((n1, n2)) < 0.10
s1 = np.linalg.norm(np.where(mask, M, 0.0), 2)
print(f"top singular value of the zero-filled observed matrix: {s1:.1f}")
for frac in (0.5, 0.9, 1.1):
    lam = frac * s1
    P0 = 1e-12 * r54_rng.normal(size=(n1, r)); Q0 = 1e-12 * r54_rng.normal(size=(n2, r))
    _, _, norms = r54_als(M, mask, r, lam, P0, Q0, 8)
    print(f"lambda = {frac:.1f} x sigma_1: growth of |P||Q| in sweep 8 {norms[7] / norms[6]:.3f}, predicted (sigma_1/lambda)^4 = {(1 / frac) ** 4:.3f}; |P||Q| after 8 sweeps {norms[7]:.1e}")
dof = r * (n1 + n2 - r)
print(f"degrees of freedom r(n1+n2-r) = {dof}, i.e. {dof / (n1 * n2):.3f} of the entries")
for p in (0.02, 0.03, 0.05, 0.08, 0.15):
    mask = r54_rng.random((n1, n2)) < p
    Uo, so, Vto = np.linalg.svd(np.where(mask, M, 0.0) / p)
    P = Uo[:, :r] * np.sqrt(so[:r]); Q = Vto[:r].T * np.sqrt(so[:r])
    spec_err = np.linalg.norm(P @ Q.T - M) / np.linalg.norm(M)
    P, Q, _ = r54_als(M, mask, r, 1e-6, P, Q, 30)
    print(f"sampling rate {p:.2f} ({p * n1 * n2 / dof:.1f} x dof): spectral init error {spec_err:.3f}, after 30 ALS sweeps {np.linalg.norm(P @ Q.T - M) / np.linalg.norm(M):.2e}")
```

### Ratings missing not at random

The completion theorem assumes that which entries are observed is independent of their values. Explicit ratings violate this: people rate what they chose to consume, and they choose what they expect to like. Let $O_{ui}\in\lbrace0,1\rbrace$ indicate that the rating of user $u$ for item $i$ is observed, with **propensity** $P_{ui}=P(O_{ui}=1)$, and let $e_{ui}$ be a predictor's loss on that pair (squared error, say). The quantity of interest is the full-matrix risk $R=\frac1N\sum_{u,i}e_{ui}$ over all $N$ pairs, because recommendations are made for unobserved pairs.

**The naive estimate is biased.** The average over observed pairs, $\hat R_{\mathrm{naive}}=\sum O_{ui}e_{ui}/\sum O_{ui}$, converges to $\sum P_{ui}e_{ui}/\sum P_{ui}$, a propensity-weighted average that equals $R$ only if the propensities are unrelated to the errors. When high ratings are observed more often, a predictor that always predicts a high value looks accurate.

**Inverse propensity scoring.** $\hat R_{\mathrm{IPS}}=\frac1N\sum_{u,i}O_{ui}e_{ui}/P_{ui}$ is unbiased whenever every $P_{ui}>0$, because $\mathbb E[O_{ui}]=P_{ui}$. Its variance, with independent observations, is $\frac1{N^2}\sum e_{ui}^2(1-P_{ui})/P_{ui}$, dominated by pairs with small propensity and large error. The **self-normalised** estimator $\hat R_{\mathrm{SNIPS}}=\sum O e/P\big/\sum O/P$ divides by the realised total weight instead of $N$; it is biased in finite samples but consistent, and usually has much lower variance, because errors in the weights partly cancel between numerator and denominator (Schnabel et al., 2016, who also train matrix factorisation by minimising the IPS-weighted loss).

**Doubly robust estimation.** Let $\hat e_{ui}$ and $\hat P_{ui}>0$ be estimates of the error and observation probability for each pair. Condition on these estimates and suppose the evaluation mask has the same observation probabilities $P_{ui}$ under that conditioning. Subtract the true error $e_{ui}$ from each summand and replace $O_{ui}$ by its conditional mean $P_{ui}$. Factoring the result gives

```math
\hat R_{\mathrm{DR}}=\frac1N\sum_{u,i}\Big(\hat e_{ui}+\frac{O_{ui}(e_{ui}-\hat e_{ui})}{\hat P_{ui}}\Big),\qquad
\mathbb E\big[\hat R_{\mathrm{DR}}\big]-R=\frac1N\sum_{u,i}\frac{(P_{ui}-\hat P_{ui})(e_{ui}-\hat e_{ui})}{\hat P_{ui}} .
```

The bias is a sum of products of the propensity error and the imputation error, so it vanishes if either is exact: correct propensities make the correction term remove any imputation error on average, and an exact imputation makes the correction term zero whatever the propensities. When both are approximately right, the bias is second order. The variance is that of IPS applied to the residual $e-\hat e$, so a good imputation also reduces variance. Propensities are estimated from a model of the observation process, ideally fitted with a small sample collected under random exposure (a few public datasets, such as Yahoo! R3 and Coat, include ratings of randomly chosen items for exactly this purpose).

The observation probabilities in the lab rise from 0.01 for a rating of 1 to 0.30 for a rating of 5. The constant predictor looks better on the observed ratings even though its true full-matrix error is higher. The imputation is the mean error on a separate random mask. Using the same mask for both jobs can break the bias formula. For example, take two errors $(0,1)$, observed with probabilities $(1/2,1)$. Imputing the current observed mean gives 1 if only the second error is seen. If both are seen, the imputed value is $1/2$ and the DR estimate is $1/4$. Averaging these two estimates gives $5/8$ instead of the true $1/2$, even with exact propensities. Independent imputation restores the stated conditional-mean argument.

```python
# Missing-not-at-random ratings: naive, IPS, SNIPS and doubly robust estimates of a predictor's full-matrix error.
import numpy as np
r54b_rng = np.random.default_rng(5402)
nu, ni = 400, 300
true = np.clip(np.round(3 + r54b_rng.normal(size=(nu, 4)) @ r54b_rng.normal(size=(4, ni)) / 2), 1, 5)
obs_prob = {1: 0.01, 2: 0.02, 3: 0.05, 4: 0.15, 5: 0.30}               # people rate what they like
P = np.vectorize(obs_prob.get)(true)
pred_A = np.full_like(true, 4.6)                                       # always predicts a high rating
pred_B = true + r54b_rng.normal(0, 1.3, true.shape)                    # noisy but unbiased
print(f"share of each rating among all pairs {np.round([np.mean(true == k) for k in range(1, 6)], 3)}")
for name, pred in (("A (constant 4.6)", pred_A), ("B (truth + N(0, 1.3^2))", pred_B)):
    e = (pred - true) ** 2
    est = {"naive": [], "IPS": [], "SNIPS": [], "DR, imputed error from a separate sample": []}
    imputation_mask = r54b_rng.random(true.shape) < P
    ehat = np.full_like(e, e[imputation_mask].mean())
    for rep in range(200):
        O = r54b_rng.random(true.shape) < P
        est["naive"].append(e[O].mean())
        est["IPS"].append((e * O / P).sum() / e.size)
        est["SNIPS"].append((e * O / P).sum() / (O / P).sum())
        est["DR, imputed error from a separate sample"].append((ehat + O * (e - ehat) / P).mean())
    print(f"predictor {name}: true full-matrix MSE {e.mean():.3f}; " + "; ".join(f"{k} {np.mean(v):.3f} +- {np.std(v):.3f}" for k, v in est.items()))
# Double robustness: wrong propensities (uniform 0.08) with a correct imputation versus right propensities with a wrong one.
e = (pred_A - true) ** 2; Pwrong = np.full_like(P, P.mean())
dr_wrongP, dr_wrongE = [], []
for rep in range(200):
    O = r54b_rng.random(true.shape) < P
    dr_wrongP.append((e + O * (e - e) / Pwrong).mean())                 # exact imputation: the correction term vanishes
    ehat = np.zeros_like(e); dr_wrongE.append((ehat + O * (e - ehat) / P).mean())
print(f"DR for A with wrong propensities and exact imputation {np.mean(dr_wrongP):.3f}; with right propensities and imputation 0: {np.mean(dr_wrongE):.3f} +- {np.std(dr_wrongE):.3f}")
```

### What implicit-feedback losses estimate

**The finite-list population optimum.** The mechanisms section derived the logQ correction in the limit of many negatives. That limit is not needed. Suppose that, for one context, the positive item is drawn from $p$, $k$ negatives are drawn independently from $Q$, the candidate set is shuffled, and the model must say which candidate is the positive. Given the multiset of candidates $\lbrace x_0,\dots,x_k\rbrace$, Bayes' rule gives the probability that candidate $j$ is the positive as

```math
\frac{p(x_j)\prod_{l\ne j}Q(x_l)}{\sum_mp(x_m)\prod_{l\ne m}Q(x_l)}=\frac{p(x_j)/Q(x_j)}{\sum_mp(x_m)/Q(x_m)} .
```

The sampled-softmax loss with logits $s_x-\log(kQ(x))$ is the log loss of a softmax over the candidates, and the log loss is a proper scoring rule, so its expected value is minimised when the model's softmax equals this posterior, that is when $s_x-\log Q(x)=\log p(x)-\log Q(x)+c$, or $s_x=\log p(x)+c$, for any $k\ge1$. The argument is the same as for ranking noise-contrastive estimation and InfoNCE (Chapter 25). It assumes that the scores for this context are unrestricted, that negatives are independent draws, that repeated item slots remain in the candidate experiment, and that $Q$ is the true proposal with support throughout the items being estimated. In-batch, conditioned hard negatives, deduplication and accidental-hit masking can change the experiment. The number of negatives changes the variance of the gradient and, when one model must serve many contexts with limited capacity, which errors it trades against each other; it does not move the population optimum. Without the correction, the optimum is $s_x=\log(p(x)/Q(x))+c$ for every $k$, a log probability ratio. When $Q$ is the item marginal, its value is pointwise mutual information between the context and item, up to a context-specific constant.

The laboratory minimises the *exact* expected loss, summing over all $5^k$ ordered negative tuples for a five-item catalogue, so the result contains no sampling noise. With the correction, the optimal softmax equals $p=(0.5,0.3,0.12,0.05,0.03)$ to four decimals for $k=1,2,4$ and 6; without it, the optimum for $k=4$ is $(0.7122,0.2136,0.0570,0.0119,0.0053)$, exactly $p/Q$ normalised.

**Other implicit-feedback losses.** Rendle (2021) organises the losses by what they assume about unobserved pairs. Weighted least squares (iALS) assigns every unobserved pair a target 0 with a small weight $\alpha_0$; the baseline penalty over all pairs equals $\alpha_0\sum_u\sum_i(x_u^\top y_i)^2=\alpha_0\thinspace\mathrm{tr}\big((X^\top X)(Y^\top Y)\big)$, a penalty on all scores. Adjust the observed pairs using their specific targets and confidence weights. The Gram-matrix term is computed in $O((n_u+n_i)k^2)$. BPR's population objective is a smooth surrogate of the per-user AUC, which weights all positions of the ranking equally and therefore does not concentrate on the top of the list. Rendle et al. (2021) found that a well-tuned iALS remains competitive with recent neural models on standard benchmarks, which echoes the finding of Dacrema et al. (2019) that many published neural recommenders did not beat tuned simple baselines.

**EASE derived.** The linear item-item model $\hat X=XB$ with $B\in\mathbb R^{n\times n}$ would trivially set $B=I$, so EASE (Steck, 2019) forbids self-similarity: minimise $\lVert X-XB\rVert_F^2+\lambda\lVert B\rVert_F^2$ subject to $\mathrm{diag}(B)=0$. With $G=X^\top X$ and a Lagrange multiplier $\mu_j$ for each diagonal constraint, the stationarity condition is $-G+(G+\lambda I)B+\mathrm{diag}(\mu)=0$, so with $P=(G+\lambda I)^{-1}$,

```math
B=P\big(G-\mathrm{diag}(\mu)\big)=I-P\thinspace \mathrm{diag}(\lambda+\mu)=I-P\thinspace \mathrm{diag}(\gamma).
```

The constraint $B_{jj}=1-P_{jj}\gamma_j=0$ fixes $\gamma_j=1/P_{jj}$, so $B_{ij}=-P_{ij}/P_{jj}$ for $i\ne j$. Column $j$ is exactly the ridge regression of item $j$'s column on all other items' columns, the familiar identity between the inverse Gram matrix and the coefficients of each variable regressed on the rest. The cost is one $n\times n$ inversion, so EASE suits catalogues up to tens of thousands of items, and its weights can be negative, which neighbourhood methods based on cosine similarity cannot express.

**Dot products have limited rank.** A two-tower model scores with $S=UV^\top$, of rank at most $d$, and a learned MLP scorer on concatenated embeddings can in principle represent more. Rendle et al. (2020) showed that MLPs need many parameters and much data to approximate even a dot product, and that a well-tuned dot product beat the MLP scorer of neural collaborative filtering; dot products also allow nearest-neighbour retrieval, which an MLP scorer does not. What a single vector per user cannot represent, whatever its training, is treated in Chapter 34 (the sign-rank bound and the 2025 study of embedding-based retrieval limits).

In the laboratory, 1,500 users with about 46 interactions each from a latent-factor model each have one interaction held out. Popularity reached Recall@20 of 0.201, cosine item-kNN 0.406, and EASE 0.390, 0.445 and 0.463 for $\lambda=10$, 100 and 500, with a diagonal exactly zero; column 7 of the closed form matched the ridge regression on the other items to $5\times10^{-17}$.

```python
# Item-item models from implicit data: popularity, cosine item-kNN and EASE; and the finite-k bias of sampled softmax.
import numpy as np, torch
r54c_rng = np.random.default_rng(5403)
nu, ni, k = 1500, 400, 8
Zu = r54c_rng.normal(size=(nu, k)); Zi = r54c_rng.normal(size=(ni, k)); popb = r54c_rng.normal(0, 1, ni)
logit = Zu @ Zi.T / np.sqrt(k) * 2 + popb - 3.5
X = (r54c_rng.random((nu, ni)) < 1 / (1 + np.exp(-logit))).astype(float)
held = np.full(nu, -1)
for u in range(nu):
    its = np.flatnonzero(X[u])
    if len(its) >= 2: held[u] = r54c_rng.choice(its)
Xtr = X.copy(); ok = held >= 0; Xtr[np.flatnonzero(ok), held[ok]] = 0
def r54_recall(S, K=20):
    S = np.where(Xtr > 0, -np.inf, S); top = np.argsort(-S, axis=1)[:, :K]
    return np.mean([held[u] in top[u] for u in np.flatnonzero(ok)])
print(f"{nu} users, {ni} items, mean {X.sum(1).mean():.1f} interactions per user")
print(f"popularity Recall@20 {r54_recall(np.tile(Xtr.sum(0), (nu, 1))):.3f}")
G = Xtr.T @ Xtr; nrm = np.sqrt(np.diag(G)) + 1e-9; Scos = G / nrm[:, None] / nrm[None, :]; np.fill_diagonal(Scos, 0)
print(f"cosine item-kNN Recall@20 {r54_recall(Xtr @ Scos):.3f}")
for lam in (10.0, 100.0, 500.0):
    Pm = np.linalg.inv(G + lam * np.eye(ni)); B = np.eye(ni) - Pm / np.diag(Pm)[None, :]
    print(f"EASE lambda={lam:5.0f}: Recall@20 {r54_recall(Xtr @ B):.3f}, max |diag(B)| {np.abs(np.diag(B)).max():.1e}")
# EASE closed form equals the constrained least-squares solution, column by column.
lam = 100.0; Pm = np.linalg.inv(G + lam * np.eye(ni)); B = np.eye(ni) - Pm / np.diag(Pm)[None, :]
j = 7; others = np.delete(np.arange(ni), j)
bj = np.linalg.solve(G[np.ix_(others, others)] + lam * np.eye(ni - 1), G[others, j])
print(f"column {j}: closed form vs ridge on the other items, max difference {np.abs(B[others, j] - bj).max():.1e}")
# Sampled softmax with k negatives drawn from Q and logits corrected by log(kQ): the exact expected loss over
# all ordered negative tuples is minimised, so the remaining gap to p is bias, not sampling noise.
import itertools
p = np.array([0.5, 0.3, 0.12, 0.05, 0.03]); Q = np.array([0.05, 0.1, 0.15, 0.3, 0.4])
for kneg, corrected in ((1, True), (2, True), (4, True), (6, True), (4, False)):
    tuples = np.array(list(itertools.product(range(5), repeat=kneg))); wt = torch.tensor(np.prod(Q[tuples], 1))
    T = torch.tensor(tuples); s = torch.zeros(5, dtype=torch.float64, requires_grad=True)
    corr = torch.log(kneg * torch.tensor(Q)) if corrected else torch.zeros(5, dtype=torch.float64)
    opt = torch.optim.LBFGS([s], max_iter=500, tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad(); a = s - corr; neg = torch.logsumexp(a[T], 1); loss = 0
        for i in range(5): loss = loss + p[i] * (wt * (torch.logaddexp(a[i], neg) - a[i])).sum()
        loss.backward(); return loss
    opt.step(closure)
    learned = torch.softmax(s.detach(), 0).numpy()
    print(f"k = {kneg} negatives, {'with' if corrected else 'without'} the log(kQ) correction: softmax of the optimal scores {learned.round(4)}, total variation from p {0.5 * np.abs(learned - p).sum():.4f}")
print(f"target p = {p}; p/Q normalised = {(p / Q / (p / Q).sum()).round(4)}")
```

### Selection in the funnel: conversion models trained on clicks

Ranking for purchases needs the probability that an impression leads to a click and a conversion, which factorises exactly as

```math
P(\text{click},\text{conv}\mid x)=P(\text{click}\mid x)\thinspace P(\text{conv}\mid x,\text{click}).
```

Conversions are observed only after clicks, so the conversion-rate (CVR) model is trained on clicked impressions, whose features follow $p(x\mid\text{click})$, and applied to all candidate impressions, whose features follow $p(x)$. This is covariate shift (Chapter 57) created by the funnel itself, often called sample selection bias in this literature. If the CVR model is well specified and $P(\text{click}\mid x)>0$ everywhere, training on clicks is consistent for $P(\text{conv}\mid x,\text{click})$ wherever clicks occur, and its errors elsewhere come only from extrapolation. If it is misspecified, it fits the region where clicks are common and can be badly wrong where they are rare, which is exactly where the ranking decides what to explore. Three remedies differ in what they assume. Weighting each clicked example by $1/\hat P(\text{click}\mid x)$ makes the training loss an unbiased estimate of the loss over all impressions (provided the click model is right), at the price of variance and without any information where clicks never happen. A more flexible or better specified model removes the extrapolation error. **ESMM** (Ma et al., 2018) trains two towers on all impressions, a CTR head with the click label and a product $\hat p_{\mathrm{CTR}}\hat p_{\mathrm{CVR}}$ with the click-and-convert label, so that the quantity used for ranking is the one supervised and the CVR tower shares embeddings with the data-rich click task; the gains it reports are empirical, from production data, and the factorisation does not by itself identify the CVR where clicks are absent. Later work adds IPS and doubly robust CVR losses with an imputation tower. The same structure repeats across stages of the cascade: each stage is trained on what the previous stage passed, so stage models are evaluated on distributions they rarely saw, and exploration or randomised passes at each stage are the only source of unbiased data.

The laboratory makes the conversion probability depend on $x_1^2$, a dependence a linear logistic model cannot represent, while clicks occur mainly at large $x_1$ (click rate 0.257; clicked impressions have mean $x_1=1.02$). The linear CVR model trained on clicks had mean absolute error 0.055 on clicked impressions, 0.174 on all impressions and 0.618 where $x_1<-1$. Weighting by $1/\hat p_{\mathrm{CTR}}$ moved the fit toward the rest of the space (0.154, 0.170 and 0.481) but could not repair a model that cannot represent the curvature. Adding squared features made the same click-only training accurate everywhere (0.003, 0.006 and 0.019). Reweighting corrects which errors the fit prioritises; it does not supply a model.

```python
# The funnel's selection problem: a conversion model trained on clicked impressions is used on all candidates.
import numpy as np
from sklearn.linear_model import LogisticRegression
r54g_rng = np.random.default_rng(5408)
n = 200000; X = r54g_rng.normal(size=(n, 2))
p_click = 1 / (1 + np.exp(-(2.5 * X[:, 0] - 2.0)))
p_conv = 1 / (1 + np.exp(-(1.2 * X[:, 0] ** 2 + 1.0 * X[:, 1] - 2.0)))         # conversion given click: not linear in x
click = r54g_rng.random(n) < p_click; conv = click & (r54g_rng.random(n) < p_conv)
print(f"click rate {click.mean():.3f}; clicked impressions have mean x1 {X[click, 0].mean():.2f} against {X[:, 0].mean():.2f} overall")
ctr = LogisticRegression().fit(X, click); pctr = ctr.predict_proba(X)[:, 1]
naive = LogisticRegression().fit(X[click], conv[click])                          # trained where labels exist
ipw = LogisticRegression().fit(X[click], conv[click], sample_weight=1 / np.clip(pctr[click], 0.01, 1))
Xq = np.c_[X, X ** 2]; quad = LogisticRegression().fit(Xq[click], conv[click])   # a correctly specified family
for name, m, F in (("linear CVR model trained on clicks", naive, X), ("same model, weighted by 1/pCTR", ipw, X), ("quadratic-feature model trained on clicks", quad, Xq)):
    pc = m.predict_proba(F)[:, 1]
    err_clicked = np.mean(np.abs(pc - p_conv)[click]); err_all = np.mean(np.abs(pc - p_conv))
    err_left = np.mean(np.abs(pc - p_conv)[X[:, 0] < -1])
    print(f"{name}: mean |pCVR - true CVR| on clicked impressions {err_clicked:.3f}, on all impressions {err_all:.3f}, where x1 < -1 {err_left:.3f}")
```

### Evaluating a new policy from logs

A policy $\pi(a\mid x)$ chooses action $a$ in context $x$. For a single recommended item, let $q(x,a)=\mathbb E[r\mid x,a]$ be the expected reward for showing it. The new policy's value is $V(\pi)=\mathbb E_x\sum_a\pi(a\mid x)q(x,a)$. The logging policy $\mu$ supplies one action and one reward per request. Assume the distribution of contexts and the response to a given context and action are shared between the logging and target policies.

The **direct method** fits a reward model $\hat q$ and averages $\sum_a\pi(a\mid x)\hat q(x,a)$. This can be precise but biased if the model is wrong where the new policy puts its weight. **Inverse propensity scoring (IPS)** averages $wr$, where $w=\pi(a\mid x)/\mu(a\mid x)$ uses the actual probability with which the old policy chose the logged action. Given $x$, take the expectation by summing over the logger's possible actions:

```math
\mathbb E_\mu[wr\mid x]
=\sum_{a:\,\mu(a\mid x)>0}\mu(a\mid x)
 \frac{\pi(a\mid x)}{\mu(a\mid x)}q(x,a).
```

The factor $\mu$ cancels. The sum equals the target value at $x$ when every action the target would take has positive logging probability. Low but positive probabilities can also be problematic. Large weights can give one success or failure disproportionate influence. The effective sample size $(\sum_t w_t)^2/\sum_t w_t^2$ summarizes weight concentration. Self-normalized IPS divides $\sum_t w_t r_t$ by $\sum_t w_t$ when the weight sum is positive. It can reduce variance at the cost of finite-sample bias.

**Worked example.** The logger always shows A, whose mean reward is 0.2. The target would show A 75% of the time and B 25% of the time. The supported portion of the target value is $0.75\cdot0.2=0.15$. With rewards between 0 and 1, the unobserved contribution from B is between 0 and 0.25, so the value can be anywhere from 0.15 to 0.40, even with unlimited logs from this logger. Normalizing the observed weights returns 0.2, the reward for the supported action A. It cannot determine B's reward. The identification interval describes missing coverage; it is separate from sampling uncertainty in the estimate of A's reward.

**Doubly robust estimation.** Start from the direct estimate and add a correction for the residual reward on the logged action:

```math
\sum_{a'}\pi(a'\mid x)\hat q(x,a')+
\frac{\pi(a\mid x)}{\hat\mu(a\mid x)}\big(r-\hat q(x,a)\big).
```

With correct logging probabilities and support, the expectation of the residual term is $\sum_a\pi(a\mid x)(q(x,a)-\hat q(x,a))$. It cancels the direct estimate's error. If instead the reward model is correct on the relevant actions, the residual has mean zero conditional on $x,a$, and the direct term is correct. In this calculation model estimates are held fixed. Fit nuisance models on separate data or use cross-fitting when estimating and evaluating them on logs from the same population. A reward model can extrapolate to unsupported actions, but the log cannot test that extrapolation. [Dudík, Langford and Li, 2011](https://arxiv.org/abs/1103.4601).

**Slates.** A slate of $L$ positions from $K$ items has up to $K^L$ actions, so a logging policy may assign extremely little or zero probability to slates the target shows. The pseudo-inverse estimator (Swaminathan et al., 2017) assumes that the slate's reward is additive over (position, item) pairs, which permits estimation through a matrix of joint slot indicators instead of requiring repeats of each complete slate. Its variance still depends on coverage and the conditioning of the logging design; position-based click models (Chapter 34) make a similar assumption. When the reward is not additive, for instance with strong substitution effects between items on the same page, these estimators are biased, and a different model, stronger logging support, or a randomized experiment is needed to identify the slate value. Learning rather than evaluating uses the same weights in the gradient: the REINFORCE recommender of Chen et al. (2019) multiplies the policy gradient by $\pi/\mu$, and because $K$ items are shown from one softmax, by the derivative $K(1-\pi(a\mid x))^{K-1}$ of the inclusion probability $1-(1-\pi(a\mid x))^K$ under independent draws with replacement. A slate sampled without replacement has different inclusion probabilities.

In the laboratory, a soft and noisy logging ranker over 10 items has value 0.4370; the target policy, sharper and better aligned with the true click model, has value 0.6889. Over 300 logs of 3,000 events, a direct method whose reward model ignores the context had bias $-0.2333$ with standard deviation 0.0098; IPS had bias $-0.0008$ and standard deviation 0.0377; SNIPS $-0.0029$ and 0.0224; and doubly robust, with the same poor reward model, $-0.0024$ and 0.0264. The largest importance weight in one log was 108.8, and the effective sample size was 245 of 3,000 events: the new policy is different enough from the old one that most of the log says little about it, which is why stochastic logging policies with non-negligible exploration are a design requirement, not an afterthought.

```python
# Off-policy evaluation of a new recommendation policy from logs: direct method, IPS, SNIPS and doubly robust.
import numpy as np
r54d_rng = np.random.default_rng(5405)
K, d = 10, 5
theta = r54d_rng.normal(size=(K, d))
def r54_reward_prob(x): return 1 / (1 + np.exp(-(x @ theta.T) + 2.0))              # click probability per item
def r54_softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
W_log = 0.5 * theta + r54d_rng.normal(0, 0.5, theta.shape)                        # logging policy: a noisy, soft ranker
W_new = 2.0 * theta                                                               # target policy: sharper and better
Xbig = r54d_rng.normal(size=(200000, d))
true_value = np.mean((r54_softmax(Xbig @ W_new.T) * r54_reward_prob(Xbig)).sum(1))
res = {k: [] for k in ("direct method", "IPS", "SNIPS", "doubly robust")}
for rep in range(300):
    n = 3000; X = r54d_rng.normal(size=(n, d)); mu = r54_softmax(X @ W_log.T); pi = r54_softmax(X @ W_new.T)
    a = np.array([r54d_rng.choice(K, p=m) for m in mu]); r = (r54d_rng.random(n) < r54_reward_prob(X)[np.arange(n), a]).astype(float)
    # direct method: a per-item reward model that ignores the context (misspecified), fitted on the logs
    rhat_item = np.array([r[a == k].mean() if np.any(a == k) else r.mean() for k in range(K)])
    qhat = np.tile(rhat_item, (n, 1)); w = pi[np.arange(n), a] / mu[np.arange(n), a]
    res["direct method"].append((pi * qhat).sum(1).mean())
    res["IPS"].append(np.mean(w * r)); res["SNIPS"].append(np.sum(w * r) / np.sum(w))
    res["doubly robust"].append(np.mean((pi * qhat).sum(1) + w * (r - qhat[np.arange(n), a])))
print(f"true value of the new policy {true_value:.4f}; value of the logging policy {np.mean((r54_softmax(Xbig @ W_log.T) * r54_reward_prob(Xbig)).sum(1)):.4f}")
for k, v in res.items():
    v = np.array(v); print(f"{k:14s}: bias {v.mean() - true_value:+.4f}, standard deviation {v.std():.4f}, RMSE {np.sqrt(np.mean((v - true_value) ** 2)):.4f}")
print(f"largest importance weight in the last log {w.max():.1f}; effective sample size {w.sum() ** 2 / (w ** 2).sum():.0f} of {n}")
```

### Feedback loops: why a greedy recommender stops learning

Consider items with unknown mean rewards $\theta_i$, an estimate $\hat\theta_i$ that changes only when item $i$ is shown, and a greedy policy that always shows $\arg\max_i\hat\theta_i$. Suppose the best item's initial estimate, from a few early impressions, is below the true value of some other item $j$. The shown item's estimate converges to its true value by the law of large numbers, so after a while the greedy policy compares $\theta_j$ with the stale $\hat\theta_{\text{best}}< \theta_j$ and never shows the best item again; its estimate is never corrected. Because the initial estimate falls below $\theta_j$ with positive probability, the expected regret per round does not go to zero: greedy learning from its own logs has linear regret. Any policy that shows every item infinitely often (for example $\epsilon$-greedy) makes every estimate converge, and policies whose exploration shrinks at the right rate (UCB and Thompson sampling, Chapter 31) reach logarithmic regret. In a recommender, the same mechanism operates on new items and niche interests: under-exposed items cannot earn the evidence that would raise their scores.

Two system-level consequences have been studied in simulation. Chaney, Stewart and Engelhardt (2018) showed that when recommenders are retrained on data generated under their own recommendations, users' consumption becomes more homogeneous and utility falls compared with an oracle, an effect they call algorithmic confounding. Jiang et al. (2019) analysed "degenerate feedback loops" in which a user's interests, as estimated by the system, collapse to a narrow set, and showed that sufficient exploration and growing candidate pools slow the collapse. Chapter 78's laboratory compares a greedy system retrained on its own logs with Thompson sampling. The practical rules follow from the derivation: log propensities, keep the logging policy stochastic, reserve exploration traffic, and measure catalogue coverage and the exposure of new items as health metrics alongside engagement.

### Diversity with determinantal point processes

A slate of individually best items is often redundant. A **determinantal point process** over a candidate set assigns a subset $S$ the probability $P(S)\propto\det(L_S)$, where $L$ is positive semidefinite and $L_S$ its principal submatrix. With the quality–similarity decomposition $L=\mathrm{diag}(q)\thinspace K\thinspace\mathrm{diag}(q)$, where $q_i>0$ is item quality and $K_{ij}=\phi_i^\top\phi_j$ a similarity of unit-norm embeddings,

```math
\det(L_S)=\Big(\prod_{i\in S}q_i^2\Big)\det(K_S),
```

and $\det(K_S)$ is the squared volume of the parallelotope spanned by the selected embeddings, which shrinks to zero as items become parallel. The process prefers sets of high-quality, mutually dissimilar items.

Finding the most probable set of size $k$ is NP-hard, but $\log\det(L_S)$ is a submodular set function for positive definite $L$, so greedy selection has diminishing returns. The greedy $(1-1/e)$ guarantee of Nemhauser, Wolsey and Fisher (1978) requires a monotone submodular function, and $\log\det$ is not monotone (adding an item with $L_{jj}<1$ can decrease it), so for recommendation the greedy algorithm is used as a strong heuristic rather than with that guarantee. The implementation of Chen, Zhang and Zhou (2018) maintains a Cholesky factor incrementally: if $c_j$ is the column of the current factor for candidate $j$, the gain from adding $j$ is $\log d_j^2$ with $d_j^2=L_{jj}-\lVert c_j\rVert^2$, the conditional variance of $j$ given the selected items, and each step updates every candidate in $O(k)$, for $O(k^2n)$ in total. Raising quality to a power, $q_i^\theta$, trades relevance against diversity: large $\theta$ approaches top-$`k`$ by quality.

In the laboratory, 40 high-quality items share one topic. Top-10 by quality had mean quality 2.626, mean pairwise similarity 0.611 and two topics; greedy DPP with exponent 4 gave 2.573, 0.385 and four topics; with exponent 1, 2.325, 0.160 and six topics (exponent 0.5 chose the same set). Along the greedy path, the log-determinant increments were non-increasing, as submodularity implies.

```python
# Diversity by a determinantal point process: greedy MAP with incremental Cholesky versus top-k by quality.
import numpy as np
r54e_rng = np.random.default_rng(5406)
n, k, topics = 200, 10, 8
centres = r54e_rng.normal(size=(topics, 16)); topic = r54e_rng.integers(0, topics, n)
topic[:40] = 0                                                                    # one topic dominates the high-quality head
emb = centres[topic] + 0.4 * r54e_rng.normal(size=(n, 16)); emb /= np.linalg.norm(emb, axis=1, keepdims=True)
quality = np.exp(r54e_rng.normal(0, 0.3, n)); quality[:40] *= 1.6
S = emb @ emb.T
def r54_dpp_greedy(q, S, k, theta):
    L = np.outer(q ** theta, q ** theta) * S + 1e-9 * np.eye(len(q))
    sel, C, d2 = [], np.zeros((k, len(q))), np.diag(L).copy()
    for t in range(k):
        j = int(np.argmax(np.where(np.isin(np.arange(len(q)), sel), -np.inf, d2))); sel.append(j)
        e = (L[j] - C[:t].T @ C[:t, j]) / np.sqrt(d2[j]); C[t] = e; d2 = d2 - e ** 2
    return sel, L
def r54_ils(sel): Ss = S[np.ix_(sel, sel)]; return (Ss.sum() - len(sel)) / (len(sel) * (len(sel) - 1))
top = list(np.argsort(-quality)[:k])
print(f"top-{k} by quality: mean quality {quality[top].mean():.3f}, intra-list similarity {r54_ils(top):.3f}, distinct topics {len(set(topic[top]))}")
for theta in (4.0, 1.0, 0.5):
    sel, L = r54_dpp_greedy(quality, S, k, theta)
    print(f"DPP greedy, quality exponent {theta}: mean quality {quality[sel].mean():.3f}, intra-list similarity {r54_ils(sel):.3f}, distinct topics {len(set(topic[sel]))}")
sel, L = r54_dpp_greedy(quality, S, k, 1.0)
gains = [np.linalg.slogdet(L[np.ix_(sel[:t + 1], sel[:t + 1])])[1] - (np.linalg.slogdet(L[np.ix_(sel[:t], sel[:t])])[1] if t else 0) for t in range(k)]
print(f"log-det increments are non-increasing along the greedy path (diminishing returns): {all(a >= b - 1e-9 for a, b in zip(gains, gains[1:]))}")
```

### Semantic IDs and generative recommendation

A **generative recommender** predicts the next item by generating its identifier token by token with a sequence model, instead of scoring every item embedding. Identifiers are **semantic IDs**: a content embedding of each item is quantised by residual vector quantisation, so an item becomes a tuple $(c_1,\dots,c_L)$ of codes, where $c_1$ is the nearest centroid at level 1, $c_2$ the nearest centroid of the level-2 codebook to the residual, and so on (Rajput et al., 2023, with a residual-quantised VAE; residual k-means behaves similarly). Three properties follow from the construction. Items whose embeddings are close share prefixes, so the model's parameters for a prefix are shared among similar items, which can help long-tail and new items (Singh et al., 2023, report better generalisation in a production ranking model). The vocabulary has $LK$ tokens instead of one embedding row per item. And not every tuple is an item: decoding uses beam search constrained by a prefix tree of valid codes, and different items can receive the same tuple, which is resolved by appending a disambiguating token. Codes concentrate where the data are, so collisions are much more frequent than under uniform hashing into the same code space.

Scaling has become the central research question. HSTU (Zhai et al., 2024) reformulates retrieval and ranking as sequential transduction over long user histories with a modified attention block, and reports that model quality grows as a power law of training compute over three orders of magnitude, and that a 1.5-trillion-parameter model improved online A/B metrics by 12.4%. Wukong (Zhang et al., 2024) reports a scaling law over two orders of magnitude of model complexity for a stacked factorisation-machine interaction architecture. OneRec (Deng et al., 2025) replaces the retrieve-then-rank cascade with one encoder–decoder generative model with mixture-of-experts layers, generating a whole session of items and fine-tuned by iterative preference alignment with DPO. Guo et al. (2023) found that the embedding matrices of large recommenders collapse onto low-dimensional subspaces, limiting what added capacity buys, and proposed multi-embedding designs. A 2025 survey (Hou et al.) organises the generative-recommendation literature. These are company reports read here at the level of their abstracts; whether their scaling laws transfer to other data, and how offline metrics should be designed for generative retrieval (whose candidate set is defined by beam search), remain open.

In the laboratory, 3,000 item embeddings with 12 genres are quantised with three levels of 16 codes; the residual energy fell to 0.340, 0.280 and 0.237 of the original. Random pairs had mean cosine similarity 0.065; pairs sharing the first code, 0.642, all of them in the same genre; sharing two codes, 0.767; sharing all three, 0.794. There were only 1,313 distinct codes for 3,000 items in a space of 4,096 (uniform hashing would give about 2,127), and 74.7% of items shared their code with another item, the largest bucket holding 26.

```python
# Semantic IDs by residual k-means: codes share prefixes when items are similar, and collisions need a disambiguating token.
import numpy as np
from sklearn.cluster import KMeans
r54f_rng = np.random.default_rng(5407)
n, d = 3000, 32
genre = r54f_rng.integers(0, 12, n); sub = r54f_rng.integers(0, 6, n)
G = r54f_rng.normal(size=(12, d)); Hs = r54f_rng.normal(size=(12, 6, d))
emb = G[genre] + 0.5 * Hs[genre, sub] + 0.6 * r54f_rng.normal(size=(n, d))
def r54_rq_codes(X, sizes, seed=0):
    resid, codes = X.copy(), []
    for level, kc in enumerate(sizes):
        km = KMeans(kc, n_init=3, random_state=seed + level).fit(resid)
        codes.append(km.labels_); resid = resid - km.cluster_centers_[km.labels_]
        print(f"  level {level + 1}: residual energy {np.mean(np.sum(resid ** 2, 1)) / np.mean(np.sum(X ** 2, 1)):.3f} of the original")
    return np.stack(codes, 1)
codes = r54_rq_codes(emb, (16, 16, 16))
cos = lambda i, j: np.sum(emb[i] * emb[j], 1) / np.linalg.norm(emb[i], axis=1) / np.linalg.norm(emb[j], axis=1)
I = r54f_rng.integers(0, n, 200000); J = r54f_rng.integers(0, n, 200000); keep = I != J; I, J = I[keep], J[keep]
for depth in (0, 1, 2, 3):
    same = np.all(codes[I, :depth] == codes[J, :depth], 1) if depth else np.ones(len(I), bool)
    same_genre = np.mean(genre[I[same]] == genre[J[same]])
    print(f"pairs sharing the first {depth} code(s): {same.mean():.4f} of pairs, mean cosine {cos(I[same], J[same]).mean():.3f}, same genre {same_genre:.3f}")
full = [tuple(c) for c in codes]; counts = {}
for c in full: counts[c] = counts.get(c, 0) + 1
print(f"{len(counts)} distinct 3-token codes for {n} items in a space of {16 ** 3} (uniform hashing would give about {16 ** 3 * (1 - np.exp(-n / 16 ** 3)):.0f}); items whose code is shared: {sum(v for v in counts.values() if v > 1) / n:.3f}; largest bucket {max(counts.values())}")
```

## Implementation laboratory

```python
import numpy as np, torch, torch.nn.functional as F, math
rng = np.random.default_rng(0); torch.manual_seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"

# Synthetic ground truth: users and items with latent factors; item popularity is skewed (Zipf).
nU, nI, k = 2000, 1000, 16
Pu, Qi = rng.normal(size=(nU, k)) / 2, rng.normal(size=(nI, k)) / 2
pop = 1 / np.arange(1, nI + 1) ** 0.8; pop = rng.permutation(pop / pop.sum())
true_aff = Pu @ Qi.T

# 1. Explicit MF with ALS on 5% observed noisy ratings.
mask = rng.random((nU, nI)) < 0.05; R = true_aff + rng.normal(0, 0.5, (nU, nI))
def als(R, mask, k=16, lam=1.0, iters=30):
    P, Q = rng.normal(0, 0.1, (R.shape[0], k)), rng.normal(0, 0.1, (R.shape[1], k)); hist = []
    for _ in range(iters):
        for u in range(R.shape[0]):
            m = mask[u]; Qm = Q[m]; P[u] = np.linalg.solve(Qm.T @ Qm + lam * np.eye(k), Qm.T @ R[u, m])
        for i in range(R.shape[1]):
            m = mask[:, i]; Pm = P[m]; Q[i] = np.linalg.solve(Pm.T @ Pm + lam * np.eye(k), Pm.T @ R[m, i])
        hist.append(np.mean((R[mask] - (P @ Q.T)[mask]) ** 2) + lam * ((P ** 2).sum() + (Q ** 2).sum()) / mask.sum())
    return P, Q, hist
P, Q, hist = als(R, mask)
test = ~mask
print(f"ALS objective decreasing: {all(b <= a + 1e-9 for a, b in zip(hist, hist[1:]))}; test RMSE {np.sqrt(np.mean((R[test] - (P @ Q.T)[test]) ** 2)):.3f} "
      f"(noise floor 0.5; predicting 0: {np.sqrt(np.mean(R[test] ** 2)):.3f})")

# 2. Implicit data generated with exposure bias: users see items in proportion to popularity, interact if affinity is high.
n_impr = 60
seen = np.stack([rng.choice(nI, n_impr, replace=False, p=pop) for _ in range(nU)])
clicked = [s[true_aff[u, s] + rng.normal(0, 0.5, n_impr) > 1.0] for u, s in enumerate(seen)]
pairs = np.array([(u, i) for u, its in enumerate(clicked) for i in its])
rng.shuffle(pairs); split = int(0.8 * len(pairs)); train, test_pairs = pairs[:split], pairs[split:]
item_freq = np.bincount(train[:, 1], minlength=nI) + 1; logq = torch.tensor(np.log(item_freq / item_freq.sum()), device=dev, dtype=torch.float32)
train_t = torch.tensor(train, device=dev)
train_items_by_user = [set() for _ in range(nU)]
for u, i in train: train_items_by_user[u].add(i)

def recall_at_k(U, V, K=20):
    scores = U @ V.T
    for u in range(nU): scores[u, list(train_items_by_user[u])] = -1e9            # do not recommend training items
    top = scores.topk(K, 1).indices.cpu().numpy(); hits = 0
    for u, i in test_pairs: hits += i in top[u]
    return hits / len(test_pairs), top

def train_two_tower(logq_correct, epochs=30, B=1024, d=32, tau=0.1):
    torch.manual_seed(0)
    U = torch.nn.Embedding(nU, d).to(dev); V = torch.nn.Embedding(nI, d).to(dev)
    opt = torch.optim.Adam(list(U.parameters()) + list(V.parameters()), lr=5e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(train_t), device=dev)
        for s in range(0, len(perm), B):
            b = train_t[perm[s:s + B]]; u, v = F.normalize(U(b[:, 0]), dim=-1), F.normalize(V(b[:, 1]), dim=-1)
            logits = u @ v.T / tau
            if logq_correct: logits = logits - logq[b[:, 1]][None, :]
            same = b[:, 1][None, :] == b[:, 1][:, None]                             # mask duplicate positives in the batch
            logits = logits.masked_fill(same & ~torch.eye(len(b), dtype=torch.bool, device=dev), -1e9)
            loss = F.cross_entropy(logits, torch.arange(len(b), device=dev)); opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): return F.normalize(U.weight, dim=-1), F.normalize(V.weight, dim=-1)
popular = torch.tensor(np.argsort(-item_freq), device=dev)
pop_top = popular[:20].cpu().numpy()
pop_recall = np.mean([i in pop_top for _, i in test_pairs])
for corr in (False, True):
    Uw, Vw = train_two_tower(corr); r, top = recall_at_k(Uw, Vw)
    head = np.isin(top, np.argsort(-item_freq)[:50]).mean()
    print(f"two-tower in-batch softmax {'with' if corr else 'without'} logQ correction: Recall@20 {r:.3f}; "
          f"share of recommendations from the 50 most frequent items {head:.2f}")
print(f"most-popular baseline Recall@20 {pop_recall:.3f}")

# 3. Position bias: clicks = examination(k) * relevance; naive CTR vs IPS-corrected relevance estimate.
theta = 1 / np.arange(1, 11) ** 0.7; n_items = 10; gam = rng.uniform(0.1, 0.6, n_items)
logs = []
for _ in range(200_000):
    order = rng.permutation(n_items) if rng.random() < 0.1 else np.argsort(-gam + rng.normal(0, 0.05, n_items))  # 10% randomized
    k_ = rng.integers(0, 10); i = order[k_]; logs.append((i, k_, rng.random() < theta[k_] * gam[i]))
logs = np.array(logs, dtype=float)
naive_ctr = np.array([logs[logs[:, 0] == i, 2].mean() for i in range(n_items)])
ips = np.array([np.mean(logs[logs[:, 0] == i, 2] / theta[logs[logs[:, 0] == i, 1].astype(int)]) for i in range(n_items)])
corr_naive, corr_ips = np.corrcoef(naive_ctr, gam)[0, 1], np.corrcoef(ips, gam)[0, 1]
print(f"relevance recovery: naive CTR corr {corr_naive:.3f} (scale {naive_ctr.mean() / gam.mean():.2f}x), IPS corr {corr_ips:.3f} (scale {ips.mean() / gam.mean():.2f}x)")

# 4. RankNet / LambdaRank gradient for one list, and the factorization-machine identity.
s = torch.tensor([0.5, 1.2, -0.3, 0.8]); rel = torch.tensor([3., 0., 1., 2.])
def dcg(order, rel): return sum((2 ** rel[j] - 1) / math.log2(r + 2) for r, j in enumerate(order))
order = torch.argsort(-s).tolist(); idcg = dcg(torch.argsort(-rel).tolist(), rel)
lam = torch.zeros(4)
for i in range(4):
    for j in range(4):
        if rel[i] > rel[j]:
            sw = order.copy(); a, b = sw.index(i), sw.index(j); sw[a], sw[b] = sw[b], sw[a]
            dn = abs(dcg(sw, rel) - dcg(order, rel)) / idcg; g = torch.sigmoid(-(s[i] - s[j])) * dn
            lam[i] += g; lam[j] -= g
print("LambdaRank ascent directions:", lam.numpy().round(4), "(most relevant item, currently ranked 3rd, gets the largest push)")
x = torch.randn(30); Vf = torch.randn(30, 8)
brute = sum((Vf[i] @ Vf[j]) * x[i] * x[j] for i in range(30) for j in range(i + 1, 30))
fast = 0.5 * (((Vf * x[:, None]).sum(0) ** 2).sum() - ((Vf * x[:, None]) ** 2).sum())
print(f"FM pairwise term: brute {brute.item():.6f}, O(kn) identity {fast.item():.6f}")

# 5. Sampled vs full metrics can rank models differently. Each model places the held-out positive at some rank among nI items.
def place(rank_sampler):
    scores = np.zeros((nU, nI)); pos = []
    for u in range(nU):
        r = rank_sampler(); perm = rng.permutation(nI); p = perm[r]
        scores[u, perm] = -np.arange(nI); pos.append((u, p))                     # item perm[j] gets the j-th best score
    return scores, pos
def hit_full(scores, pos, K=10): return np.mean([(scores[u] > scores[u, p]).sum() < K for u, p in pos])
def hit_sampled(scores, pos, n_neg=100, K=10):
    out = []
    for u, p in pos:
        neg = rng.choice(np.setdiff1d(np.arange(nI), [p]), n_neg, replace=False); out.append((scores[u, neg] > scores[u, p]).sum() < K)
    return np.mean(out)
sA, posA = place(lambda: rng.integers(0, 10) if rng.random() < 0.3 else rng.integers(0, nI))   # A: precise top 30% of the time, else random
sB, posB = place(lambda: rng.integers(10, 80))                                                   # B: always good, never top-10
for name, (sc, pos) in (("A (sometimes exact, otherwise random)", (sA, posA)), ("B (always near the top, never in it)", (sB, posB))):
    print(f"model {name}: HR@10 full ranking {hit_full(sc, pos):.3f}, sampled with 100 negatives {hit_sampled(sc, pos):.3f}")
```

**Measured results.** These are from one run on a CPU (the laboratory takes about 8 seconds). ALS with rank 16 and $\lambda=1$ decreased its objective monotonically and reached a test RMSE of 0.695 on unobserved entries, against 1.123 for predicting zero and a noise floor of 0.5. With 10 iterations from a small initialization (scale 0.1), a preliminary run reached only 1.10. The factors stay near the saddle at zero for several sweeps, so the number of iterations and the initialization scale matter. In the implicit-feedback simulation, exposures were drawn in proportion to a Zipf popularity, and clicks required high true affinity. The in-batch two-tower model without logQ correction placed only 2% of its recommendations among the 50 most frequent items and reached Recall@20 of 0.015. With the correction, the share was 9% and recall 0.029. Both were far below the most-popular baseline's 0.197. That is a second lesson. When the logged test interactions are themselves produced by popularity-driven exposure, popularity is very hard to beat on offline recall, and the offline metric partly measures the logging policy rather than user preference. In the position-bias simulation, the naive per-item CTR correlated 0.898 with true relevance and underestimated it by half. IPS weighting with the true examination propensities recovered relevance with correlation 0.999 and the correct scale (1.01). The LambdaRank gradients pushed the most relevant item, ranked third, upward (+0.29) and the irrelevant item ranked first downward (−0.37). The factorization-machine identity matched the brute-force pairwise sum to float32 rounding. Finally, two synthetic models ranked oppositely under full and sampled evaluation. Model A, which places the positive in the top 10 30% of the time and randomly otherwise, had full HR@10 of 0.320 but sampled HR@10 of 0.378. Model B, which always places it between ranks 10 and 80 of 1,000, had full HR@10 of 0 but sampled HR@10 of 0.950.

## Interview questions with model answers

**"How do you handle implicit feedback?"** Treat unobserved entries as weak negatives with low confidence (weighted MF), or optimize pairwise rankings of observed over sampled unobserved items (BPR). Remember that missing data are not random: exposure determines what could be observed.

**"Why does a two-tower model trained with in-batch negatives over-penalize popular items, and how do you fix it?"** Popular items appear as negatives in proportion to their frequency, so the sampled softmax is biased toward suppressing them. Subtract $\log Q(j)$, the item's sampling probability, from its logit.

**"How do you remove position bias from click data?"** Model clicks as examination times relevance. Estimate examination propensities by position from randomized or interleaved traffic. Then train with inverse-propensity weights, or include position as a feature that is neutralized at serving.

**"Your offline NDCG improved but the A/B test was flat. Why?"** Offline data come from the old policy's exposures. Offline metrics may not reflect the business objective. Sampled metrics can be inconsistent. There may be training–serving skew or novelty effects. The improvement may sit in items that retrieval rarely surfaces.

**"How do you recommend new items?"** Give the item tower content encoders so that embeddings exist without interactions, add explicit exploration exposure, and use bandit-style uncertainty to learn quickly.

**"Design a recommender for a video platform."** Define objectives and guardrails. Then describe multi-source retrieval with two-tower models and ANN search, multi-task ranking with feature interactions and calibrated outputs, re-ranking for diversity and policy, logging with propensities, exploration, a feature store with consistency between training and serving, evaluation offline with temporal splits and online with A/B tests, and capacity estimates.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Recommendation is a large part of applied-science interviews at companies with consumer products; system-design questions are treated in a separate handbook, so these focus on the modelling and evaluation issues that come up in ML-depth rounds.

**Q1 (math). "Derive the alternating-least-squares update for matrix factorization, and the weighted version for implicit feedback."** Model the rating matrix as $R\approx UV^\top$ with user factors $u_i$ and item factors $v_j$, minimizing $\sum_{(i,j)\in\Omega}(r_{ij}-u_i^\top v_j)^2+\lambda(\Vert U\Vert^2+\Vert V\Vert^2)$. With $V$ fixed, the problem separates into one ridge regression per user, with solution $u_i=(V_{\Omega_i}^\top V_{\Omega_i}+\lambda I)^{-1}V_{\Omega_i}^\top r_{i,\Omega_i}$ over the items the user rated; then items are updated with users fixed, and the two steps alternate, each decreasing the objective. For implicit feedback (clicks, plays), Hu, Koren, and Volinsky (2008) treat every user–item pair as an observation with preference $p_{ij}=\mathbb{1}[r_{ij}>0]$ and confidence $c_{ij}=1+\alpha r_{ij}$, minimizing $\sum_{i,j}c_{ij}(p_{ij}-u_i^\top v_j)^2$ over all pairs. The update becomes $u_i=(V^\top C_iV+\lambda I)^{-1}V^\top C_ip_i$, and the trick that makes it affordable is $V^\top C_iV=V^\top V+V^\top(C_i-I)V$, where $V^\top V$ is shared by all users and $C_i-I$ is non-zero only on the items the user interacted with.

**Q2 (math). "Why does a two-tower model trained with in-batch negatives need a log-$`Q`$ correction?"** With in-batch negatives, items appear as negatives in proportion to how often they appear in the training batches, that is, to their popularity $q_j$. The sampled softmax then estimates a distribution biased against popular items: the logits it learns approximate $s(x,j)-\log q_j$ plus a constant, rather than $s(x,j)$. Yi et al. (2019) correct this by subtracting $\log q_j$ from each logit during training, $s(x,j)-\log q_j$, which makes the sampled softmax a consistent estimator of the full softmax; $q_j$ is estimated by streaming frequency counts. Without the correction, popular items are over-penalized and the retrieval favours niche items; with it, the scores at serving time, computed without the correction, rank items by the full-softmax model. The same correction appears in word2vec's negative sampling analysis and in any contrastive training with non-uniform negatives. In the laboratory's toy problem with 20 items whose popularity varies by a factor of about 55, the learned scores without correction have errors with standard deviation $1.25$, almost perfectly anti-correlated with log popularity; with the correction the standard deviation falls to $0.075$. Items that are almost never sampled as negatives remain poorly estimated even with the correction, because their corrections are large and noisy, which is why the frequency estimates are smoothed in practice.

**Q3 (stats). "Why can metrics computed with sampled negatives mislead?"** Evaluating recall@$`k`$ or NDCG by ranking the held-out item among, say, 100 randomly sampled items instead of the whole catalogue was common, but Krichene and Rendle (2020) showed that sampled metrics are inconsistent with the full metrics: they can reverse the ranking of two models, because a model that places the true item at rank 50 among a million items looks perfect against 100 random negatives, while models that differ in the top few positions of the full ranking are indistinguishable. Sampled metrics also become insensitive to $k$, since with few negatives most models put the target in the top 10. Either evaluate against the full catalogue, which is feasible with approximate nearest-neighbour search, or apply corrections for sampling. The broader lesson for offline evaluation of recommenders is that it measures agreement with logged behaviour produced by the previous system, so the offline–online gap (the short questions above) is expected.

**Q4 (depth). "Why must predicted click-through rates be calibrated in ads ranking, not just well-ordered?"** In an auction, an ad's rank and price depend on the expected value of showing it, typically bid times predicted click probability ($b\cdot\mathrm{pCTR}$), and the price paid depends on the next competitor's expected value. Ranking ads by $b\cdot\mathrm{pCTR}$ requires pCTR values that are correct in absolute terms, since a model that doubles every pCTR leaves the ordering of ads with equal bids unchanged but changes rankings between ads with different bids and overcharges advertisers. AUC is therefore insufficient; calibration, measured by the ratio of predicted to observed clicks overall and by segment, and log loss are the primary metrics. Calibration drifts because of distribution shifts, negative downsampling during training (which requires the correction of Chapter 7, Q5), and feedback loops, so production systems apply and monitor post-hoc calibration layers per segment.

**Q5 (math). "How large is an embedding table for a billion users, and what does the hashing trick cost?"** One billion users with 64-dimensional float32 embeddings take $10^9\times64\times4=256$ GB, before optimizer state, which with Adam triples it; such tables are sharded across many machines (model parallelism for embeddings) and often use lower-precision storage or row-wise adaptive optimizers. The hashing trick maps IDs into a fixed number $m$ of buckets with a hash function; with $n$ IDs and $m$ buckets, the expected fraction of IDs sharing a bucket with at least one other is about $1-e^{-n/m}$, so with $n=m$ about 63% collide and with $m=10n$ about 10%. Collisions force unrelated users to share an embedding, which hurts frequent users most because their signals are mixed with others'. Remedies include multiple hash functions whose embeddings are combined (reducing the chance that two IDs collide in all of them), larger tables for frequent IDs and hashing only for the long tail, and compositional embeddings (quotient–remainder tricks).

**Q6 (depth). "How do feedback loops distort a recommender, and what do you do about them?"** The system decides what users see, and its training data consist of reactions to what it showed, so its errors reinforce themselves: items it under-recommends receive few interactions, which confirms the low estimates; popular items become more popular (popularity bias); and users' measured preferences narrow towards what was shown. Effects include degraded discovery of new items, homogenization across users, and offline metrics that look stable while the system drifts. Countermeasures are exploration (a small share of traffic for randomized or uncertainty-driven recommendations, Chapter 31), logging propensities so that counterfactual estimators can correct for exposure (Chapter 31, Q5), debiasing training with inverse-propensity weights, explicit diversity and novelty objectives, and long-term A/B tests that measure retention rather than immediate clicks, since short-term engagement metrics can reward the loop.

```python
# Checks for the interview answers of this section.
import numpy as np, torch
rng = np.random.default_rng(0)

# Q1: the ALS user update equals the minimizer of the per-user ridge problem; implicit-feedback identity.
n_items, k, lam = 50, 4, 0.1; V = rng.standard_normal((n_items, k)); rated = rng.choice(n_items, 12, replace=False); r = rng.standard_normal(12)
u = np.linalg.solve(V[rated].T @ V[rated] + lam * np.eye(k), V[rated].T @ r)
g = -2 * V[rated].T @ (r - V[rated] @ u) + 2 * lam * u; print("Q1 gradient at the ALS update:", np.abs(g).max())
c = np.ones(n_items); c[rated] += 40 * np.abs(r); p = np.zeros(n_items); p[rated] = 1
lhs = V.T @ np.diag(c) @ V; rhs = V.T @ V + V[rated].T @ np.diag(c[rated] - 1) @ V[rated]; print("Q1 V^T C V identity error:", np.abs(lhs - rhs).max())

# Q2: negatives drawn by popularity bias the learned scores; the log-Q correction removes most of the bias.
torch.manual_seed(0); n = 20; true = torch.randn(n)
pop = torch.softmax(torch.linspace(-2, 2, n)[torch.randperm(n)], 0)       # popularity spread over a factor of about 55
for correct in (False, True):
    s = torch.zeros(n, requires_grad=True); opt = torch.optim.Adam([s], 0.02)
    for _ in range(4000):
        pos = torch.multinomial(torch.softmax(true, 0), 128, replacement=True)            # positives from the true preferences
        negs = torch.multinomial(pop, 128 * 64, replacement=True).view(128, 64)            # negatives sampled by popularity
        cand = torch.cat([pos[:, None], negs], 1); logits = s[cand] - (torch.log(pop[cand]) if correct else 0)
        loss = torch.nn.functional.cross_entropy(logits, torch.zeros(128, dtype=torch.long)); opt.zero_grad(); loss.backward(); opt.step()
    err = (s - s.mean()).detach() - (true - true.mean())
    print(f"Q2 log-Q correction={correct}: sd of score error {err.std().item():.3f}, correlation with log popularity {np.corrcoef(err.numpy(), torch.log(pop).numpy())[0, 1]:+.2f}")

# Q3: a model ranking the target 50th of a million looks perfect against 100 sampled negatives.
N = 1_000_000; rank_full = 50; trials = 10000
hits = np.mean([(rng.choice(N - 1, 100, replace=False) < rank_full - 1).sum() == 0 for _ in range(trials)])
print(f"Q3 P(target ranks first among 100 random negatives | full rank 50) = {hits:.4f}")

# Q5: memory and hashing collisions.
print(f"Q5 table size {1e9 * 64 * 4 / 1e9:.0f} GB")
for ratio in (1, 10):
    m = 100_000 * ratio; ids = rng.integers(0, m, 100_000); counts = np.bincount(ids, minlength=m)
    print(f"Q5 m = {ratio} n: colliding fraction {np.mean(counts[ids] > 1):.3f}, approximation 1 - exp(-n/m) = {1 - np.exp(-1 / ratio):.3f}")
```

**Q7 (math). "You train a two-tower model with sampled softmax, only four negatives per positive, and the logQ correction. Is the learned score biased because there are so few negatives?"** Not at the population optimum. Given the multiset of $k+1$ candidates, the posterior probability that candidate $j$ is the positive is proportional to $p(x_j)/Q(x_j)$, because the other factors $\prod Q$ are common. The corrected sampled-softmax loss is the log loss of a softmax over candidates with logits $s_x-\log(kQ(x))$, and the log loss is minimised by the true posterior, so the optimum is $s_x=\log p(x)+c$ for any $k$. In the laboratory the exact expected loss for $k=1,2,4,6$ was minimised at $p$ to four decimals. What $k$ does change is the variance of the gradient (few negatives give noisy estimates of the normaliser, so learning is slower), and, for a shared model with limited capacity, how errors are traded across users. The argument also needs the negatives to be independent of the positive, $Q$ to be the actual sampling distribution (a lagging frequency estimate breaks it), and accidental hits not to be masked. A follow-up asks what happens without the correction: the optimum becomes $\log(p/Q)$, the pointwise mutual information, again for every $k$.

**Q8 (stats). "An offline IPS estimate says the new ranker is 20% better, with a confidence interval from 5% to 40%. How do you make the estimate usable?"** First, look at the weights: the effective sample size $(\sum w)^2/\sum w^2$ and the largest weights tell whether a few logged events dominate. In the laboratory, a sharper target policy left 245 effective events out of 3,000 and a maximum weight of 109. Second, use estimators with better variance: SNIPS (standard deviation 0.022 against 0.038 for IPS there) and doubly robust estimation with the best reward model available (0.026, with bias $-0.002$, although its reward model alone was biased by $-0.23$). Third, check support: actions the new policy takes that the old one never took cannot be evaluated by any reweighting, and clipping weights trades unbiasedness for variance in a way that should be reported. Fourth, if the policies are too different, the honest answer is an online experiment, or a constrained candidate policy that stays close to the logging policy, plus a change to the logging policy so that future logs carry more exploration.

**Q9 (depth). "Our conversion model has excellent offline AUC on clicked impressions, but ranking by pCTR times pCVR underperforms. Why?"** The CVR model is trained on clicked impressions and used on all candidates, a covariate shift created by the funnel. If the model is misspecified, it fits where clicks are common and extrapolates where they are rare. In the laboratory, a linear CVR model had mean absolute error 0.055 on clicked impressions and 0.618 in a region with few clicks. Diagnose by evaluating calibration of pCVR by bins of pCTR, using any randomised or exploration traffic where clicks were forced or more common. Remedies: a better specified model (squared features reduced the error in that region to 0.019), inverse-pCTR weighting (helps the objective but cannot create information where there are no clicks), entire-space training as in ESMM so that the supervised quantity is the product used for ranking, and exploration that produces clicks in under-served regions.

**Q10 (math). "When does low-rank matrix completion fail, even with the right rank?"** With too few samples (below the $r(n_1+n_2-r)$ degrees of freedom nothing works, and the known sufficient conditions need of order $\mu rn$ times a logarithm); with rows or columns that have no observations (cold-start users and items; under uniform sampling this requires order $n\log n$ observations); with coherent matrices whose information sits in a few entries; with observations that depend on the values (missing not at random), which biases both the fit and its evaluation; and with an algorithm that starts at the saddle at zero with $\lambda$ larger than the top singular value of the observed matrix, where ALS returns zero factors. In the laboratory, recovery went from relative error 10.9 at 1.5 times the degrees of freedom to $1.9\times10^{-3}$ at 2.5 times and $10^{-7}$ at 4 times.

```python
# Checks for Q7 and Q10.
import itertools, numpy as np
p54q = np.array([0.6, 0.3, 0.1]); Q54q = np.array([0.2, 0.3, 0.5]); k54q = 2
# Q7: the posterior that candidate 0 is the positive, by enumeration, equals the softmax of log(p/Q) over the candidates.
worst = 0.0
for cand in itertools.product(range(3), repeat=k54q + 1):
    joint = np.array([p54q[cand[j]] * np.prod([Q54q[cand[l]] for l in range(k54q + 1) if l != j]) for j in range(k54q + 1)])
    soft = np.exp(np.log(p54q / Q54q)[list(cand)]); worst = max(worst, abs(joint[0] / joint.sum() - soft[0] / soft.sum()))
print(f"Q7 largest difference between the Bayes posterior and the corrected softmax: {worst:.1e}")
# Q10: expected number of uniform observations until every one of n rows has one (coupon collector, n H_n).
n54q = 1000; print(f"Q10 coupon collector for n = {n54q} rows: n H_n = {n54q * np.sum(1 / np.arange(1, n54q + 1)):.0f}, n log n = {n54q * np.log(n54q):.0f}")
```

## Exercises

**Exercise 54.1.** Derive the ALS update for a user.

*Solution.* For fixed $Q$, the user's objective is $\Vert r_u-Q_up_u\Vert^2+\lambda\Vert p_u\Vert^2$, a ridge regression. Setting the gradient $-2Q_u^\top(r_u-Q_up_u)+2\lambda p_u$ to zero gives $p_u=(Q_u^\top Q_u+\lambda I)^{-1}Q_u^\top r_u$.

**Exercise 54.2.** Show that the factorization-machine pairwise term can be computed in $O(kn)$.

*Solution.* $\sum_{i< j}\langle v_i,v_j\rangle x_ix_j=\frac12\big(\sum_{i,j}\langle v_ix_i,v_jx_j\rangle-\sum_i\Vert v_ix_i\Vert^2\big)=\frac12\big(\Vert\sum_iv_ix_i\Vert^2-\sum_i\Vert v_ix_i\Vert^2\big)$. Each sum costs $O(kn)$.

**Exercise 54.3.** Under the examination hypothesis with $\theta_1=1$ and $\theta_5=0.3$, item A at position 1 has CTR 0.1 and item B at position 5 has CTR 0.06. Which is more relevant?

*Solution.* $\gamma_A=0.1/1=0.1$ and $\gamma_B=0.06/0.3=0.2$, so B is more relevant despite its lower CTR.

**Exercise 54.4.** Why must logged propensities be recorded at serving time for off-policy evaluation?

*Solution.* IPS weights need the probability that the logging policy chose each logged action. Reconstructing them afterwards from a deterministic or changed policy is impossible or biased. A deterministic policy gives zero propensity to unchosen actions, so they cannot be evaluated at all.

**Exercise 54.5.** Show that $\min_{PQ^\top=X}\tfrac12(\lVert P\rVert_F^2+\lVert Q\rVert_F^2)=\lVert X\rVert_\ast$, and use it to say what the regularised factorisation does to the singular values of a fully observed matrix.

*Solution.* For any factorisation, with $X=U\Sigma V^\top$, $\lVert X\rVert_\ast=\mathrm{tr}(U^\top PQ^\top V)=\langle P^\top U,Q^\top V\rangle\le\lVert P\rVert_F\lVert Q\rVert_F\le\tfrac12(\lVert P\rVert_F^2+\lVert Q\rVert_F^2)$, since $U$ and $V$ have orthonormal columns. The balanced factors $U\Sigma^{1/2}$ and $V\Sigma^{1/2}$ attain equality. Hence $\lVert M-PQ^\top\rVert_F^2+\lambda(\lVert P\rVert_F^2+\lVert Q\rVert_F^2)$ has the minimisers of $\lVert M-X\rVert_F^2+2\lambda\lVert X\rVert_\ast$, whose solution keeps the singular vectors of $M$ and replaces each singular value $\sigma$ by $(\sigma-\lambda)^+$.

**Exercise 54.6.** Derive the bias of the doubly robust estimator of the full-matrix risk when both the propensities $\hat P$ and the imputed errors $\hat e$ are wrong.

*Solution.* $\mathbb E[\hat e+O(e-\hat e)/\hat P]=\hat e+P(e-\hat e)/\hat P$, so the bias for one pair is $\hat e-e+P(e-\hat e)/\hat P=(e-\hat e)(P-\hat P)/\hat P$. Averaging over pairs gives $\frac1N\sum(P-\hat P)(e-\hat e)/\hat P$, which is zero if either factor is zero for every pair.

**Exercise 54.7.** Two items have quality 1 and embedding similarity $c$. Under the DPP with $L=K$, compare the unnormalised probability of selecting both with that of selecting either alone. What happens as $c\to1$?

*Solution.* $\det L_{\lbrace i\rbrace}=1$ for each singleton and $\det L_{\lbrace i,j\rbrace}=1-c^2$ for the pair. As $c\to1$ the pair's weight goes to zero: two copies of the same item are never selected together, while independent sampling would select the pair with the product of the singleton probabilities.

**Exercise 54.8.** A log contains 1,000 events. The target policy assigns weight 10 to 50 of them and weight 0.5 to the rest. Compute the effective sample size and explain what it means for an IPS estimate.

*Solution.* $\sum w=500+475=975$ and $\sum w^2=5000+237.5=5237.5$, so the ESS is $975^2/5237.5\approx181$. The estimate has roughly the variance of an average over 181 independent events, and it is dominated by the 50 events with weight 10, so their rewards determine the answer.

**Exercise 54.9.** An evaluation dashboard reports better sampled HitRate@10 after the negative sampling rule changes from 100 unique uniform items to 100 slots drawn from popular items with replacement. Can you attribute the increase to the new retriever?

*Solution.* Re-evaluate the old and new retrievers against the same candidate population, preferably the full set of eligible items. If sampling is unavoidable, hold the proposal, deduplication policy, candidate size, positive set and ranking tie rule fixed. The new sampler can change which candidates outrank a positive and how many repeated slots are counted. A score change across those two protocols combines a model change with a change in what was measured.

## Fundamentals and follow-up

### Recommendation and denominators

**Fundamentals.** A ranking shows five items and only one relevant item appears, in third place. What are precision at five and reciprocal rank?

**Follow-up.** An offline recommender compares against historical clicks, but the incumbent shows only popular items. Explain why a candidate recommending a previously hidden item gets weak evaluation, then design a data collection fix.

### Worked solutions

**Fundamentals.** Precision at five is $1/5$. Reciprocal rank is the inverse of the position of the first relevant item, $1/3$.

**Follow-up.** A missing click on a never-shown item gives no direct evidence of rejection. Collect randomized exposure for a defined traffic subset, log assignment probabilities, and compare on supported actions. For an outcome such as long-term retention, randomize at user level and preserve the original assignment when computing uncertainty.

## Further reading

Koren, Bell, and Volinsky, "Matrix factorization techniques for recommender systems" (IEEE Computer 2009). Hu, Koren, and Volinsky, "Collaborative filtering for implicit feedback datasets" (ICDM 2008). Rendle et al., "BPR" (UAI 2009). Rendle, "Factorization machines" (ICDM 2010). Covington, Adams, and Sargin, "Deep neural networks for YouTube recommendations" (RecSys 2016). Yi et al., "Sampling-bias-corrected neural modeling for large corpus item recommendations" (RecSys 2019). Cheng et al., "Wide & deep learning" (2016). Wang et al., "DCN V2" (2021). Naumov et al., "DLRM" (2019). Ma et al., "MMoE" (KDD 2018). Kang and McAuley, "SASRec" (ICDM 2018). Rajput et al., "Recommender systems with generative retrieval" (NeurIPS 2023). Zhai et al., "Actions speak louder than words" (HSTU, ICML 2024). Burges, "From RankNet to LambdaRank to LambdaMART" (2010). Joachims, Swaminathan, and Schnabel, "Unbiased learning-to-rank with biased feedback" (WSDM 2017). Chen et al., "Top-K off-policy correction for a REINFORCE recommender system" (WSDM 2019). Krichene and Rendle, "On sampled metrics for item recommendation" (KDD 2020). Rendle et al., "Neural collaborative filtering vs. matrix factorization revisited" (RecSys 2020). Steck, "Embarrassingly shallow autoencoders" (WWW 2019). Chapter 31 covers bandits and off-policy evaluation, and Chapter 34 covers retrieval.

For the theory part: Candès and Recht, "Exact matrix completion via convex optimization" ([arXiv:0805.4471](https://arxiv.org/abs/0805.4471)); Jain, Netrapalli and Sanghavi, "Low-rank matrix completion using alternating minimization" ([arXiv:1212.0467](https://arxiv.org/abs/1212.0467)); Schnabel et al., "Recommendations as treatments" ([arXiv:1602.05352](https://arxiv.org/abs/1602.05352)); Dudík, Langford and Li, "Doubly robust policy evaluation and learning" ([arXiv:1103.4601](https://arxiv.org/abs/1103.4601)); Swaminathan et al., "Off-policy evaluation for slate recommendation" ([arXiv:1605.04812](https://arxiv.org/abs/1605.04812)); Chen et al., "Top-K off-policy correction for a REINFORCE recommender system" ([arXiv:1812.02353](https://arxiv.org/abs/1812.02353)); Rendle, "Item recommendation from implicit feedback" ([arXiv:2101.08769](https://arxiv.org/abs/2101.08769)); Rendle et al., "Revisiting the performance of iALS" ([arXiv:2110.14037](https://arxiv.org/abs/2110.14037)) and "Neural collaborative filtering vs. matrix factorization revisited" ([arXiv:2005.09683](https://arxiv.org/abs/2005.09683)); Dacrema et al., "Are we really making much progress?" ([arXiv:1907.06902](https://arxiv.org/abs/1907.06902)); Steck, "Embarrassingly shallow autoencoders" ([arXiv:1905.03375](https://arxiv.org/abs/1905.03375)); Ma et al., "Entire space multi-task model" ([arXiv:1804.07931](https://arxiv.org/abs/1804.07931)); Chaney, Stewart and Engelhardt, "How algorithmic confounding in recommendation systems increases homogeneity" ([arXiv:1710.11214](https://arxiv.org/abs/1710.11214)); Jiang et al., "Degenerate feedback loops in recommender systems" ([arXiv:1902.10730](https://arxiv.org/abs/1902.10730)); Chen, Zhang and Zhou, "Fast greedy MAP inference for determinantal point process" ([arXiv:1709.05135](https://arxiv.org/abs/1709.05135)); Rajput et al., "Recommender systems with generative retrieval" ([arXiv:2305.05065](https://arxiv.org/abs/2305.05065)); Singh et al., "Better generalization with semantic IDs" ([arXiv:2306.08121](https://arxiv.org/abs/2306.08121)); Zhai et al., HSTU ([arXiv:2402.17152](https://arxiv.org/abs/2402.17152)); Zhang et al., Wukong ([arXiv:2403.02545](https://arxiv.org/abs/2403.02545)); Deng et al., OneRec ([arXiv:2502.18965](https://arxiv.org/abs/2502.18965)); Guo et al., "On the embedding collapse when scaling up recommendation models" ([arXiv:2310.04400](https://arxiv.org/abs/2310.04400)); Hou et al., "A survey on generative recommendation" ([arXiv:2510.27157](https://arxiv.org/abs/2510.27157)). The 2023–2025 papers were read at the level of their abstracts; their numbers are the authors' reports.
