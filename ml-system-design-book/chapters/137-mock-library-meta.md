# Meta-style system-design mocks

A feed request can draw candidates from friends, from similar items, and from what the person just watched. When one source slows down or goes missing, the feed may still return on time. Its available choices have changed, though, and the effect can differ by user.

The handbook mocks follow these decisions through retrieval, ranking, feedback and experiments. Start by stating what the current request needs and which parts of the design can fall back without changing that promise.

| Mock | Prompt | Related chapters |
|---|---|---|
| 1 | Global feed and short-video recommendation | Chapters 54, 78 |
| 2 | Ads ranking, auction and budget pacing | Chapter 80 |
| 3 | Real-time feature, embedding and user-state platform | Chapters 72, 73 |
| 4 | Graph-based recommendation and social discovery | Chapters 49, 83 |
| 5 | Real-time personalisation and continual learning | Chapters 75, 78 |
| 6 | Experimentation platform for feed, ads and social systems | Chapters 4, 96 |

## Meta System Design Track

This track emphasizes high-scale recommendation, feeds, ads, graph signals, embeddings, feature systems, experimentation, and real-time personalization. The key challenge is the closed-loop nature of ranking systems whose policies affect users, creators, inventory, and future training data.

## Mock 1: Design a Global Feed / Reels Recommendation System

Assume the interviewer asks: “Design the recommendation system for a global Feed/Reels-like product serving billions of users. The system must retrieve and rank personalized content from an enormous corpus under tight latency, react quickly to new user activity and new content, optimize long-term user value rather than clicks alone, and avoid self-reinforcing feedback loops.” The wrong framing is:

**train a ranking model**

The correct framing is:

**Candidate Generation → Filtering → Pre-ranking → Ranking → Slate Construction → Feedback → Training**

The first principle I would state is:

**Recommendation is a closed-loop decision system, not an IID prediction problem.**

The ranking policy determines what users see, which determines what labels exist for future training.

**Start from the product objective.** I would begin: “I would first clarify whether the objective is immediate engagement, session utility, retention, creator ecosystem health, or some weighted combination, because optimizing raw click or watch time directly can create pathological behavior.” A simplistic objective: $\max P(\mathrm{click})$ is almost certainly insufficient. A better conceptual objective is:

```math
\max E[ U_{\mathrm{user}} + \lambda_1 U_{\mathrm{creator}} + \lambda_2 U_{\mathrm{ecosystem}} ]
```

subject to: safety, latency, diversity, policy, integrity, business constraints. For a video product, predicted signals might include:

```math
p_{\text{watch30s}}, \quad E[\text{watch time}], \quad p_{\text{like}}, \quad p_{\text{share}}, \quad p_{\text{follow}}, \quad p_{\text{hide}}, \quad p_{\text{report}}
```

The ranking score is not necessarily one probability.

**Multi-objective ranking.** Conceptually:

```math
\mathrm{Score}(i,u,c) = \sum_k w_k \hat y_k(u,i,c)
```

where:

u = user, i = item, c = context. Positive objectives:

watch time, meaningful interaction, follow, save, share. Negative objectives: hide, skip, report, regret. But the final policy may use constraints rather than one scalar. For example:

```math
P(\text{integrity violation})< \tau
```

Do not compensate a serious safety violation with high engagement.

**Scale assumptions.** Make explicit assumptions. Suppose 3B monthly users, 1B daily users. Peak feed requests: 5M requests/s. Content corpus: $10^{11}$ historical posts/videos, with perhaps $10^8$ recently active/recommendable items. Per request, return 20-50 ranked items. p99 latency: <200ms for server-side recommendation budget. These numbers are illustrative; what matters is reasoning from them.

**Why exhaustive scoring is impossible.** If $10^8$ eligible recent items and 5M requests/s, full scoring would require $5\times10^{14}$ item-user scores/s. Impossible. Therefore architecture must aggressively reduce candidate set.

**High-level serving architecture.**

```text
User Request
     |
     v
Request Context / User State
     |
     +-----------------------------+
     |                             |
     v                             v
Candidate Source A             Candidate Source B
social graph                   embedding ANN
     |                             |
     +-------------+---------------+
                   |
            Candidate Union
                   |
             dedup / policy
                   |
                   v
              Pre-ranker
             ~1K -> ~200
                   |
                   v
            Heavy Ranker
             ~200 -> ~50
                   |
                   v
          Slate / Diversity Layer
                   |
                   v
              Feed Response
                   |
                   v
              Event Logging
                   |
                   v
     Streaming + Offline Training
```

A strong answer explicitly separates retrieval from ranking.

**Candidate-generation sources.** I would use multiple sources because one retrieval method creates narrow recommendations. Possible sources: social graph, follow graph, recent creator activity, two-tower ANN retrieval, user-to-item collaborative filtering, item-to-item similarity, topic/interest retrieval, trending/popularity, fresh-content exploration, geographic/language sources. Candidate generation is a portfolio.

**Why not just use nearest-neighbor embeddings?** Because pure ANN retrieval can create: representation blind spots, popularity collapse, poor freshness, limited social/contextual reasoning. Graph-based candidates may recover content from strong relationships. Fresh-content source handles items without mature embeddings/interactions. Trending source captures global events. Diversity starts at retrieval.

**Retrieval budget.** Suppose sources produce: social: 500. ANN: 1000. item-to-item: 500. trending: 200. exploration: 100. Total 2300 before deduplication. After overlap: perhaps 1500 unique candidates. Then pre-rank to 200-300. Heavy-rank: 50-100. Serve: 20-30. These stage sizes are design parameters tuned against quality and latency.

**Two-tower retrieval.** User encoder: $q_u=f_\theta(u,\mathrm{context})$ Item encoder: $v_i=g_\phi(i)$. Similarity: $s(u,i)=q_u^\top v_i$. Item vectors can be indexed in ANN. This enables retrieval over millions/billions of items.

**Why item embeddings are precomputable.** For most items, representation changes less frequently than user state. Precompute: $v_i$. User vector: $q_u$ computed per request or incrementally maintained. Then ANN query is fast. But new content still needs immediate embeddings.

**Fresh content cold start.** A newly uploaded Reel has: zero engagement. If retrieval relies only on collaborative signals: it is invisible. Use content features: video encoder, caption/text, audio, creator embedding, language, topic. Generate initial: $v_i$ immediately. Then update as interactions arrive. This is one of the most common recommendation interview questions.

**New-user cold start.** New user has no history. Use: explicit follows, locale/language, onboarding interests, context, population priors, safe exploration. As interactions accumulate: transition toward personalized state. Cold start should be an explicit path, not a failure case.

**User representation freshness.** Suppose user just watched: 10 football clips in a row. A daily embedding update is too slow. Maintain short-term state: recent interactions, current session, current query/topic. Long-term state: months of preferences. Representation:

```math
u= f( u_{\text{long}}, u_{\text{session}}, \mathrm{context} )
```

This captures intent shift.

**Long-term versus short-term interests.** Long-term: music, sports, friends. Short-term: currently researching Rome travel. If the model overweights long-term history: slow to adapt. If it overweights session: unstable. Architecturally maintain both rather than forcing one embedding to represent everything.

**Streaming event pipeline.** User events: impression, watch, skip, like, share, comment, follow, hide, report. Flow:

```text
client event
    |
    v
event ingestion
    |
    +--> streaming feature updates
    |
    +--> durable event log
    |
    +--> offline warehouse/lake
```

Fresh signals need streaming path. Historical training needs durable path.

**Event-time versus processing-time.** Mobile events may arrive late or out of order. Store: event time and: ingestion time. For features like $`\text{watch-count}_{1h}`$, event-time semantics matter. Use watermarking/late-event handling. Otherwise user state becomes inconsistent.

**Feature system.** Online features: recent watches, recent skips, current session length, time since last interaction, creator fatigue, local time. Offline features: long-term topic affinity, historical creator interaction, user embeddings. Need:

**online/offline feature consistency**

to avoid training-serving skew.

**Point-in-time correctness.** Training row at t must only use information known at t. If future engagement stats leak into item features: offline metrics become inflated. Feature joins require as-of timestamps. This is one of the most important practical ML-system details.

**Feature freshness SLOs.** Different features have different required freshness. Session interaction: seconds. Creator follow: seconds/minutes. Historical preference: hours. Demographic/static profile: days. Do not force all features through one expensive real-time pipeline. Classify by freshness requirement.

**Pre-ranker.** Thousands of candidates are still too many for expensive transformer/cross-feature model. Use cheap model: small DNN, GBDT, shallow interaction model. Goal: high recall of top heavy-ranker candidates. Metric is not final ranking NDCG only. Measure:

```math
\mathrm{Recall}@K_{\text{heavy-ranker winners}}
```

The pre-ranker should rarely remove truly strong candidates.

**Heavy ranker.** Now score: 200 candidates. Can use richer: user sequence encoding, cross features, creator history, content features, interaction features. Possibly transformer-based sequential recommendation. This stage gets most ranking compute.

**Sequential user modeling.** Instead of bag-of-interactions: $x_1,x_2,\ldots,x_T$ feed recent sequence into Transformer. Attention lets model infer: current interest, topic transitions, fatigue. But T must be bounded. Long histories need summarization/hierarchical representations.

**Candidate-conditioned attention.** Heavy ranker can ask: which past interactions are relevant to candidate i? This is more expressive than one fixed user vector. For candidate football video: attend to sports history. For music: attend to music history. Cost: candidate × history interaction. Use only late stage.

**Multi-task model.** Shared backbone predicts:

```math
\hat p_{\mathrm{like}}, \hat p_{\mathrm{share}}, \hat p_{\mathrm{skip}}, \hat t_{\mathrm{watch}}, \ldots
```

Advantages: shared representations, more supervision. But task gradients can conflict. Monitor: per-task loss, gradient magnitudes, segment performance. Negative transfer is possible.

**Watch-time objective.** Predicting expected watch time can overfavor long videos. Could normalize by: video length, completion rate, satisfaction signals. Example:

```math
\mathrm{WatchFraction}= \frac{\mathrm{WatchTime}}{\mathrm{Duration}}
```

But that also has biases. No single engagement metric is perfect. This is why product objective design matters.

**Skip signal.** A rapid skip is informative. But not every short watch means dislike: maybe clip itself is short. Use context. Define dwell/watch relative to duration. Combine explicit negative feedback such as “not interested.”

**Long-term satisfaction.** Clicks/watch time may maximize short-term engagement but hurt retention. Potential label: return probability, session satisfaction survey, next-day engagement. But delayed labels make training harder. A mature system may use multi-horizon objective:

```math
U= w_1U_{\text{session}} + w_2U_{\text{day}} + w_3U_{\text{long}}
```

**Delayed labels.** Like/share immediate. Retention: days. Need training pipeline with maturation windows. Do not label recent users as non-retained before outcome window expires. For delayed signals: join later. Different tasks can have different label maturity.

**Impression logging is mandatory.** For every displayed item log: user/context, candidate IDs, rank scores, model versions, position, retrieval source, final slate. Without impressions you cannot correctly interpret clicks/skips. Positive-only logs are useless for unbiased training.

**Exposure bias.** We observe engagement only on shown items. Unshown items have: unknown outcome. Do not treat them as negatives. Policy determines observed labels. This is the central recommendation feedback-loop issue.

**Position bias.** Top item receives more attention. Observed click:

```math
P(\mathrm{click}) = P(\mathrm{examine}|\mathrm{position}) P(\mathrm{click}|\mathrm{examine},\mathrm{item})
```

A lower-ranked item may have low CTR due to exposure. Training directly on click can reinforce top positions. Use: randomization, position features, propensity correction, causal modeling.

**Logged propensities.** When randomized/exploratory ranking is used, record: $\mu(a|x)$ or position/item assignment probability. Then offline evaluation can use IPS/DR methods. Same principles from earlier feedback-loop mock apply here.

**Exploration.** Without exploration: new items may never get exposure, router/ranker cannot learn counterfactuals. Reserve controlled exploration among plausible content. Exploration is not random garbage. First apply: policy, quality, relevance filters. Then randomize within safe set.

**Exploration budget.** For example 1-5% of feed slots could come from exploration sources. Exact number is product dependent. Explore: new creators, uncertain items, underexposed topics. Monitor user cost.

**Exploration value.** Unknown item is not bad item. If all unknowns receive low predicted score: system freezes around incumbents. Use uncertainty bonus: $\mathrm{Score}' = \hat U + \beta \sigma$. Or explicit explore bucket. This supports ecosystem discovery.

**Creator fairness / ecosystem health.** Recommendation policy changes creator exposure. If winner-take-all dynamics become too strong: content supply can deteriorate. Track: creator exposure distribution, new-creator reach, concentration. Maybe enforce ecosystem constraints. This is beyond user CTR.

**Exposure concentration.** Metrics: Gini coefficient, HHI, top-1% share. A rising concentration could indicate feedback collapse. But uniform creator exposure is not necessarily desirable. Use as diagnostic, not standalone objective.

**Diversity.** A feed with 20 nearly identical football videos may have high predicted engagement but poor experience. Slate layer imposes diversity. Possible categories: creator, topic, format, social source. Objective:

```math
\max_{S} \sum_{i\in S}\mathrm{Score}_i - \lambda \mathrm{Redundancy}(S)
```

**Maximum marginal relevance.** Example:

```math
\mathrm{MMR}(i) = \lambda \mathrm{Rel}(i) - (1-\lambda) \max_{j\in S} \mathrm{Sim}(i,j)
```

Greedily build slate. This gives a practical explanation of diversity reranking.

**Creator fatigue.** Even content from favorite creator can become repetitive. Feature: number from creator recently shown/watched. Apply fatigue penalty. This requires session-aware slate/ranking state.

**Content integrity filters.** Before ranking: policy eligibility, blocked creators, privacy visibility, content safety, age restrictions. Critical policy constraints should be deterministic filters. Do not merely add negative rank score. Ineligible content should not enter candidate set.

**Retrieval-time filtering versus rank-time filtering.** Some filters should happen early to save compute: blocked content, privacy. Dynamic context-dependent constraints may happen later. But security/privacy should fail closed. Never rank unauthorized content and hope final filter catches everything.

**Social graph candidates.** For Feed-style product: friends, followed accounts, groups. Graph queries can be expensive at huge degree. Maintain precomputed adjacency/indexes. Recent content fanout strategy matters.

**Fanout-on-write versus fanout-on-read.** When creator posts: fanout-on-write: push candidate to followers' inboxes. Pros: fast reads. Cons: celebrity with 100M followers causes huge write amplification. Fanout-on-read: query creator posts when user opens feed. Pros: no massive push. Cons: higher read compute. Hybrid is typical.

**Hybrid social fanout.** For ordinary users: fanout-on-write. For celebrities/high-degree nodes: fanout-on-read. This is a classic Meta-style system-design trade-off. Strong answer should mention it if social feed is involved.

**Reels differs from Feed.** A short-video surface can be assumed to rely less on the follow graph and more on global content retrieval (a design assumption, not a sourced statement about Meta's systems). Candidate generation then emphasizes embedding ANN, content similarity and behavioural collaborative signals. Clarify the product surface with the interviewer. Same architecture family, different source weights.

**ANN indexing.** Suppose 100M active item embeddings. Dimension: 256. FP16 storage:

```math
100M\times256\times2 \approx51.2\mathrm{GB}
```

Raw vectors alone are manageable across shards. But indexes add overhead. Sharding and replication required for QPS/HA.

**ANN sharding.** Shard by: item ID, language/region, content type, time. Semantic partitioning can reduce search space but risks missing cross-partition items. Often query multiple shards and merge top-k. Need balance: recall, latency, fanout.

**Index freshness.** New video should become retrievable in seconds/minutes. Use: base index - delta/real-time index. Periodically compact. Query both:

```math
\mathrm{Candidates} = \mathrm{ANN}_{\mathrm{base}} \cup \mathrm{ANN}_{\mathrm{delta}}
```

This is a standard freshness pattern.

**Embedding-version migration.** New item encoder produces $v^{(2)}$. User encoder must be compatible. Cannot silently query v2 user against v1 item space unless intentionally aligned. Version: user encoder, item encoder, index. Roll out atomically or maintain dual indexes.

**Dual-index migration.** During transition: build new index v2. Shadow queries. Compare recall/quality. Then route increasing traffic. Keep v1 fallback. This avoids full rebuild cutover risk.

**Item-feature freshness.** Popularity/watch stats update rapidly. Do not rebuild embedding every interaction. Split: static/slow item embedding and: fast scalar features. Heavy ranker combines both. This reduces indexing churn.

**Online feature store capacity.** Suppose 5M QPS. 200 candidates after pre-rank. If ranker fetches 20 remote features/item: $5M\times200\times20 = 20B$ feature reads/s. Impossible naïvely. Need aggressive feature packing/caching/batching/locality.

**Pack item features.** Store frequently used item features together. One lookup returns feature blob. Better: retrieve candidates with key features attached. Push feature computation upstream where possible. Avoid N×remote-RPC explosion.

**Feature locality.** Replicate hot item features close to rankers. User features can be colocated by user shard. Batch multi-get. Cache static embeddings. At Meta scale, network RPC count often dominates. A strong answer notices this.

**Feature vector materialization.** Could pre-materialize: item-side DNN transforms. If ranker has architecture: $h_i=g(\mathrm{itemFeatures})$, and g independent of user: precompute $h_i$. Then online compute only interactions with user. This saves serving FLOPs.

**Candidate source attribution.** Each candidate carries: source IDs. An item can come from multiple sources. Source features may help ranker. But beware model learning: “ANN source always good” instead of item quality. Use source carefully.

**Deduplication.** Same item retrieved through social + ANN + trending. Merge before expensive ranking. Preserve all source metadata. Avoid duplicate display.

**Near-duplicate content.** Different uploads may be same meme/video. Use perceptual hashing/content embeddings. Slate diversity can suppress duplicate variants. This matters in short-form video ecosystems.

**Training examples.** Each impression can generate row: ( user, item, context, position, features, labels ). But a session includes correlated items. Training may need session grouping. Shuffling completely loses sequence structure for sequence models.

**Negative sampling.** Candidate universe huge. For retrieval model, need negatives. Possible: random negatives, in-batch negatives, hard negatives from ANN/ranker. Hard negatives often much more useful. But false negatives exist: unseen item may actually be relevant.

**In-batch negatives.** For user-item pairs in batch: other items act as negatives. Efficient. But popular items may appear as false negatives for other users. Use corrections/large diverse batches.

**Hard-negative mining.** Retrieve high-scoring non-engaged items. Train model to distinguish. This tightens decision boundary. But if "non-engaged" item simply wasn't observed/examined: label bias. Need exposure-aware construction.

**Retrieval training and ranking training differ.** Retrieval model optimizes: candidate recall. Ranker optimizes: ordering among plausible candidates. Do not expect one loss/model to do both optimally. Two-tower representation may sacrifice interactions for indexability. Late ranker can be much richer.

**Distillation.** Heavy ranker can supervise pre-ranker. Teacher score: $s_T$. Student approximates: $s_S$. This improves cheap-stage recall. But production outcomes still matter. Teacher errors should not become sole truth.

**Ranking loss.** Options: pointwise BCE/regression. Pairwise: $-\log\sigma(s_i-s_j)$. Listwise losses. For multi-objective ranking, often predict individual outcomes then combine. System interview should emphasize operational tradeoffs more than one “best” loss.

**Calibration.** Predicted: p(click) should be calibrated. Important if score components combine probabilities or downstream business logic uses them. Monitor by: region, device, position, content type. AUC can stay constant while calibration drifts.

**Distribution shift.** Major event: World Cup. User/content distribution changes. Models trained on old data may underreact. Streaming features help. Retraining cadence matters. Could use: hourly/daily incremental updates plus: larger periodic retrains.

**Training cadence.** Fast-moving short-video system may need: continuous/near-continuous training. But full large model training every minute is impractical. Possible: frequent embedding/table updates, periodic full backbone update. Separate fast and slow parameters.

**Incremental training risks.** Advantages: freshness. Risks: instability, feedback amplification, data bugs propagating quickly. Need: checkpoint gates, holdout eval, rollback. Do not automatically deploy every incremental model.

**Streaming model updates.** Candidate: train continuously. Publish every: N minutes/hours. Canary. If abnormal: rollback. Feature/data version must match. This is a production ML release pipeline.

**Training data lag.** Let:

```math
t_{\mathrm{event}}\rightarrow t_{\mathrm{available}}\rightarrow t_{\mathrm{trained}}\rightarrow t_{\mathrm{served}}
```

Measure total FreshnessLag. If goal is adaptation to trends, this end-to-end lag matters more than just model training speed.

**Popularity feedback loop.** Popular content gets more exposure. More exposure → more engagement. More engagement → higher popularity feature. Loop:

```math
\mathrm{Exposure} \rightarrow \mathrm{Engagement} \rightarrow \mathrm{Score} \rightarrow \mathrm{MoreExposure}
```

Can create winner-take-all. Exploration and propensity-aware learning help.

**Filter bubbles.** Personalization can narrow content. Possible mitigation: diversity constraints, exploration, topic coverage. But "filter bubble" is product-level concern; interviewer wants evidence-based tradeoffs, not moral slogans. Define measurable diversity and satisfaction metrics.

**Self-reinforcing creator bias.** Creator with prior success gets better features. New creators cannot compete. Use: Bayesian smoothing, cold-start priors, exploration quota. Unknown != bad. This principle is key.

**Bayesian smoothing.** For creator CTR: naïve: $\mathrm{CTR}=\frac{\mathrm{clicks}}{\mathrm{impressions}}$. With 1 click/1 impression: 100%. Use prior:

```math
\hat p = \frac{\mathrm{clicks}+\alpha} {\mathrm{impressions}+\alpha+\beta}
```

Reduces small-sample instability.

**Training-serving feedback.** Every model change alters: exposure distribution, future dataset. Therefore offline metric improvement does not guarantee online benefit. A/B testing is mandatory.

**A/B experiment unit.** For feed: user-level randomization usually preferable. Assign user to: control or: treatment. This avoids user experiencing inconsistent ranking every request. Measure over sufficient time.

**Metrics hierarchy.** Primary: long-term engagement/satisfaction. Guardrails: latency, hides/reports, creator concentration, crashes. Diagnostic: CTR, watch time, candidate-source shares. Do not optimize diagnostic metric as if primary.

**Network effects / interference.** Recommendation can influence creators. If treatment gives certain creators more exposure: their future behavior changes. Users in control may also see their new content. So standard no-interference assumptions can fail. At large social platforms, this matters.

**Experiment interference.** For creator-side changes: could randomize creator clusters. Or use: switchbacks, market/region clusters. For ordinary ranker change, user randomization may be sufficient if supply effects small. A strong answer recognizes when interference matters.

**Short-term versus long-term experiments.** A new ranking model may boost watch time day 1 but cause fatigue day 7. Run longer experiments for retention/satisfaction. Do not decide from 30-minute CTR. Time horizon must match objective.

**Novelty effects.** New recommendation style may initially increase engagement because it's novel. Long-running experiment reveals whether effect persists. Use pre-period baselines and retention windows.

**Offline metrics.** Useful: AUC, log loss, NDCG, Recall@K, calibration. But selected-policy logged data means offline ranking metrics are biased toward previous exposure. Use them for fast iteration, not final truth.

**Counterfactual evaluation.** With exploration propensity: IPS, SNIPS, DR. Useful for screening policy changes. But slate/action space enormous. Variance can be severe. Online experiment remains gold standard for major ranking change.

**Slate OPE difficulty.** A feed slate is combinatorial. Probability of exact slate under logging policy can be tiny. Item-level propensity corrections are approximate. This is one reason direct A/B experimentation remains essential.

**Latency budget.** Suppose total backend target: 150ms. Potential allocation: request/user state: 10ms. candidate retrieval: 30ms. feature hydration: 30ms. pre-rank: 15ms. heavy rank: 40ms. slate: 10ms. network/slack: 15ms. Illustrative. The point is to allocate a budget per stage.

**Parallel retrieval.** Candidate sources should run in parallel. Overall retrieval time: $\max(T_1,T_2,\ldots)$ rather than sum. Use deadlines. If one optional source misses deadline: degrade gracefully.

**Retrieval source timeout.** Suppose social source slow. Do not wait 500ms. Use available candidates. But some sources may be critical. Define source priority. Partial response can preserve SLO.

**Straggler handling.** At millions QPS, p99 dominated by rare slow shards. Techniques: hedged requests, replication, deadline-aware fanout, partial top-k merge. Be careful: hedging increases load. Use only after threshold.

**ANN shard fanout.** Querying 100 shards: tail of slowest dominates. Possible: hierarchical routing, partition pruning, replicated shards. Reduce fanout while preserving recall. This is a classic latency-scale tradeoff.

**Ranker inference.** Large DNN serving. Batch requests. Use accelerators. But interactive latency limits batching. Dynamic microbatching. Model size chosen against: quality gain per ms/FLOP.

**Candidate count × model cost.** If heavy ranker costs: 1M FLOP/item and scores: 200 items × 5M QPS: $10^{15}$ FLOP/s. Even rough arithmetic reveals huge fleet. Reducing candidate count by 20% can save enormous compute.

**Pre-ranker economic value.** Suppose heavy ranker scores: 1000 → 200. That's 5× reduction. Even if pre-ranker has modest compute, it can save vast GPU cost. The multi-stage architecture is fundamentally economic.

**Dynamic candidate budgets.** Not every request needs same candidate count. New/cold user: broader retrieval. Highly predictable user: smaller candidate pool. Could adapt budget based on uncertainty. But complexity must earn itself.

**Early-exit ranking.** If top candidates separated by large margin: maybe skip expensive reranking. Potential latency savings. But calibration/quality risk. Can use confidence estimator. This is optional advanced optimization.

**Device/network considerations.** Feed can prefetch next items. Server can send: current slate plus: prefetch buffer. This hides network latency. But stale prefetch may reduce personalization freshness. Trade bandwidth versus responsiveness.

**Re-ranking on scroll.** As user consumes items: new session signals appear. Could request fresh batch after N items. Shorter refresh interval: better personalization. Higher serving QPS. Balance.

**Caching.** Can we cache final feed? Not much for highly personalized dynamic ranking. Could cache: candidate pools, creator posts, item embeddings, global trending sets. Cache intermediate reusable data, not final personalized result.

**Candidate cache.** For user: precompute candidate pool periodically. Request-time rank with latest session state. This reduces retrieval cost. But stale candidates miss fresh content. Use TTL + delta sources. Hybrid.

**User embedding cache.** Long-term embedding cached. Session delta computed online. Final:

```math
q_u = \mathrm{Combine}(q_{\mathrm{long}},q_{\mathrm{session}})
```

Efficient and fresh. This decomposition is useful.

**Failure: CTR rises, retention falls.** Ranking overoptimized immediate engagement. Inspect: content quality, session length, hides/reports, long-term metrics. Rebalance objective. Do not celebrate CTR.

**Failure: watch time rises, user satisfaction falls.** Possibly longer videos or addictive but regretted content. Use: surveys, negative feedback, return behavior. Metric design problem.

**Failure: new creators receive almost no exposure.** Cold-start/popularity loop. Check retrieval source mix. Exploration quota. Creator priors. Need exposure-aware ecosystem metrics.

**Failure: recommendations become repetitive.** Slate diversity or retrieval-source collapse. Inspect: topic entropy, creator concentration, near-duplicate rate. Could be embedding collapse or ranker overconfidence.

**Failure: one candidate source disappears.** Maybe source service outage. Source-share dashboard catches. Quality may degrade before overall errors rise. Retrieval source attribution is essential.

**Failure: ANN quality drops after encoder deployment.** Possible user/item encoder mismatch. Index not fully rebuilt. Mixed embedding versions. Check version manifests and shadow Recall@K. This is exactly why encoder+index deploy atomically.

**Failure: offline NDCG improves, online engagement drops.** Potential: selection bias, objective mismatch, feature leakage, diversity loss. Offline ranking metrics are not causal proof. A/B wins.

**Failure: p99 latency spikes but average normal.** Likely: slow retrieval shard, remote feature-store tail, heavy ranker straggler. Trace stage latencies. At millions QPS, tail analysis matters more than average.

**Failure: GPU utilization 30%, ranker latency high.** Possible: small batches due latency constraint, feature wait, CPU preprocessing, network. GPU underutilization may be upstream starvation. Profile pipeline.

**Failure: feature store overloaded.** Candidate count/ranker change may multiply reads. Check QPS arithmetic. Feature-fetch architecture often hidden bottleneck. Maybe attach item features earlier or cache.

**Failure: model performance drops only for recent content.** Fresh-item pipeline bug. Embedding lag. Delta index missing. Content encoder issue. Slice by item age. This should be a standard diagnostic.

**Failure: performance drops only for new users.** Cold-start path. Maybe training overfits rich-history features. Slice by history length. Protected cold-start eval needed.

**Failure: one region/language degrades.** Possible: local content supply, feature lag, model calibration, index partition. Global aggregate can hide. Monitor geographically and linguistically.

**Failure: ranking becomes unstable minute to minute.** Streaming features too noisy. Popularity features have feedback gain. Use smoothing. Separate stable long-term from fast session signals. Real-time does not mean unfiltered.

**Failure: feedback loop amplifies misinformation/spam-like content.** Need: integrity filtering, quality signals, exploration constraints, adversarial detection. Ranking model should not be sole policy boundary. This is a system-level problem.

**Model training architecture.** At Meta-like scale, training may involve: huge embedding tables, dense networks, sequence models. Distributed strategies can differ from LLMs. Sparse embedding updates create communication patterns distinct from dense all-reduce. This deserves explicit discussion.

**Embedding tables.** Suppose: 1B users × 128 dimensions × FP16: $1B\times128\times2 = 256\mathrm{GB}$. Add items/creators/categories: easily TB-scale. Cannot fit one accelerator. Shard embeddings across parameter servers or distributed embedding tables.

**Sparse versus dense parameters.** Embedding lookup touches small rows per batch. Dense ranker touches all dense weights. Treat separately: sparse parameter servers/sharded embedding tables plus: dense accelerator training. Communication architecture differs.

**Embedding sharding.** Shard by ID. Batch requests grouped. All-to-all sparse lookups can dominate training. Use: feature-aware placement, caching hot rows, table-wise/row-wise sharding. Training-system answer should mention this.

**Hot embeddings.** Popular creators/items accessed frequently. Cache on trainer/GPU. Zipfian access means small fraction may cover large traffic share. This can dramatically reduce network. But cache coherence for updates matters.

**Stale embeddings.** Asynchronous parameter-server updates can improve throughput. But stale parameters may hurt convergence. Trade consistency versus throughput. Could use bounded staleness. The right answer depends on model/training algorithm.

**Training batch construction.** Randomly sample impressions. But enormous users with many events may dominate. Use: user/session sampling, reweighting. Need preserve rare users and cold-start cases. Distribution design matters.

**Recency weighting.** Recent events may better reflect current trends. Weight: $w(t)=e^{-\lambda\Delta t}$ or use rolling training window. But too-short window forgets long-term interests. Hybrid history.

**Data retention.** Not all events retained forever. Older data can be downsampled. Recent data full fidelity. This controls storage and keeps training relevant. But long-term preferences may need history summaries.

**Privacy controls.** Recommendation systems use sensitive behavioral data. Need: access controls, purpose limitation, retention, deletion propagation. User deletion should propagate to training/feature artifacts according to policy. Do not treat recommender infrastructure as exempt from governance.

**Training data provenance.** Every example should trace: event source, feature version, label definition, policy exposure. This helps debug regression and data-quality incidents. At scale, data bugs are often more damaging than model bugs.

**Duplicate events.** Mobile retry can produce duplicate impressions/clicks. Use event IDs and deduplication. Otherwise engagement labels inflate. Exactly-once semantics may be approximated through idempotent event IDs.

**Bot/abuse traffic.** Not all interactions represent genuine preference. Spam/bot engagement can poison ranker. Filter suspicious actors. Could downweight low-trust events. Recommendation and integrity systems interact.

**Adversarial creators.** Creators may optimize thumbnails/captions for ranker. This is strategic behavior. Model features become targets. Need anti-gaming signals and frequent monitoring. Again, ranking is a marketplace/game, not passive prediction.

**Model exploitation.** If creators learn: long captions improve ranking, they adapt. Then feature becomes less informative. Monitor feature distribution shift. Do not rely on easily gamed proxies.

**Creator experimentation spillovers.** If new ranker rewards certain format: creators change content. Long-term effect differs from immediate user response. Marketplace experiments may need longer horizons. This is a Meta-specific senior point.

**Offline architecture summary.**

```text
Raw events
   |
   v
Validated / deduped event log
   |
   +--> streaming features
   |
   +--> point-in-time training joins
   |
   v
Training datasets
   |
   +--> retrieval model
   +--> pre-ranker
   +--> heavy ranker
   |
   v
Offline evaluation
   |
   v
Model registry
   |
   v
Canary / A-B
```

Keep each stage versioned.

**Serving model registry.** Bundle: retrieval encoder, ANN index version, pre-ranker, ranker, feature schema, slate policy. A retrieval encoder deployed without matching index is invalid. The recommendation release is a multi-component bundle.

**Shadow evaluation.** New ranker can score existing candidates without affecting users. Useful for: latency, score distributions, offline comparison. But cannot observe actual user response to reordered slate. Shadow is necessary but not sufficient.

**Canary.** Small traffic. Check: latency, errors, candidate-source balance, score distributions, basic guardrails. Then A/B for real product effect. Recommendation changes need online testing.

**Rollback.** Keep previous: models, indexes, feature schemas. If ranker fails: route back. Index rollback can be heavier than model rollback. Plan separately. Version compatibility is critical.

**Strong 5-minute Meta-style answer.** A strong answer would sound like: “I would design Feed/Reels as a multi-stage recommendation pipeline rather than a single ranking model. Multiple candidate generators—social graph, ANN embeddings, item similarity, trending and exploration—produce roughly thousands of candidates, a cheap pre-ranker reduces them to a few hundred, a richer sequential ranker predicts multiple engagement and satisfaction outcomes, and a final slate layer enforces diversity, creator fatigue and hard policy constraints.” Then: “The online state combines long-term user embeddings with second-level session features from a streaming event pipeline. Item embeddings are precomputed and served from a versioned ANN index with a real-time delta index for fresh content. New users and new creators have explicit cold-start paths using content features, priors and controlled exploration rather than being assigned low scores because they lack history.” Then: “Training is exposure-biased because we only observe labels for content the previous policy showed. Every impression therefore logs position, candidate source, model versions and propensity where randomized traffic is used. Unshown items are unlabeled, not negatives. Controlled exploration maintains support for new content and counterfactual evaluation, while online A/B testing remains the main evidence for major ranking changes.” Then: “At scale I would aggressively control feature-RPC fanout: frequently used item features and embeddings are packed or cached close to rankers, candidate sources run in parallel under deadlines, and pre-ranking exists partly to reduce heavy-ranker FLOPs by an order of magnitude. For training, huge sparse embedding tables and dense ranker parameters are sharded differently because their communication patterns are very different.”

Finally: “I would optimize long-term user utility under integrity, diversity, latency and ecosystem constraints rather than raw CTR. I would monitor exposure concentration, cold-start reach, recommendation diversity, calibration and source shares alongside engagement because the policy creates its own future training distribution. The key principle is that recommendation is a feedback-controlled marketplace, not IID classification.”

**What separates a senior answer.** A medium answer says: “Use a two-tower model for retrieval, then a deep model for ranking.” A senior answer understands why candidate generation must be multi-source; explicitly models short-term and long-term user intent; treats fresh-item indexing and encoder/index version compatibility as production concerns; calculates feature-store fanout and recognizes it can dominate the architecture; distinguishes sparse embedding training from dense-model training; treats unexposed content as unlabeled rather than negative; preserves controlled exploration for both cold start and statistical identifiability; recognizes creator/ecosystem feedback and experiment interference; and optimizes long-term utility instead of a single engagement metric. That is the Meta system-design level to target.

### Expert check: Mock 1 (Feed and Reels recommendation)

**How many candidates the pre-ranker must keep.** The cascade is the right architecture; the expert sizes it. Suppose the heavy ranker would choose the top 20 of 5,000 candidates and the pre-ranker's scores correlate with the heavy ranker's with coefficient $\rho$. In the laboratory, at $\rho=0.8$ a pre-ranker that passes 300 candidates keeps 90% of the heavy ranker's top 20, and passing 1,000 keeps 99%. At $\rho=0.6$ it keeps only 61% and 87%. At $\rho=0.9$, 300 candidates keep 99%. The pre-ranker's agreement with the ranker it serves, not its own accuracy, sets the cut and hence the heavy ranker's cost. Distilling it from the heavy ranker is the cheapest way to raise $\rho$ (Chapter 78, "How much the pre-ranker must keep, derived").

**Rubric: what fails the bar.** A candidate fails who scores the whole corpus, optimizes clicks or watch time without a long-term objective, trains on exposed items as if exposure were random, or evaluates the pre-ranker by its own AUC. A candidate passes who sizes every stage, states the objective as a weighted, guardrailed combination of predicted outcomes, logs exposure and position, budgets exploration, and validates long-term value with holdouts.

### Measure what disappears when one candidate source fails

A feed retrieves candidates from a history source and a topic source. On one evaluation request, reviewers have marked 50 items as relevant and eligible. The history source retrieves 30 of them. The topic source retrieves 28, including 18 already retrieved by history.

Count distinct relevant candidates. Together the sources retrieve $30+28-18=40$, so candidate recall is $`40/50=80\%`$. If the topic source fails, only the history source remains and recall falls to $`30/50=60\%`$. The failed source's unique contribution is $28-18=10$ items. Counting all 28 would attribute the shared candidates twice.

If a fallback retrieves six eligible relevant items and four already appear in history, it adds two new ones. Recall becomes $`32/50=64\%`$. Measure this by user cohort. Topic retrieval may contribute more unique items for users with little history. Keep serving latency and eligibility checks in the replay so a fallback that adds candidates only after the deadline gets no credit.

```python
from fractions import Fraction

relevant = set(range(50))
history = set(range(30))
topic = set(range(12, 40))
fallback = {0, 1, 2, 3, 40, 41}
assert Fraction(len((history | topic) & relevant), len(relevant)) == Fraction(4, 5)
assert Fraction(len((history | fallback) & relevant), len(relevant)) == Fraction(16, 25)
```

## Mock 2: Design a Large-Scale Ads Ranking, Auction, and Budget-Pacing System

Assume the interviewer asks: “Design the advertising system for a Feed/Reels-like product. Millions of advertisers submit campaigns with different objectives and budgets. For every ad opportunity, select the most valuable eligible ad under a strict latency budget while balancing advertiser value, platform revenue, user experience, budget pacing, fairness, and long-term marketplace health.” The incorrect framing is:

**predict CTR and show the highest one**

The actual problem is:

**Eligibility → Retrieval → Prediction → Auction → Budget/Pacing → Slate → Measurement**

with a feedback loop:

```math
\mathrm{Policy}_t \rightarrow \mathrm{Exposure} \rightarrow \mathrm{Clicks}/\mathrm{Conversions}/\mathrm{Spend} \rightarrow \mathrm{TrainingData} \rightarrow \mathrm{Policy}_{t+1}.
```

The key conceptual distinction is:

**Prediction estimates outcomes. Auction/allocation decides what should happen.**

**Start by defining the advertiser objectives.** Different campaigns optimize different events. Examples: impressions, clicks, installs, purchases, leads, conversion value. An advertiser might pay: per impression: CPM, per click: CPC, or optimize toward a conversion/action. The serving system therefore needs to normalize heterogeneous campaign objectives into a comparable expected value per ad opportunity.

**Normalize to expected value per impression.** For a CPC campaign with bid: $b_{\text{click}}$, and predicted click probability: $\hat p_{\mathrm{CTR}}$, expected advertiser bid-value per impression is proportional to $b_{\text{click}} \hat p_{\mathrm{CTR}}$. Often represented on an eCPM-like scale:

```math
\mathrm{eCPM} \approx 1000\thinspace b_{\text{click}} \hat p_{\mathrm{CTR}}
```

For conversion optimization:

```math
\hat p_{\text{conv/imp}} \cdot b_{\text{conversion}}
```

This gives a common opportunity-value scale.

**Be careful with pCVR definitions.** If $\mathrm{pCTR}=P(\mathrm{click}|\mathrm{impression})$ and $\mathrm{pCVR}=P(\mathrm{conversion}|\mathrm{click})$, then:

```math
P(\mathrm{conversion}|\mathrm{impression}) = \mathrm{pCTR}\times \mathrm{pCVR}
```

Do not multiply them if the conversion model already directly predicts $P(\mathrm{conversion}|\mathrm{impression})$. This is exactly the kind of detail an interviewer may probe.

**The winner is not necessarily the highest bidder.** Suppose: Ad A: $\mathrm{bid}=\mathrm{USD} 10,\quad p(\mathrm{action})=0.01$. Ad B: $\mathrm{bid}=\mathrm{USD} 4,\quad p(\mathrm{action})=0.10$. Expected bid-value: A: 0.10. B: 0.40. Showing A simply because its nominal bid is larger would be economically inefficient. The auction incorporates both:

**bid/value**

and:

**predicted outcome probability.**

**User value also matters.** A revenue-only system can destroy product experience. Suppose an ad is highly monetizable but users consistently: hide it, report it, leave the session. Then long-term platform value can fall. An illustrative final score might resemble:

```math
S_i = V^{\mathrm{advertiser}}_i + \lambda_u U^{\mathrm{user}}_i - \lambda_r \mathrm{Risk}_i
```

Or use hard constraints for some quality/integrity dimensions. The exact production formula is platform-specific; the system-design point is that auction value and user experience are distinct inputs.

**Hard constraints should stay hard.** Examples: ad violates policy, user is not eligible, advertiser targeting excludes user, frequency cap reached, campaign exhausted, legal/age restriction. These ads should be removed: $\mathrm{candidate}\notin \mathrm{EligibleSet}$. Do not merely subtract ranking score and hope they lose.

**High-level serving architecture.**

```text
                         Ad Opportunity
                               |
                               v
                      User / Placement Context
                               |
                               v
                    Eligibility / Policy Gate
                               |
                               v
                     Candidate Retrieval
                targeting / semantic / retargeting
                               |
                               v
                         Pre-ranker
                     thousands -> hundreds
                               |
                               v
                    Prediction / Heavy Ranker
                  pCTR / pCVR / quality / value
                               |
                               v
                       Pacing Adjustment
                               |
                               v
                           Auction
                               |
                               v
                   Frequency / UX / Slate
                               |
                               v
                         Ad Impression
                               |
                    +----------+----------+
                    |                     |
                    v                     v
              Event Logging          Billing/Ledger
                    |
                    v
           Training / Measurement
```

This should coexist with the organic recommendation path rather than blocking it indefinitely.

**Capacity assumptions.** Use explicit numbers. Suppose 2M ad opportunities/s at peak. Active campaigns: 10M. Clearly we cannot score all: $10M\times2M = 2\times10^{13}$ campaign-user pairs/s. Candidate retrieval is mandatory.

**Retrieval first uses eligibility.** The first major reduction comes from: campaign active? placement compatible? country/region allowed? age/device eligibility? budget remaining? targeting constraints? Only then run expensive ML retrieval/ranking. This can reduce millions of campaigns to thousands.

**Candidate-generation sources.** Potential sources include: targeting/inverted indexes, user–ad embedding ANN, retargeting/remarketing pools, lookalike/audience models, contextual relevance, campaign objective-specific retrieval. Again, multiple sources are valuable because pure embedding retrieval may miss structurally eligible/high-value campaigns.

**Targeting indexes.** Campaign targeting may specify combinations such as: region, language, device, interests, placement. Use inverted/indexed representations rather than scanning campaigns. Request retrieves matching campaign IDs. The challenge is high-dimensional targeting without exponential index combinations.

**Separate hard targeting from learned relevance.** Hard condition: campaign available only in Italy. That is eligibility. Soft condition: sports-oriented campaign may perform well for this user's recent sports session. That's learned relevance. Do not conflate these. Hard targeting should not be approximated by a ranking model.

**Learned ad retrieval.** Represent user/context: $q_u=f(u,c)$ and ad/campaign: $v_a=g(a)$. Retrieve via: $q_u^\top v_a$. This can find relevant ads beyond manually specified broad categories. But only from eligible campaign universe.

**Cold-start ads.** A new advertiser has no CTR history. Still need an initial representation from: creative text, image/video, landing page, campaign category, advertiser metadata, objective. Content models allow immediate retrieval. Do not assign new ads low quality solely because they lack engagement data.

**Campaign versus creative.** Campaign determines things such as: objective, targeting, budget, bid. A campaign may contain several creatives. Creative-level prediction matters because: video A may perform very differently from: video B. System may first retrieve campaign/ad-set candidates, then select or rank creatives. Be explicit about hierarchy.

**Pre-ranking.** Suppose eligibility/retrieval gives 5K candidates. Heavy scoring all 5K at 2M QPS is too expensive. Use cheap approximate model to reduce: $5000\rightarrow500$. Then richer ranker: $500\rightarrow50$ or fewer before final auction.

**Prediction models.** A heavy ads model may predict pCTR, pCVR, $E[\mathrm{conversionValue}]$, pHide, pReport, quality metrics. Shared representation with multiple heads is natural. But each prediction must be evaluated and calibrated separately.

**Multi-task advantages.** Clicks are abundant. Purchases are sparse. A shared backbone can let sparse conversion prediction benefit from richer click supervision. Potential objective:

```math
L = \lambda_{\mathrm{CTR}}L_{\mathrm{CTR}} + \lambda_{\mathrm{CVR}}L_{\mathrm{CVR}} + \lambda_Q L_Q
```

But gradient conflicts can occur. Monitor per-task performance.

**CTR is heavily biased by position and previous auction policy.** Observed CTR is not intrinsic ad quality. An ad consistently shown in premium positions receives different exposure than one shown rarely. Training data needs: position, placement, auction context, previous-policy information. Otherwise model learns historical policy artifacts.

**Calibration is especially important in ads.** Suppose ranking ordering is good but pCTR is systematically 2× too high. If auction value includes: $\mathrm{bid}\times \mathrm{pCTR}$, economic allocation becomes distorted. AUC may remain unchanged. Thus:

**calibration matters directly to marketplace allocation.**

**Calibration example.** True CTR: 1%. Model predicts 2%. Then a CPC campaign's expected value is overstated by $2\times$. That campaign may win too many auctions. This can distort: advertiser ROI, revenue, budget consumption.

**Segment calibration.** Calibrate by important slices: placement, device, country, campaign objective, creative format, new versus mature campaigns. A global calibration curve can conceal major local bias.

**Calibration can drift while AUC stays stable.** If overall click prevalence changes: ranking order may remain similar. But: $P(\mathrm{click}|\mathrm{score})$ changes. Therefore continuously monitor: reliability curves, expected calibration error, actual/predicted ratio.

**Conversion prediction and selection bias.** If pCVR is trained only on clicked ads: training distribution is $P(x|\mathrm{clicked})$, not all impressions. Then conversion model can suffer click-selection bias. One approach is jointly model: $P(\mathrm{click}|\mathrm{imp})$ and $P(\mathrm{conv}|\mathrm{click},\mathrm{imp})$ or directly predict $P(\mathrm{conv}|\mathrm{impression})$. The exact model is less important than recognizing the bias.

**Delayed conversions.** Click now. Purchase: hours or days later. If recent non-conversions are immediately labeled negative: training becomes biased. Need maturity windows or delayed-feedback modeling. For each objective define label window: $W_{\mathrm{conv}}$. Only examples old enough are fully mature.

**Conversion value.** For commerce campaign: not every purchase equal. Could predict $E[\mathrm{value}|\mathrm{impression}]$. Then expected advertiser value:

```math
P(\mathrm{conv}|\mathrm{imp}) \times E[\mathrm{value}|\mathrm{conv},\mathrm{imp}]
```

This supports value optimization rather than raw conversion count.

**Attribution is not causality.** A conversion occurring after an ad does not prove ad caused it. Attribution asks: Which touchpoint gets credit? Incrementality asks: Would the conversion have happened anyway? These are different. This distinction matters for advertiser value and experimentation.

**Multi-touch attribution.** A user may see: Ad A, Ad B, organic search, then purchase. Naïve last-click attribution assigns everything to B. That can bias training and advertiser reporting. Use attribution models and, where possible, causal experiments to estimate incrementality.

**Incrementality.** For advertiser value, ideally estimate:

```math
P(\mathrm{conv}|\mathrm{show}~\mathrm{ad}) - P(\mathrm{conv}|\mathrm{do}~\mathrm{not}~\mathrm{show}~\mathrm{ad})
```

This is causal lift. Hard to estimate per impression. Practical systems may use experiments or calibrated lift models for some objectives. Do not confuse pCVR with incremental conversion probability.

**Illustrative auction score.** For eligible ad i, one generic interview-level formulation might be:

```math
\mathrm{Score}_i = \alpha_i \cdot b_i \cdot \hat p_i \cdot q_i + \lambda U_i
```

where:

$b_i$ is bid/value, $\hat p_i$ predicted action probability, $q_i$ quality adjustment, $\alpha_i$ pacing factor, $U_i$ user-value term.

This is illustrative, not a claim about an exact Meta auction formula.

**Ranking versus pricing.** The score determines allocation order. Pricing determines what winner pays. These are related but distinct mechanisms. Do not assume $\mathrm{payment}=\mathrm{bid}$. Auction design may use second-price-like or other mechanisms. System design should keep pricing service separate from prediction.

**Quality-adjusted second-price intuition.** For a simplified auction: $`\mathrm{Score}_i=b_iq_i`$. If winner w beats runner-up j, minimum bid needed to win is approximately $b_w^{\min } = \frac{b_jq_j}{q_w}$. This illustrates why better quality can lower required payment. Real production auctions can be considerably more complex.

**Why pricing logic should not live inside the ML model.** Auction/payment semantics need: auditability, determinism, billing correctness. ML predicts outcomes. Pricing policy is explicit deterministic business logic. Do not ask a neural network to invent the price.

**Budget constraints.** Campaign has total budget: B. Suppose campaign can win far more auctions than budget supports. If we spend aggressively in morning: budget exhausted at noon. Advertiser misses evening users. Therefore pacing is necessary.

**Pacing target.** For time t, define desired cumulative spend: $`S^*(t)`$. Actual: S(t). Pacing controller observes error: $`e(t)=S^*(t)-S(t)`$. It adjusts: effective bid, candidate admission probability, auction participation to steer spend toward plan.

**Uniform pacing is not always optimal.** Traffic and conversion quality vary over time. Advertiser might prefer: high-value opportunities rather than exactly uniform spend. A sophisticated controller balances: budget completion and: opportunity quality. Conceptually: $`\max \sum_t \mathrm{ExpectedValue}_t`$ subject to $`\sum_t \mathrm{Spend}_t\le B`$. This is constrained allocation over time.

**Pacing multiplier.** Illustratively: $b_i^{\mathrm{eff}} = \alpha_i(t)b_i$. Underpacing: increase participation. Overpacing: reduce participation. Some systems may instead throttle eligibility rather than directly scaling bid. What matters is closed-loop budget control.

**Why pacing and ranking interact.** A campaign may be the highest-quality ad. But if it is overspending relative to budget plan: it must sometimes lose or skip opportunities. Thus:

**auction allocation cannot be optimized independently of temporal budget constraints.**

This is one reason ads systems are more than ranking systems.

**Distributed budget serving is hard.** At: millions of auctions/s, you cannot perform a globally serialized budget update for every candidate impression. A central lock would collapse throughput. Need distributed budget control.

**Hierarchical budget tokens.** One scalable pattern: central budget service allocates spend tokens to serving shards. Example: campaign remaining budget: $\mathrm{USD} 10K$. Allocate small reservations to regional/shard workers. Workers decrement locally. Periodically replenish. This reduces centralized write QPS.

**Overspend trade-off.** Large local reservations: better performance. But a crash or concurrent shards may temporarily reserve too much budget. Small reservations: tighter accounting. More central traffic. Choose based on overspend tolerance and campaign scale. This is classic distributed consistency versus throughput.

**Budget ledger versus pacing estimator.** Separate: authoritative financial ledger from: fast approximate pacing state. The hot-path pacing estimate can be slightly stale. Billing cannot casually be wrong. This separation is important.

**Impression is not necessarily billable event.** Depends pricing model. Possible billable event: impression, click, conversion. The auction produces provisional allocation. Billing pipeline later records actual billable event. Need event IDs and deduplication.

**Billing correctness.** Financial systems require stronger semantics. Use: idempotent event IDs, append-only ledger, reconciliation. A duplicated click event must not bill twice. “Exactly once” is generally implemented through durable IDs and deduplication rather than magical exactly-once networks.

**Click fraud / invalid traffic.** Bots can create clicks/conversions. If fed directly into training/billing: advertisers pay for fake engagement and models learn corrupted labels. Need integrity systems: invalid-traffic detection, fraud filtering, post-hoc reconciliation. Ads ML and abuse systems interact.

**Frequency caps.** Repeatedly show same ad: user fatigue. Maintain a count per user, campaign and window. If cap reached: candidate ineligible. This is a stateful serving constraint.

**Hard versus soft fatigue.** Hard cap: no more than N impressions/day. Soft fatigue: score decreases with repeated exposures. Both can coexist. Hard cap enforces policy. Soft feature captures user response.

**Recency features.** Useful: time since last ad impression, impressions in last hour/day, recent clicks, recent hides. These need fast online state. Feature staleness can directly degrade UX.

**User ad load.** Even if each ad individually relevant, too many ads hurt experience. Control:

```math
\mathrm{AdLoad} = \frac{\mathrm{ad}~\mathrm{impressions}}{\mathrm{total}~\mathrm{content}}
```

Constraints may depend on: surface, session state, user experience. This is final slate-level optimization.

**Organic + ads slate.** The system can conceptually optimize: $\mathrm{UserUtility} + \lambda \mathrm{Revenue}$ subject to: ad load, spacing, quality, integrity. An auction winner still must fit into final product slate. Do not think of auction in isolation from feed composition.

**Ad spacing.** Avoid: ad, ad, ad. Use minimum organic spacing or learned UX policy. Placement can itself affect: CTR, user satisfaction, revenue. It's another constrained allocation layer.

**Ad diversity.** Avoid repeatedly showing: same advertiser, same product, same category. Diversity can improve user experience and advertiser reach. Use slate-level penalties/constraints.

**Negative feedback.** Signals: hide ad, report ad, “why am I seeing this?” interactions, rapid skip. These should influence quality prediction. A high CTR ad with high hide rate may still be poor.

**Long-term user value.** Aggressive monetization can increase short-term revenue while reducing long-term retention. Evaluate: session satisfaction, future usage, ad fatigue, complaints. Ads optimization should have long-horizon guardrails.

**Training data logging.** Every auction opportunity should log enough to reconstruct: eligible candidates, retrieval sources, scores, bids/value inputs, pacing state, winner, position, model versions, pricing outcome. For very large candidate sets, full logging may be expensive. At least log sufficient sampled/detail data for training/debugging/OPE.

**Impression logs.** For shown ad: user/context, ad/campaign/creative, position, predictions, pacing state, bid, auction ID. Later join: click, conversion, hide/report, billing. Auction ID is critical join key.

**Unshown candidates.** Unshown candidate: $\mathrm{label}\neq0$. It is counterfactual unknown. Do not train as negative merely because it lost the auction. For retrieval/ranking negatives, be explicit about sampling assumptions.

**Position bias.** Ad in first visible slot gets more attention. If model trains on raw click: position effects can become ad-quality signal. Either include position/context or learn examination corrections. Experiments can estimate $P(\mathrm{examine}|\mathrm{position})$. 

**Auction-selection bias.** Only ads scoring highly enough receive impressions. Therefore training data is generated by previous ranker/auction. Policy blind spots can become permanent. Exploration is necessary.

**Exploration in ads is expensive.** Showing uncertain ad can reduce: user utility, advertiser ROI, platform revenue. So exploration must be controlled. Possible: small traffic bucket, uncertainty-aware allocation, new-ad quota. Explore only among eligible high-quality candidates.

**New advertiser cold start.** Use: creative embeddings, industry/category, landing-page signals, campaign objective, priors. Bayesian smoothing for early CTR/CVR estimates. Then controlled exploration collects real feedback. Unknown does not equal poor.

**Bayesian smoothing.** Suppose new ad gets: 1 click / 1 impression. Naïve CTR: 100%. Absurdly noisy. With beta prior:

```math
\hat p = \frac{\mathrm{clicks}+\alpha} {\mathrm{impressions}+\alpha+\beta}
```

This stabilizes early estimates.

**Uncertainty-aware exploration.** Model: $\mu_i,\sigma_i$. Could use:

```math
\mathrm{Score}_i^{\mathrm{explore}} = \mu_i+\beta\sigma_i
```

Or Thompson-style sampling. But budget constraints and user experience make generic bandit algorithms insufficient on their own. Auction/pacing context matters.

**Exploration propensities.** When randomization is used, log: $\mu(a|x)$. This supports: IPS, DR, counterfactual analysis. Without known exposure probabilities, learning causal effects is much harder.

**Advertiser marketplace response.** Advertisers adapt. If new algorithm benefits video creatives: advertisers create more video ads. If conversion optimization improves: bids/budgets change. Thus long-run equilibrium differs from immediate A/B effect. Meta-style interviews value recognizing strategic marketplace response.

**Experiment interference from budgets.** This is a critical ads-specific issue. Suppose users are randomly split: control and: treatment. Campaign has one shared: $\mathrm{USD} 1000$ budget. Treatment algorithm spends budget faster. Then less remains for control users. Treatment affects control. Standard independent-user A/B assumptions fail.

**Budget-split experiments.** One solution: split campaign budget into virtual control/treatment sub-budgets. For example $B_C=0.5B$, $B_T=0.5B$.
Each arm spends independently. This reduces cross-arm pacing interference. But it changes auction liquidity slightly and requires careful implementation.

**Why user-level randomization alone is insufficient.** Because campaigns are shared resources. Other shared resources include: inventory, budget, advertiser bidding strategies. Treatment changes marketplace equilibrium. So experiment unit may need to account for the market, not just the user.

**Switchback experiments.** For some marketplace changes: alternate policy by time windows. Example: control 30 minutes, treatment 30 minutes, randomized/block-balanced. This keeps entire marketplace under one policy at a time. But time-of-day confounding must be controlled.

**Geo/market experiments.** Another possibility: regions/markets as clusters. Useful when supply/demand interference is strong. Downside: few units, regional heterogeneity, lower statistical power. No single experiment design works universally.

**Ghost auctions.** A candidate algorithm can run in shadow. Compute: who would win, predicted value, spend. But don't serve. This is excellent for: latency, auction distribution, capacity, budget simulation. However it does not reveal actual user/advertiser response.

**Counterfactual revenue is hard.** Even if shadow system predicts winner: click/conversion outcome for unshown ad is unobserved. So offline revenue estimates rely on models/propensity assumptions. Large auction changes require online experimentation.

**Advertiser ROI.** Platform revenue is not enough. If advertisers pay more but receive worse outcomes: they reduce future budget. Track: return on ad spend, cost per action, conversion value. Long-term marketplace health needs advertiser utility.

**Two-sided marketplace objective.** Ads system serves: users, advertisers, platform. Conceptually:

```math
W = U_{\mathrm{user}} + \lambda_aU_{\mathrm{advertiser}} + \lambda_pRevenue
```

These interests are not always aligned. System design must preserve all three over time.

**Campaign objective mismatch.** A campaign says: “purchases” but ranker optimized for clicks. Result: clicky but low-converting traffic. Need objective-specific outcome models and auction value. Do not use one CTR model for every campaign goal.

**Multi-objective model architecture.** Shared backbone: user, ad, context representations. Heads: CTR, purchase, install, lead, quality. This amortizes inference. But some objectives may require specialist models if data distributions differ significantly.

**Sparse features and embeddings.** Ads have huge categorical spaces: user IDs, ad IDs, advertiser IDs, campaign IDs, creative IDs, topics. Embedding tables can be TB-scale. Training architecture resembles large recommender systems more than dense LLMs.

**Embedding memory arithmetic.** Suppose 500M active ad/creative/entity IDs. Embedding dimension: 128. FP16: $500M\times128\times2 = 128\mathrm{GB}$ for only one table. Several user/ad/category tables quickly reach TBs. Sharding is mandatory.

**Sparse + dense training.** Sparse ID embeddings: parameter-server/distributed embedding infrastructure. Dense interaction model: GPU/accelerator data parallelism. Communication patterns differ. Do not simply say: “use DDP.” This is a key Meta recommendation/ads training distinction.

**Hot embedding caching.** Campaign/creative access is highly skewed. Hot rows can be cached on: GPU, trainer host. This reduces embedding-network traffic. Need coherence with ongoing updates.

**Feature freshness.** Some ad features update: campaign budget: sub-second/seconds. CTR statistics: minutes. advertiser history: hours. creative embeddings: mostly static. Separate fast state from slow representation. Do not recompute everything at one cadence.

**Feature fetch fanout.** At 2M opportunities/s, 500 heavy-ranker candidates, 20 remote feature reads each: 20B reads/s. Impossible. Pack features. Attach campaign state during retrieval. Batch multi-get. Cache. Precompute candidate-side transforms. Exactly as in Feed but even more sensitive because candidate counts can be large.

**Online budget and frequency state should travel with candidate where possible.** Candidate service can attach: remaining budget state, pacing multiplier, frequency eligibility. Then late-stage ranker avoids extra RPC per candidate. This is a powerful latency optimization.

**Precompute ad-side network.** If ranker has $h_a=g(\mathrm{adFeatures})$, and g doesn't depend on user: precompute. Online: combine: $h_u$ with $h_a$. This saves substantial compute.

**Latency budget.** Suppose ad path has 100ms server budget inside feed request. Illustratively: eligibility/retrieval: 25ms. feature hydration: 20ms. pre-rank: 10ms. heavy rank: 25ms. auction/slate: 10ms. slack/network: 10ms. Everything must be parallelized aggressively.

**Ads should not indefinitely block Feed.** If ad service misses deadline: often better to serve organic content than stall entire product. Revenue is important. But user-facing latency has high value. Define deadline and fallback explicitly.

**Parallel candidate retrieval.** Run targeting indexes, ANN, retargeting pools in parallel. Merge under deadline. Optional slow source can be dropped. Critical eligibility/policy checks cannot. This yields graceful degradation.

**Heavy-ranker batching.** At huge QPS: dynamic microbatching. But latency SLO limits batch wait. Optimize: goodput under deadline rather than maximal batch size. Same serving principles as large models.

**Tail latency.** One slow candidate shard can hurt p99. Use: replication, hedged requests selectively, partial candidate merge. At ad QPS, tail behavior matters enormously.

**Pacing service failure.** What happens if pacing state unavailable? Do not blindly assume: full bid. Could massively overspend. Use: last-known bounded state, conservative throttling, or fail closed depending campaign. Explicit degraded mode.

**Budget ledger failure.** If authoritative billing unavailable: serving may continue with bounded reservations depending architecture. But financial consistency must be reconciled. Never silently drop spend events. This is a different reliability tier from ranking telemetry.

**Feature service failure.** Do not zero-fill important features silently. A missing: recent-frequency count becoming zero could cause excessive ad repetition. Use: missingness indicator, safe defaults, fallback model. Some critical features may make candidate ineligible until state restored.

**Model service failure.** Fallback: previous ranker, simpler value model. Do not bypass policy/eligibility. Ranking can degrade. Security/integrity should not.

**Calibration-service failure.** If separate calibrator unavailable: use last-known version. Avoid raw uncalibrated scores if auction economics depend on calibrated probabilities. Models/calibrators should ideally be deployed as one bundle.

**Release bundle.** Ads serving release includes: retrieval models/indexes, pre-ranker, outcome predictor, calibrator, auction config, pacing logic, feature schema. Version together where dependencies exist. A pCTR model cannot be considered in isolation.

**Offline evaluation.** Prediction: AUC, log loss, PR-AUC, calibration. Ranking: NDCG/value-weighted metrics. Marketplace simulation: estimated advertiser value, revenue, budget utilization. But logged data is policy-selected. Offline metrics are not sufficient to ship.

**Calibration often matters more than tiny AUC gains.** Suppose candidate improves AUC: $0.800\rightarrow0.802$. But pCTR calibration error doubles. Auction allocation and advertiser ROI may get worse. For ads, never focus only on discriminative ranking.

**Budget utilization metric.** For campaign: $\mathrm{Utilization} = \frac{\mathrm{Spend}}{\mathrm{Budget}}$ subject to value constraints. 100% spend is not always good if low-quality opportunities were purchased. Need: spend quality and: delivery.

**Pacing smoothness.** Track cumulative spend curve. Avoid: massive morning spend, late-day dump. Metrics: distance to target pacing curve, overspend, underdelivery. This is control-system monitoring.

**Auction health metrics.** Monitor: bid distributions, winner concentration, number eligible bidders, clearing prices, campaign delivery, advertiser ROI. Changes can expose: retrieval collapse, calibration drift, pacing bugs.

**Marketplace concentration.** If one advertiser begins winning huge share: could be legitimate. Could be: prediction bug, miscalibration, bid exploit. Monitor concentration. Don't automatically enforce equality, but investigate sharp shifts.

**Model calibration incident.** Suppose mobile pCTR overpredicted by 30%. Effects: mobile campaigns win too many auctions, budgets exhaust there, advertiser ROI declines. A calibration error becomes marketplace allocation error. This is why calibration is operationally critical.

**Failure: CTR rises, conversions fall.** Likely optimizing clickiness rather than downstream objective. Check: pCVR, campaign objective weighting, creative changes. Don't celebrate CTR.

**Failure: revenue rises, advertiser ROI falls.** Short-term platform gain may be unsustainable. Advertisers may reduce budgets. Inspect: auction prices, conversion quality, incrementality. Two-sided marketplace metric needed.

**Failure: revenue rises, user retention falls.** Ad load/quality too aggressive. Inspect: hides, reports, session abandonment, long-term experiment. Revenue is not unconstrained objective.

**Failure: one campaign spends entire daily budget in 20 minutes.** Pacing controller failure. Possible: bad multiplier, stale spend state, time-zone/target curve bug. Immediate containment: throttle campaign. Then reconcile spend.

**Failure: many campaigns underdeliver despite available inventory.** Potential: pacing too conservative, retrieval misses candidates, quality threshold too strict, auction competition. Break funnel: eligible → retrieved → ranked → auctioned → served.

**Failure: new advertisers never get impressions.** Cold-start/retrieval exploration failure. Inspect: priors, uncertainty, new-ad candidate source. Unknown should not be permanently suppressed.

**Failure: calibration good globally, bad for new ads.** Aggregate dominated by mature ads. Slice by: campaign age, impression count. Cold-start calibrator/prior may need adjustment.

**Failure: one advertiser's spend suddenly doubles after model deploy.** Could be legitimate higher predicted value. Could be calibration/model bug. Compare: pCTR/pCVR change, auction share, actual outcomes. Advertiser-level monitoring can catch localized issues.

**Failure: pCTR improves offline, online CTR declines.** Possible: training-serving skew, candidate distribution shift, auction interaction, position bias, calibration. Same prediction model behaves differently inside allocation system. End-to-end testing matters.

**Failure: auction latency p99 spikes.** Possible: candidate count explosion, budget RPC tail, feature-store latency, slow ANN shard. Trace stage-wise. Candidate distribution changes can overload downstream systems even if model itself unchanged.

**Failure: candidate count doubles after targeting change.** Heavy ranker traffic doubles. Latency/cost explodes. Admission/retrieval changes need capacity simulation. System components are coupled.

**Failure: budget service shows healthy CPU but auction misses deadlines.** Could be: lock contention, hot campaigns, network fanout. Popular campaign creates hot key. Use sharding/reservations. CPU utilization alone is insufficient.

**Hot campaign problem.** One massive campaign participates in huge fraction of auctions. Its budget counter becomes hot. Hierarchical reservation/token allocation removes per-auction centralized mutation. This is a very Meta-scale systems point.

**Failure: billing discrepancies after retry storm.** Likely missing idempotency or reconciliation bug. Financial events need unique IDs. Retry-safe ledger. Never “fix” through ranker.

**Failure: A/B treatment wins but global launch underperforms.** Marketplace equilibrium changed at full scale. Advertisers adjusted bids/budgets. Control/treatment budget interference or treatment saturation. Small experiment may not capture general-equilibrium response. Marketplace systems require scale-aware experiments.

**Failure: treatment appears to reduce revenue in control too.** Shared campaign budgets caused interference. User-level experiment invalid. Use budget split or market-level design. This should be an automatic diagnosis.

**Failure: model highly favors mature campaigns.** Possible historical-exposure bias. New campaigns lack data. Use: content features, Bayesian priors, exploration. Monitor exposure by campaign age.

**Failure: users repeatedly see same advertiser.** Frequency feature stale or slate constraint missing. Check online state freshness. Hard cap should not depend solely on predicted fatigue.

**Failure: ad quality improves but delivery drops.** Maybe quality threshold too strict or model more conservative. Advertisers underdeliver. Need quality–delivery frontier. Not every metric moves together.

**Fraud feedback contamination.** If bot clicks inflate pCTR: model begins showing ad more. More fake clicks follow. Integrity filter must act before training labels enter trusted dataset where possible. Track label provenance.

**Data maturation pipeline.** Impression: immediate. Click: minutes. Conversion: days. Refund/cancellation: longer. Build staged labels. Example training snapshot at t only includes mature outcome windows or explicit censoring logic.

**Point-in-time correctness.** Campaign features used in historical training must reflect values at impression time. Do not join today's cumulative conversion stats into yesterday's training example. That leaks future outcomes. This is especially easy to get wrong with aggregate advertiser features.

**Training-serving consistency.** Feature transformation: same definitions online/offline. Use shared feature definitions or validation. A tiny mismatch in: frequency count, currency normalization, time zone can materially change auction behavior.

**Currency normalization.** Advertisers may bid in different currencies. Auction must compare on normalized value scale using consistent exchange/financial logic. Do not let ML model infer currency conversion. This belongs to deterministic business logic.

**Campaign time zones.** Daily budgets often use advertiser/account timezone semantics. Pacing system must handle day boundaries correctly. A midnight bug can cause: double spend or: delivery gaps. This is mundane but production-critical.

**Advertiser bid changes.** Bid may change while campaign active. Hot path needs reasonably fresh state. Model prediction can be cached. Bid/pacing cannot be stale for hours. Separate mutable economic state from slow ML representations.

**Auction reproducibility.** Given: auction ID, candidate set, scores, bids, pacing state, policy version, you should be able to reconstruct why winner won. This is important for: debugging, billing disputes, experiments. Ads decisions need strong auditability.

**Explainability for advertisers.** Internal causal reconstruction differs from user-facing explanation. Advertiser may receive aggregate diagnostics: delivery, cost, conversion. Do not expose proprietary ranking internals. But the system should internally trace allocation.

**Privacy-aware ads features.** Feature collection must respect product/legal privacy constraints. The architecture should support: feature allowlists, purpose restrictions, retention/deletion, aggregate measurement. Do not assume every available user signal can enter ranking. This is a governance boundary.

**Sensitive-feature restrictions.** Some attributes may be prohibited or restricted for certain ads/use cases. Eligibility layer should enforce such rules explicitly. Do not rely on model to “learn not to use” a restricted feature. Again: hard policy $\ne$ learned preference.

**Ad data deletion.** If user/advertiser data must be deleted: propagate through: feature store, training datasets, derived embeddings according to policy. Lineage matters. At Meta scale, deletion is a systems problem.

**Experiment release sequence.** New ranking/auction change: offline prediction/calibration. ghost auction. shadow budget simulation. small canary. budget-aware experiment. progressive rollout. Monitor: revenue, advertiser ROI, user utility, delivery, latency. This is the proper sequence.

**Shadow budget simulation.** Historical or live auction stream can simulate: new scores, new pacing. Estimate: which campaigns would overspend/underdeliver. Useful before real-money exposure. But actual click/conversion counterfactuals remain unknown.

**Model–auction co-design.** A model optimized purely for prediction accuracy may not maximize auction utility. For example calibration in high-bid region may matter more economically. Potential training weights reflect: economic impact. But be cautious: advertiser bids can be noisy/strategic. Prediction target and allocation objective should remain conceptually distinct.

**Economic weighting.** Suppose calibration error on: USD 0.10 bid has tiny effect. Same error on: USD 100 conversion value can have large allocation consequence. Evaluation could include: value-weighted calibration. This is an advanced ads-specific metric.

**But don't let high bids buy policy-ineligible outcomes.** Economic value operates only inside: EligibleSet. No amount of bid should override: safety, privacy, legal rules. This is another useful interview statement.

**Strong 5-minute Meta-style answer.** A strong answer would sound like: “I would treat ads as a constrained marketplace-allocation system rather than a CTR model. Eligibility and policy first reduce millions of campaigns to a legal and target-compatible set. Multiple retrieval sources then produce thousands of candidates, a cheap pre-ranker reduces them further, and a multi-task heavy model predicts click, conversion, value, quality and negative-feedback outcomes.” Then: “I would normalize heterogeneous campaign objectives into an expected value per impression—for example a CPC campaign contributes roughly bid times calibrated pCTR, while a conversion campaign uses conversion-per-impression probability and value. Calibration is critical because prediction errors directly distort auction allocation and budget consumption even if AUC is unchanged.” Then: “Auction allocation is combined with campaign pacing. Each campaign has a time-varying spend target, and a pacing controller adjusts participation or effective bid so the budget is used on valuable opportunities rather than exhausted early. At millions of auctions per second I would not mutate one centralized campaign budget counter per impression; I would use hierarchical budget reservations/tokens while retaining a separate authoritative billing ledger with idempotent event IDs and reconciliation.” Then: “User experience remains a hard part of the system: frequency caps, ad load, negative feedback, advertiser diversity and integrity constraints are enforced in the final slate. Cold-start campaigns use creative/content representations, Bayesian priors and controlled exploration rather than being suppressed because they lack history.” Finally: “The hardest experimentation issue is interference. Campaign budgets are shared across control and treatment, so user-level randomization alone can be invalid—a treatment that spends faster changes inventory available to control. I would use budget splitting, switchbacks or market-level designs where needed. The primary metrics therefore cover user utility, platform revenue, advertiser ROI and campaign delivery simultaneously, because this is a three-sided marketplace.”

**What separates a senior answer.** A medium answer says: “Predict CTR and CVR, multiply by bid, and run an auction.” A senior answer distinguishes $P(\mathrm{conversion}|\mathrm{click})$ from $P(\mathrm{conversion}|\mathrm{impression})$; recognizes that calibration errors directly distort economic allocation; separates prediction, pricing, pacing, billing and policy; treats budget pacing as a distributed control problem with hot-key and consistency constraints; distinguishes the fast approximate pacing state from the authoritative financial ledger; understands that unshown ads are counterfactual unknowns, not negatives; uses controlled cold-start exploration; recognizes delayed attribution and incrementality; and immediately notices that shared advertiser budgets invalidate naïve user-level A/B assumptions. That is the Meta ads system-design level to target.

### Expert check: Mock 2 (ads ranking, auction and pacing)

**Pacing is the dual of the budget constraint.** The mock's pacing controller adjusts a multiplier. Chapter 80 ("Budget pacing") explains why one multiplier is the whole policy: maximizing value subject to a budget gives bids $v/(1+\lambda)$, where $\lambda$ is the constraint's Lagrange multiplier. In the laboratory, an advertiser with a budget equal to 15% of its unconstrained spend, bidding its full value in second-price auctions, exhausts the budget at 3:24 in the morning and buys value 5,250. Bidding with the multiplier that exactly spends the budget ($\lambda=1.36$, multiplier 0.42) buys value 10,379, 98% more, by buying cheap opportunities all day instead of all opportunities until the money runs out. The mock's quality-adjusted price $b_jq_j/q_w$ is the one-slot case of the GSP rule, whose equilibria Chapter 80 analyses. Under budget pacing, a user-split A/B test lets the arms compete for the same budgets, which is why the mock's budget-split design is needed.

**Rubric: what fails the bar.** A candidate fails who ranks by bid alone, treats pCTR calibration as optional, lets budgets exhaust early because the throttle is probabilistic and unplanned, or reports a revenue lift from an experiment in which arms share budgets. A candidate passes who derives pacing from the budget constraint, keeps pricing and prediction separate, and designs experiments that respect the marketplace.

## Mock 3: Design the Real-Time Feature, Embedding, and User-State Platform

> **Interview prompt.** Design the real-time feature, embedding, and user-state platform that powers Feed, Reels, Ads, and other ranking systems at Meta scale.

> **What this mock combines.** This mock covers the infrastructure layer that many recommendation interviews ultimately reduce to: point-in-time-correct offline features, second-level streaming features, trillion-scale sparse embeddings, online/offline consistency, feature freshness SLOs, hot-key handling, parameter-server/sharded embedding architectures, incremental user representations, feature backfills, schema evolution, cache hierarchy, deletion/privacy propagation, and how to prevent a feature-platform bug from corrupting every ranking model simultaneously.

Assume the interviewer asks: “Design the feature platform that powers Feed, Reels, Ads, and other ranking systems. It must serve extremely high-QPS online features, update behavioral signals within seconds, support huge sparse embeddings, generate point-in-time-correct training data, avoid training-serving skew, and handle schema changes, backfills, failures, and privacy deletion safely.” The weak framing is:

**build a feature store**

The actual system is closer to:

**Events → Streaming State → Online Features → Ranking**

plus, independently but consistently,

**Historical Events → Point-in-Time Feature Reconstruction → Training Data**

and for representation learning,

**Sparse IDs + dense behavior → Distributed embeddings → online representations.**

The most important principle is:

**A feature is defined not only by its value, but by its event-time semantics, freshness, source, version, and availability.**

**Start by separating feature classes.** I would begin the interview by saying: “I would not build one storage path for every feature. I would classify features by update rate, access pattern, cardinality, and whether they can be reconstructed historically. A user's last-three-video sequence has completely different systems requirements from their country or a 500-million-row creator embedding table.” A useful split is between static/slow features, medium-freshness aggregates, session-level streaming features, and learned embeddings. Static profile-like state may tolerate hours of lag. Long-term engagement aggregates may tolerate minutes. Session signals may require seconds or sub-seconds. Learned embeddings might update anywhere from continuously to daily depending on their role. Trying to force all four through the same consistency and storage mechanisms either becomes unnecessarily expensive or too stale.

**Capacity assumptions.** Assume the platform serves several ranking products with aggregate peak request load around: 5M ranking requests/s. Suppose each rank request needs around: 100 logical features. A naïve implementation would generate: 500M feature accesses/s. And that number is misleadingly small because ranking stages may score hundreds of candidate items. If a heavy ranker scores: 200 items/request and performs even: 20 independent item-side feature lookups per candidate, then $5M\times200\times20 = 20B$ logical reads/s. So the first architecture conclusion is:

**per-feature remote RPC is impossible at this scale.**

Feature values must be packed, cached, colocated, precomputed, or attached earlier in the retrieval pipeline.

**High-level architecture.**

```text
                         Client Events
                              |
                              v
                    Durable Event Ingestion
                              |
               +--------------+--------------+
               |                             |
               v                             v
        Stream Processing                Data Lake
               |                             |
               v                             v
       Real-Time State Store          Offline Feature Jobs
               |                             |
               v                             v
         Online Feature API        Point-in-Time Feature Store
               |                             |
               v                             v
         Ranking Services            Training Dataset Builder
               |                             |
               +--------------+--------------+
                              |
                              v
                        Feature Registry
A parallel representation path supports learned state:
Historical / Streaming Events
            |
            v
     Representation Training
            |
            v
     Embedding Registry
            |
    +-------+-------+
    |               |
    v               v
Online cache   Training lookup
```

The feature registry ties both worlds together.

**Feature definitions must be declarative.** A feature should not simply be a column called: user_watch_count. The registry should know its semantics. Conceptually:

```math
F= ( \mathrm{name}, \mathrm{entity}, \mathrm{source}, \mathrm{transform}, \mathrm{eventTimeWindow}, \mathrm{freshnessSLO}, \mathrm{dtype}, \mathrm{defaultPolicy}, \mathrm{version} )
```

For example: name: user_video_skips_10m entity: user source: engagement_events window: event-time 10 minutes freshness_slo: 5 seconds version: 17 That definition should drive both streaming and offline reconstruction as much as practical. The goal is to avoid: online implementation: $f_{\mathrm{online}}(x)$ and independently written training implementation: $f_{\mathrm{offline}}(x)$ that gradually diverge.

**Training-serving skew is one of the biggest risks.** Suppose online service defines: $`\text{watch-count}_{1h}`$ as events occurring in: $[t-60m,t]$ using event time. But training pipeline accidentally uses ingestion time. Delayed mobile events then produce different values offline and online. The model is trained under one distribution and served under another. That can silently destroy ranking quality even when model code is perfect. Therefore a strong design should aim for:

```math
\mathrm{FeatureDefinition}_{\mathrm{training}} \approx \mathrm{FeatureDefinition}_{\mathrm{serving}}
```

and automatically compare them.

**Point-in-time correctness.** This is arguably the single most important offline requirement. Suppose an impression happened at $t_i$. Every training feature for that impression must be computed only from information available at or before: $t_i$. Formally: $F_i = F(x,\le t_i)$. Never: $F(x,\le t_{\mathrm{today}})$. If today's creator CTR is joined to last month's impression, the model learns future information. Offline metrics become artificially excellent. Production performance collapses.

**As-of joins.** Historical training generation therefore requires joins like:

```math
\mathrm{Feature}(\mathrm{entity},t) = \text{latest feature snapshot with timestamp}\le t
```

For slowly changing features this can use versioned snapshots. For aggregates, reconstruct from event logs or materialized historical state. The training platform should expose an explicit: get_feature(entity, as_of_time) semantic rather than ordinary latest-value lookup.

**Event time versus processing time.** Every behavioral event should carry at least: $t_{\mathrm{event}}$ and $t_{\mathrm{ingest}}$. A user watches at: 12:00:00. Phone temporarily offline. Event arrives: 12:05:00. For a 10-minute behavioral window evaluated at 12:03, that event conceptually belongs in the window but was not actually available to serving. This reveals a subtle point: historical feature reconstruction may need two notions: “what physically happened by t” versus “what production actually knew by t.” For training-serving fidelity, often the second is what you want $t_{\mathrm{ingest}}\le t_{\mathrm{decision}}$. For scientific behavioral analysis, event-time semantics may be different. The platform should make the choice explicit.

**Streaming state.** For features such as: last 10 viewed videos, clicks in 5 minutes, time since last ad exposure, current session topic, you need stateful stream processing. Each event updates keyed state:

```math
\mathrm{State}_u(t+1)=g(\mathrm{State}_u(t),\mathrm{event}_t)
```

The processor maintains windows, counters, decayed aggregates, or short sequences. State must be partitioned by entity key such as user ID.

**Windowed aggregates.** Examples:

```math
\mathrm{count}_{5m}, \quad \mathrm{count}_{1h}, \quad \mathrm{sum}_{24h}, \quad \mathrm{uniqueCreators}_{7d}
```

For exponentially decayed signal:

```math
s_t = e^{-\lambda\Delta t}s_{t-1}+x_t
```

Decay avoids maintaining arbitrary event history while giving recent events greater weight. These incremental representations are ideal for online state.

**Exact unique counts can be expensive.** For $`\text{unique-creators}_{30d}`$, storing exact set for billions of users can be enormous. Use sketches where error is acceptable: HyperLogLog-like cardinality estimation, Bloom-like membership structures, count-min sketches for frequencies. A strong system design distinguishes where approximation is safe.

**Feature freshness SLOs.** Not all features deserve second-level updates. Suppose: current session state: <1s. recent engagement: <5s. creator popularity: <5min. long-term preference: <6h. country: <1d. These SLOs determine cost. If you update everything every second, the platform becomes unnecessarily expensive. If you update everything daily, personalization is stale. Freshness should be a property of the feature contract.

**Online representation should combine slow and fast state.** For user u:

```math
z_u = \mathrm{Combine}( z_u^{\mathrm{long}}, z_u^{\mathrm{session}}, c_t )
```

Here: $z_u^{\mathrm{long}}$ may be a periodically trained embedding. $z_u^{\mathrm{session}}$ updates from recent interactions.

$c_t$ contains request context. This is much more efficient than retraining or rewriting a full embedding on every click.

**Session embedding updates.** Suppose user watches item embeddings: $v_1,v_2,\dots$. A lightweight online representation might be $s_t = \alpha s_{t-1} + (1-\alpha)v_t$. Or a learned recurrent/update network. Then the ranking request gets: long-term user vector plus: session delta. This provides second-level personalization without constant large-model retraining.

**Why not update a global user embedding table every click?** Because billions of rapid sparse writes create: write amplification, consistency problems, hot keys, training-serving coupling. Instead separate: stable representation from: fast session state. Periodically fold session/history into the long-term embedding through training.

**Sparse embedding scale.** Suppose 3B users, embedding dimension: 128, FP16. Raw user table: $3B\times128\times2 = 768\mathrm{GB}$. Add: items, creators, campaigns, interests, groups, queries. You quickly reach multiple terabytes or much more. One GPU cannot hold these tables. Sparse embedding infrastructure is mandatory.

**Sparse and dense model parameters should be treated differently.** Dense network weights are touched for every example. Sparse embedding rows only for IDs present in batch. Dense parameters favor: GPU data parallelism/all-reduce. Sparse tables favor: sharded lookup/update infrastructure. Therefore recommendation training is often architecturally:

**sparse distributed embeddings + dense accelerator model.**

Simply saying “use DDP” is incomplete.

**Embedding sharding strategies.** You can shard by table, rows, or columns. Table-wise sharding places whole feature tables on different workers. Simple, but one giant user table cannot fit. Row-wise sharding hashes IDs across servers. Scales large tables, but every batch may fan out. Column-wise sharding splits embedding dimension. Useful in some architectures but creates reconstruction communication. Hybrid sharding is often necessary. The scheduler should consider table size, access frequency, and communication.

**All-to-all communication.** Suppose each trainer batch contains IDs owned by many embedding shards. Trainer sends lookup requests. Shards return vectors. Then gradients/updates flow back. This resembles sparse all-to-all rather than dense all-reduce. At large scale, communication can dominate compute. Batch IDs by destination shard and fuse requests.

**Hot embeddings.** Entity access follows a heavy-tail distribution. Popular creators/items may appear constantly. Cache hot rows in: GPU HBM, host RAM, edge embedding cache. If top: 1% of rows covers: 50% of accesses, cache can dramatically reduce network load. But updates introduce coherence issues.

**Cache consistency.** For inference embeddings that update every few hours, stale replicas may be acceptable. For rapidly changing campaign budget state, they are not. Again, feature semantics determine consistency. Potential consistency classes: eventually consistent, bounded-staleness, strong/current. Do not claim everything needs strong consistency. That would be too expensive.

**Online feature-store access pattern.** Avoid: get feature A get feature B get feature C... across remote network. Instead entity service should return packed record: $`\mathrm{Blob}_u= [F_1,F_2,\dots,F_n]`$. Similarly item service returns $`\mathrm{Blob}_i`$. Then ranker performs a small number of batched reads. RPC count is as important as payload bytes.

**Candidate-side feature attachment.** Better still, candidate retrieval can attach frequently required metadata: creator ID, content age, language, static embedding, quality scores. Then downstream ranker avoids a second lookup. This is essentially pushing data toward where it will be consumed. At Meta-like scale, eliminating one remote lookup per candidate can be enormous.

**Precomputed feature transforms.** Suppose ranker contains: $h_i=g(x_i)$ where g depends only on item features. Compute $h_i$ offline. Online model computes $\mathrm{score}(u,i) = f(h_u,h_i,c)$. This lowers online FLOPs and feature bandwidth. If item changes slowly, it is an obvious optimization.

**Hot-key handling.** A celebrity or viral Reel can generate enormous traffic to one key. Naïve key-value shard receives disproportionate QPS. Solutions include: replication of hot keys, read-through cache, adaptive shard replication, client-side caching. For read-mostly values, replication is straightforward. For heavily updated hot values, consistency becomes harder.

**Hot counters.** Suppose global view count increments millions of times/s. Do not serialize through one row. Use sharded counters: $C=\sum_{j=1}^k C_j$. Aggregate asynchronously. If exact instantaneous value is not required, approximate/materialized totals are sufficient. Ranking generally needs a recent popularity estimate, not financial-ledger-level exactness.

**Popularity smoothing.** Raw view velocity is noisy and can form positive feedback. Use normalized/decayed statistics rather than raw count. For example:

```math
\mathrm{popularity}_t = e^{-\lambda\Delta t}\mathrm{popularity}_{t-1} + \mathrm{newViews}_t
```

Potentially normalize by exposure. Otherwise the feature simply encodes prior policy.

**Feature availability versus feature value.** A feature service outage creates a dangerous pattern: missing feature becomes zero. For some signals: zero is a valid semantic value. So the model cannot distinguish: “user has zero prior reports” from: “report feature unavailable.” Represent: value plus: missingness/quality metadata. Do not silently zero-fill critical features.

**Missingness policy belongs in feature definition.** For each feature declare fallback: last-known value, population default, missing indicator, request fail. For example: country missing → perhaps request cannot use locale-specific candidate path. Recent watch count missing → use last-known + missing flag. Ad frequency cap missing → perhaps fail conservatively because showing too many ads is unacceptable. Fallback semantics are feature-specific.

**Feature materialization and backfills.** Suppose a new model needs the feature creator-watch-completion over 30 days. You need historical values for months of training data. Run a backfill from event lake. But then also build online streaming updater. The platform should make those two implementations semantically equivalent. A common workflow is: define feature, backfill historical snapshots, validate, start streaming updates, mark feature production-ready.

**Avoid serving partially backfilled data.** Suppose 60% of entities have new feature. If model assumes complete coverage: severe distribution shift. Feature registry should track readiness: $`\mathrm{coverage}=99.99\%`$ before promotion. During migration, use: old version, dual read, or explicit missingness. Do not silently mix.

**Backfill correctness.** Historical backfills can consume huge compute and accidentally use present-day lookup tables. For point-in-time training, all joins must respect historical versions. This includes: taxonomy changes, creator category, privacy state, country mapping. A backfill is not just recomputing latest features over old rows.

**Schema evolution.** Feature changes include: rename, dtype change, bucket boundaries, new normalization, new semantic definition. Changing: watch_count from 24 hours to 7 days but keeping same name is unacceptable. Semantic change should produce new version. For example $\mathrm{user}.\text{watch-count}:v17$. Models explicitly depend on version.

**Backward compatibility.** During model migration: old model needs v17. new model needs v18. Serve both until old model retired. The feature platform should support multi-version reads temporarily. Then garbage-collect unused versions.

**Feature registry dependency graph.** Model: $M_7$ depends on: $F_{12},F_{18},F_{33}$. Feature $F_{33}$ depends on event source and transform. If upstream data source breaks, registry can identify affected models. This blast-radius analysis is extremely valuable.

**Training-serving validation.** Before deployment, replay real requests. Compare online value: $F_{\mathrm{online}}$ with independently reconstructed offline value: $F_{\mathrm{offline}}$. Measure: exact-match rate, absolute difference, missingness difference, distribution drift. For deterministic features: should nearly match exactly. This catches skew before model launch.

**Feature canaries.** Maintain known entities with expected values. Example synthetic user generates known sequence: view A, skip B, view C. Expected: $`\text{watch-count}_{5m}=2`$. Run through production streaming pipeline. If value differs: feature system incident. This tests the whole online path.

**Data quality monitors.** For each feature track: coverage, mean, variance, quantiles, missing rate, update latency, cardinality. A feature suddenly becoming all zero should trigger alert before ranking metrics degrade. ML systems need feature observability, not just service uptime.

**Distribution drift versus pipeline breakage.** Suppose average sports-watch affinity rises due major tournament. That may be genuine drift. If all affinity values become exactly: 0.0, likely pipeline bug. Compare with raw event volumes and related features. Do not automatically roll back on any distribution change.

**Upstream-data incident blast radius.** One corrupt event producer can affect: Feed, Reels, Ads simultaneously if all consume same feature platform. Shared infrastructure improves leverage but increases blast radius. Use: validation at ingestion, feature-level quarantine, version pinning, rollback. Do not let malformed upstream events instantly overwrite production state.

**Quarantine.** If source event schema changes unexpectedly: route to quarantine. Do not parse malformed fields as defaults. Schema compatibility checks should happen at ingestion. This protects all downstream models.

**Event schemas.** Every event type should be versioned: impression, click, watch, follow, hide. Producers and consumers agree on contract. Unknown enum or missing critical field should be detectable. At large scale, silent schema drift is dangerous.

**Duplicate events.** Mobile clients retry. Event IDs allow deduplication. If one watch becomes five duplicate events: user state and training labels become corrupted. Use eventID and dedup windows. Exact global dedup may be expensive; choose appropriate semantics.

**Late events.** Streaming processor needs watermarks/bounded lateness. For an online ranker, a 2-hour-late event is often not useful for current session state. For historical training, it may still matter. So online and offline may intentionally treat lateness differently while preserving declared semantics. This is a nuanced but important point.

**Feature TTLs.** Some online state should expire. Session features: minutes/hours. Temporary campaign state: campaign lifecycle. Long-term embeddings: months. TTL prevents stale state and controls storage. But expiration must not unexpectedly turn valid feature into missing without model awareness.

**User deletion and privacy propagation.** If user requests deletion or policy requires erasure, removal may need to propagate through: online state, offline feature snapshots, training datasets, embeddings, caches, derived aggregates depending applicable policy. This is not one key-value delete. Data lineage is required.

**Derived embeddings complicate deletion.** Suppose user events contributed gradient updates to shared model. Exact “untraining” may be difficult. Operational requirements depend on policy and legal framework. But at minimum, per-user stored state and derived artifacts that are required to be erased must be discoverable. The system should track lineage rather than pretending embeddings are magically anonymous.

**Access control.** Different models/products should only access permitted features. Feature registry has ACL/purpose metadata. Ads may not be allowed to consume every feature available to Feed. A feature being technically present does not imply policy authorization. This is another hard boundary.

**Feature-level policy.** Metadata might include: allowed products, retention class, sensitivity, geographic restrictions. Feature service checks caller identity. Do not rely on model developers remembering privacy requirements manually.

**Multi-region architecture.** Users expect low latency globally. Replicate read-mostly features regionally. Session state should preferably live near user traffic. Cross-region synchronous reads are too expensive. But user may travel or traffic may fail over. Need state migration/reconstruction strategy.

**Session-state failover.** If region A fails: region B may not have latest 5 seconds of session state. Options: accept bounded staleness, reconstruct from durable event stream, replicate critical state asynchronously. For recommendation, bounded staleness may be acceptable. Do not spend financial-transaction-level consistency budget unnecessarily.

**Consistency classes.** I would explicitly classify state. Long-term embeddings: eventual consistency. Session representation: low-seconds bounded staleness. Privacy/eligibility block: stronger/fail-closed. Ads budget: different specialized system. A mature platform exposes consistency semantics instead of pretending one model fits all.

**Online store sharding.** Shard by entity ID: $\mathrm{shard}=h(\mathrm{entityID})\bmod N$. Pros: balanced average load. Cons: hot entities. Use dynamic replication for read hotspots. For user state, users generally naturally spread. For globally popular content, hot-key strategies needed.

**Resharding.** As capacity grows: consistent hashing or virtual shards reduce movement. Do not tie data permanently to physical node. Shard mapping lives in control plane. During resharding: dual-read/replicate, then cut over. Avoid global downtime.

**Replication.** Read availability needs replicas. Writes go to primary/leader or distributed mechanism depending state type. For eventual features, asynchronous replication often sufficient. Again, consistency depends on semantics.

**Cache hierarchy.** Potential: GPU local, host process, regional distributed cache, backing feature store. Hot stable features can reside close to ranker. But every cache layer risks staleness. Cache key includes: feature version and: entity. TTL follows freshness SLO.

**Cache invalidation.** For rapidly changing features: push invalidation or very short TTL. For slow embeddings: long TTL. Do not globally use one TTL. This sounds obvious but is essential in system design.

**Batching feature requests.** Ranker receives 200 items. One RPC: multi_get(item_ids, feature_bundle=v27) rather than 200 RPCs. Batching dramatically reduces network overhead and per-request metadata. Feature store API should be bulk-first.

**Compression.** Feature blobs can be compressed/quantized. Embeddings particularly. For online inference, FP16/INT8 embeddings may be enough. Measure ranking impact. Network bandwidth can be as important as storage. Quantization is an end-to-end serving choice.

**Learned embeddings versus raw features.** Not every raw interaction should reach ranker. Compress history through: user embedding, topic affinities, sequence encoder. But raw recent events may still carry information embeddings miss. Hybrid architecture: compressed long-term state + explicit recent sequence. This is common and logical.

**Representation versioning.** User embedding generated by: encoder v12 is not necessarily compatible with item embedding: encoder v13. Version pair. A ranking model manifest should specify: userEmbedding=v12, itemEmbedding=v12. During migration, dual-compute/dual-store if needed.

**Embedding refresh rollout.** New representation model: backfill item embeddings. Backfill users or generate lazily. Build new ANN index. Shadow. Then atomically switch compatible components. The multi-component migration is more complex than deploying one neural checkpoint.

**Lazy user-embedding migration.** Recomputing 3B user vectors immediately may be expensive. Possible: compute on access, cache vNew, background backfill. But model must tolerate mixed migration state or route users consistently. Prefer explicit version compatibility.

**Online embedding training.** Could update embeddings incrementally from fresh events. Advantages: rapid adaptation. Risks: unstable representation space, serving/index mismatch, feedback amplification. A safe architecture separates experimental fresh representations from stable released space.

**Feedback-loop risk in features.** Suppose popularity feature depends on impressions generated by current ranker. Then:

```math
\mathrm{Rank} \rightarrow \mathrm{Exposure} \rightarrow \mathrm{Popularity} \rightarrow \mathrm{Rank}
```

Feature platform should retain exposure-normalized signals where appropriate. Otherwise serving state embeds policy bias. Features are not neutral measurements.

**Propensity-aware features.** Instead of raw clicks: estimated response conditional on exposure. Or normalize by impression count. Still not fully causal. But better than absolute counts. This connects feature design to feedback-loop safety.

**Real-time anomaly feature.** If an item suddenly gets huge engagement: could be viral. Could be bot attack. Feature pipeline can incorporate trust/abuse signals. Ranking should not blindly amplify raw velocity. At Meta scale, recommendation and integrity infrastructure are coupled.

**Training data assembly.** For every impression: join labels, user features as of impression, item features as of impression, context, model/policy version. Then produce immutable training shard. This allows exact provenance. Training should never query latest feature store directly while iterating old examples.

**Immutable dataset manifests.** Training run references: DatasetVersion. Manifest identifies: source date ranges, feature versions, label definitions, filters. This is critical for reproducibility. If feature store changes tomorrow, yesterday's training run remains reproducible.

**Recomputing features versus storing snapshots.** Storing every feature value at every impression is enormous. Recomputing from event logs saves storage but costs compute. Hybrid: store hard-to-reproduce high-value features, recompute others from immutable source logs. Choose based on: cost, reproducibility, retention.

**Materialized historical features.** Frequently used features can be periodically snapshotted. Training as-of join uses nearest historical materialization plus deltas. This reduces repeated computation. Feature platform becomes a temporal database.

**Backfill economics.** A seemingly simple feature over: trillions of events can cost enormous CPU-hours. Before launching, estimate: events scanned, bytes, compute. Feature author should see expected backfill cost. This is good platform ergonomics.

**Feature ownership.** Each production feature should have: owner, definition, SLO, downstream consumers. If broken: on-call knows who handles it. Unowned features become technical debt and operational risk.

**Deprecation.** A feature unused by all models can be retired. Registry tracks dependencies. This saves: storage, streaming compute, operational complexity. Feature stores otherwise accumulate thousands of zombie pipelines.

**Release gates.** A feature becomes production-ready only after: historical backfill coverage, online freshness, online/offline parity, missingness checks, load tests, privacy/ACL checks. Then models may depend on it. This prevents “it exists, so use it” failures.

**Platform load testing.** One new ranker can multiply QPS on a feature bundle. Before model release, capacity replay estimates: lookup QPS, bytes/s, hot keys, cache-hit changes. Model release should not unexpectedly overload shared feature infrastructure.

**Feature budget per model.** Ranking teams should have feature-cost visibility. A 0.02% metric gain requiring: 10× feature bandwidth may not be worth it. Expose: latency, bytes, compute per feature group. This encourages efficient model design.

**Feature selection becomes a systems problem.** Offline model may benefit from 10,000 features. Online latency may not. Choose frontier of: quality versus: serving cost/freshness/reliability. This is why feature-platform design and model architecture cannot be separated completely.

**Failure: all ranking products degrade simultaneously.** Suspect shared feature/event infrastructure before assuming every model broke. Check: ingestion, stream processors, feature store, embedding service. Shared dependency creates correlated failures. A strong incident response starts with blast-radius topology.

**Failure: model score distribution suddenly shifts.** Check features first: missingness, mean/variance, schema. A model can be unchanged but receive corrupted inputs. Feature health should be in ranking dashboard.

**Failure: only fresh content degrades.** Check: item embedding generation, delta index, new-item features, event lag. Slice by item age. This quickly localizes fresh-data path.

**Failure: personalization reacts 20 minutes late.** Inspect end-to-end freshness: client event

```math
\rightarrow \mathrm{ingestion} \rightarrow \mathrm{stream} \mathrm{processing} \rightarrow \mathrm{state} \mathrm{store} \rightarrow \mathrm{cache}
```

Measure timestamps at each hop. Do not merely inspect streaming job CPU.

**Failure: online and offline metrics diverge.** Potential training-serving skew. Compare feature parity. Could be: different normalization, late-event semantics, cache staleness, wrong feature version. This is one of the first checks.

**Failure: feature store p99 rises, CPU normal.** Possible: hot keys, network, cache misses, storage compaction, one slow shard. Look at per-shard and key-frequency distributions. Average utilization hides skew.

**Failure: celebrity post causes one shard overload.** Hot-key problem. Replicate item feature. Shard counters. Avoid centralized mutable row. Adaptive hot-key detection should exist.

**Failure: a new feature causes 30% more latency.** Maybe every candidate triggers remote RPC. Move feature into packed blob. Precompute item-side transform. Or drop if marginal quality low. Architecture should make feature cost visible during development.

**Failure: backfill contaminates training with future data.** Point-in-time join bug. Invalidate datasets/models trained from it. Fix historical version semantics. Add regression tests. This is a high-severity ML-data incident because offline results are untrustworthy.

**Failure: missing feature becomes zero and recommendations collapse.** Fallback bug. Use explicit missingness. Critical feature definitions should specify safe behavior. Never allow infrastructure error to masquerade as real zero.

**Failure: embedding service returns mixed versions.** Representation-space incompatibility. Could destroy ANN/ranking quality instantly. Include version in request/response. Model should reject incompatible embedding version rather than silently proceed.

**Failure: cache masks source outage.** Cache hit rate remains high initially. System appears healthy. As entries expire, failure suddenly explodes. Monitor source health independently of cache. Also monitor age of served values. This is a subtle production concern.

**Failure: cache returns very stale user state.** Recommendation seems “stuck.” Track: feature age in addition to cache hit. A 99% cache-hit rate can be terrible if data is stale. Freshness is part of correctness.

**Failure: one region differs from all others.** Check: feature replication lag, schema/version skew, local cache, event ingestion. Region-local data path may have drifted. Global model itself may be fine.

**Failure: privacy block not reflected quickly enough.** This is not ordinary stale personalization. For privacy/eligibility state, use stronger invalidation/fail-closed semantics. Consistency requirements are feature-specific. This is why one generic eventual-consistency feature store is insufficient.

**Failure: training throughput drops after larger embeddings.** Sparse lookup/all-to-all bottleneck. Inspect: embedding network traffic, cache hit, shard imbalance. Dense GPU MFU may be low because trainers wait on embeddings. Recommendation training bottleneck differs from LLM training.

**Failure: embedding shard hot during training.** Some IDs are extremely frequent. Cache hot rows locally. Repartition. Potentially duplicate read-mostly embeddings. For updated rows, merge gradients carefully. Zipfian access must be expected.

**Failure: continuous embedding updates destabilize ANN.** Representation space moves faster than index refresh. Candidates become inconsistent. Solutions: slower release cadence, versioned frozen encoder/index pairs, incremental index refresh with compatibility guarantees. Do not let training and serving spaces drift independently.

**Failure: event schema change sends counts 1000× larger.** Ingestion validation should detect range/distribution anomaly. Quarantine. Do not allow one producer deployment to poison every model. Shared data infrastructure needs defensive validation.

**Failure: user deletion doesn't clear recommendation memory.** Check: online state, embedding cache, persistent memory tables, derived feature materializations. Deletion needs lineage and asynchronous completion tracking. A request is not complete until all required stores acknowledge.

**Observability dashboard.** I would expose jointly: feature QPS, p50/p99 read latency, cache hit, feature age, missing rate, stream-processing lag, online/offline parity, shard skew, embedding lookup time, backfill status, downstream model impact. The critical question is not: “Is the feature service up?” It is:

**Are models receiving the correct feature values at the required freshness?**

**Strong 5-minute Meta-style answer.** A strong condensed answer would sound like: “I would separate the platform by feature semantics rather than build one generic key-value store. Static profile state, minute-level aggregates, second-level session features, and huge learned embeddings have different freshness and consistency requirements. A versioned feature registry defines source, transform, entity, event-time semantics, freshness SLO and fallback behavior, and that same definition drives online computation and point-in-time historical reconstruction.” Then: “The online path ingests immutable events, stateful stream processors update user and item state, and ranking services perform bulk feature reads from packed records and caches rather than one RPC per feature or candidate. Long-term user embeddings are combined with a rapidly updated session representation, which gives second-level personalization without rewriting a global multi-billion-user embedding table on every click.” Then: “For training, every impression joins features as they were actually available at decision time. Point-in-time correctness is mandatory; joining today's aggregates to yesterday's impressions is leakage. I continuously compare online values with offline reconstructed values and use synthetic feature canaries to catch training-serving skew.” Then: “Large sparse embedding tables are sharded and cached differently from dense ranking weights because lookup/update traffic is sparse all-to-all rather than dense all-reduce. Hot entities require adaptive replication or sharded counters, and representation versions are explicit so a user encoder, item encoder, and ANN index cannot silently operate in incompatible spaces.” Finally: “The platform treats schema evolution, backfills, privacy/deletion and blast radius as first-class problems. Features are promoted only after coverage, parity, freshness, load and policy checks; missing values have explicit semantics rather than silently becoming zero; and every model declares its feature dependencies so an upstream incident can be localized and rolled back quickly.”

That is the answer structure to internalize. 

**What separates a senior answer.** A medium answer says: “Use Kafka, Flink, an online feature store, and an offline warehouse.” A senior answer immediately computes that per-candidate remote lookups can imply tens of billions of reads per second; defines features through temporal semantics and freshness rather than only names; understands the subtle distinction between event time and what production actually knew at decision time; makes point-in-time correctness an invariant; separates sparse embedding all-to-all from dense-model synchronization; recognizes hot-key and cache-staleness failures; treats embedding/index versions as coupled artifacts; and designs feature missingness, backfills, schema evolution, privacy deletion, and blast-radius controls before they become incidents. That is the Meta-scale feature-platform system-design level to target.

### Expert check: Mock 3 (real-time feature and embedding platform)

**Caching is a popularity calculation.** The mock computes 20 billion feature reads per second and concludes that caching and locality are needed. How much a cache absorbs follows from popularity. Under Zipf popularity with exponent 1 over a billion entities, a cache holding the hottest million serves 68% of reads, ten million 78%, and a hundred million 89%. Even the largest cache leaves 2.2 billion misses per second for the backing store. Feature packing (one read per entity, not per feature) and request-level batching are therefore needed in addition to caching. The miss traffic, not the hit rate, sizes the store (Chapter 73, "Serving features online"; Chapter 100's feature-platform design uses the same formula).

**Rubric: what fails the bar.** A candidate fails who designs per-feature RPCs, ignores training–serving skew, backfills a feature without point-in-time correctness, or lets one producer's bad data reach every surface without validation. A candidate passes who sizes reads, misses and memory, defines feature contracts with freshness and versioning, and isolates blast radius with canaries and per-consumer rollout.

## Mock 4: Design a Graph-Based Recommendation and Social-Discovery System at Meta Scale

> **Interview prompt.** Design a graph-based recommendation and social-discovery system at Meta scale.

> **What this mock combines.** This mock covers friend/follow graphs with billions of nodes and trillions of edges, high-degree celebrity nodes, online graph updates, candidate generation from multi-hop neighborhoods, graph embeddings and GNN training, temporal graph features, graph partitioning, neighbor sampling, distributed training, graph-serving latency, privacy/block edges, cold start, link prediction, community discovery, leakage and feedback effects, and the critical distinction between using the graph as a data structure for retrieval and using it as a learned representation for prediction.

Assume the interviewer asks: “Design a graph-based recommendation system for people, creators, groups, communities, or content. The graph has billions of nodes and potentially trillions of edges. It must support online updates, multi-hop retrieval, learned graph representations, privacy/block constraints, high-degree nodes, and low-latency serving.” The core distinction is:

```math
\text{Graph as retrieval/index structure} \neq \text{Graph as learned representation}.
```

A strong answer uses both. The first answers: Which candidates are structurally reachable or relevant? The second answers: Given graph context and other features, how valuable is this candidate? The overall system is:

**Graph Store → Candidate Generation → Graph Features / Embeddings → Ranking → Feedback**

with strong access-control and temporal semantics throughout.

**Clarify the product surface.** I would first ask what we are recommending. Possible targets: people you may know, accounts to follow, groups, communities, creators, pages, events, content. The graph and objective differ substantially. For people-you-may-know: social proximity and mutual connections matter strongly. For creator discovery: interest similarity plus graph affinity. For groups: community overlap and topic relevance. For Feed/Reels content: graph signals are one candidate source among many. The architecture should be generic enough to support several graph-based products, but the ranking objective is product-specific.

**Define the graph.** Let: $G=(V,E)$. Nodes may include heterogeneous entity types: users, creators, groups, pages, content, topics. Edges may include: friendship, follow, membership, interaction, view, message, comment, shared-interest. So this is often not one homogeneous social graph but a heterogeneous temporal graph. Represent an edge as $e=(u,v,\mathrm{type},t,\mathrm{metadata})$. Metadata can include: direction, weight, privacy, confidence, recency.

**Scale assumptions.** Suppose $|V|=5B$ nodes. And perhaps $|E|=10^{12}-10^{13}$ edges across all graph types. If one edge record averages only: 32 bytes, then $10^{12}\times32 = 32\mathrm{TB}$ and $10^{13}\times32 = 320\mathrm{TB}$. Replication and indexes multiply this. The graph must therefore be sharded and heavily indexed.

**Online request scale.** Suppose 1M recommendation requests/s. A request cannot traverse an arbitrary multi-hop neighborhood synchronously. If average degree is 500 then naïve two-hop expansion can reach $500^2 = 250K$ nodes. Three-hop: 125M. Combinatorial explosion is immediate. Candidate generation must be bounded.

**High-level architecture.**

```text
                         User Request
                              |
                              v
                    User / Context State
                              |
                +-------------+-------------+
                |                           |
                v                           v
        Graph Candidate Sources      Embedding Retrieval
        mutuals / follows / groups       ANN / learned graph vec
                |                           |
                +-------------+-------------+
                              |
                              v
                    Candidate Dedup / ACL
                              |
                              v
                     Graph Feature Service
                              |
                              v
                        Pre-ranker
                              |
                              v
                       Heavy Ranker
                              |
                              v
                      Final Suggestions
                              |
                              v
                        Event Logging
                              |
                              v
                Graph / Embedding Training
```

There are two data planes:

1. graph storage and traversal;
2. learned graph representation and ranking.

**Graph storage.** At minimum need efficient access to: out-neighbors, in-neighbors, edge type, edge timestamps, possibly edge weights. A natural storage abstraction:

```math
\mathrm{Adj}[u,\mathrm{type}] \rightarrow \lbrace (v,t,w,\dots)\rbrace
```

For large graphs, adjacency lists are partitioned by source node. This makes one-hop retrieval efficient.

**Directed versus undirected edges.** Friendship: approximately symmetric. Follow: directed. Interaction: often directed and weighted. Group membership: user → group. These semantics matter. Do not flatten them blindly into one undifferentiated adjacency list. A good graph platform preserves edge type.

**High-degree nodes.** Celebrity account with 100M followers. You cannot materialize every follower relationship in every synchronous operation. High-degree nodes cause: hot partitions, large fanout, huge neighborhood expansion. Need special treatment.

**Degree-aware execution.** Possible policies: low-degree nodes: ordinary adjacency retrieval. high-degree nodes: sampled neighbors, precomputed summaries, special shards, partitioned adjacency. Candidate generation should never blindly enumerate a 100M-degree node.

**Graph partitioning.** Simplest: hash node ID. Advantages: balanced storage. Disadvantages: neighbors scattered across machines. Community-aware partitioning: more locality. But graph evolves and partitioning is expensive. At very large scale, practical systems often combine simple partitioning with replication/caching of hot graph regions. Interview point:

**perfect graph partitioning is not worth excessive migration complexity.**

**Edge updates.** Social graph changes constantly: follow, unfollow, block, join, leave. These updates should appear online quickly. Write path:

```text
edge event
   |
validation
   |
durable log
   |
graph store update
   |
cache invalidation
   |
downstream feature/embedding updates
```

The durable log enables replay and downstream training.

**Privacy and block edges are stronger than recommendation edges.** Suppose user A blocks B. Then B must not reappear because some stale ANN index says they are similar. This is a hard exclusion. At serving:

```math
\mathrm{CandidateSet} \leftarrow \mathrm{CandidateSet}\setminus \mathrm{Blocked}/\mathrm{Forbidden}
```

These constraints should be rechecked close to serving time. Do not rely only on embedding/index freshness.

**Privacy policy belongs before final display.** Graph embeddings can encode old relationships. Even if embedding still reflects a deleted edge: the final candidate must obey current ACL/block state. This is important:

**learned representation may be stale; authorization cannot be.**

**Candidate generation: mutual neighbors.** Classic people recommendation: $\mathrm{score}(u,v) = |N(u)\cap N(v)|$. Mutual friends are powerful. But computing exact intersection for every possible v is expensive. Generate candidates from $N_2(u) = \bigcup_{x\in N(u)}N(x)$. Then aggregate counts. Need degree caps and filtering.

**Two-hop candidate generation.** For each direct neighbor x: sample or retrieve subset of N(x). Accumulate candidate statistics: mutual count, weighted mutual count, recency. Then select top: K. This turns enormous two-hop expansion into bounded aggregation.

**Weighted mutual connections.** Not all mutuals equal. A close friend may carry more signal than weak acquaintance. Weight mutual path:

```math
\mathrm{score}(u,v) = \sum_{x\in N(u)\cap N(v)} w(u,x)w(x,v)
```

Weights can encode: interaction strength, recency, relationship type. This is still cheap enough for precomputation or bounded traversal.

**Adamic-Adar intuition.** Popular intermediary is less informative. Weight: $\frac{1}{\log \mathrm{deg}(x)}$. Then:

```math
\mathrm{AA}(u,v) = \sum_{x\in N(u)\cap N(v)} \frac{1}{\log \mathrm{deg}(x)}
```

A shared connection with a celebrity-like node contributes less. This is a classic graph recommendation baseline worth remembering.

**Jaccard similarity.**

```math
J(u,v) = \frac{|N(u)\cap N(v)|} {|N(u)\cup N(v)|}
```

This normalizes for degree. Useful baseline. But exact computation at large scale may still be expensive. Approximate/set-sketch methods can help.

**Personalized PageRank.** Another graph-retrieval idea: random walk with restart around user. Conceptually: $r = \alpha e_u + (1-\alpha)P^\top r$. High score means structurally close. But exact per-request PageRank over global graph is impossible. Use: precomputation, approximation, localized push, random-walk sampling.

**Random-walk candidate generation.** Sample paths:

```math
u\rightarrow v_1\rightarrow v_2\rightarrow...
```

with restart. Nodes frequently visited become candidates. Advantages: captures multi-hop structure. Disadvantages: variance, hot-node bias, serving cost. Can be precomputed into neighborhood summaries.

**Precomputed graph candidate lists.** For each active user, periodically materialize: top potential connections, top communities, top creators. Then request-time system combines: precomputed graph candidates with: fresh deltas. This lowers latency. But freshness matters.

**Base + delta graph candidates.** Same pattern as ANN indexes. Base: periodic offline graph candidate computation. Delta: recent follows/interactions. Final: $C=C_{\mathrm{base}}\cup C_{\mathrm{delta}}$. This lets recommendations react quickly without recomputing global graph continuously.

**New edge effect.** Suppose user follows a new creator. Within seconds: candidate system should perhaps recommend related creators/groups. Streaming delta can inject new neighborhood information immediately. Full graph embeddings may update later. This is why learned graph representation and real-time graph features should coexist.

**Graph embeddings.** Learn vector: $z_v\in\mathbb R^d$ for each node. Nearby/related nodes have useful representation similarity. Methods can include: random-walk embeddings, matrix factorization, GNN-derived embeddings, contrastive learning. Serving then uses ANN.

**Why embeddings help.** Graph traversal finds structurally local candidates. Embeddings capture: higher-order similarity, latent communities, shared interests without enumerating paths. Example: two users may share few direct neighbors but belong to similar communities. Embedding retrieval can recover them.

**Why embeddings are not enough.** They can be: stale, hard to interpret, weak on recent edges, biased toward dense/popular graph regions. Also cannot enforce current blocks/privacy. So embeddings complement graph retrieval; they do not replace it.

**Graph representation training objective.** For linked/related nodes: positive pair: $(u,v^+)$. Negative: $v^-$. A contrastive objective:

```math
L = -\log \frac {\exp(z_u^\top z_{v^+}/\tau)} {\exp(z_u^\top z_{v^+}/\tau)+ \sum_j\exp(z_u^\top z_{v_j^-}/\tau)}
```

Negative sampling strategy matters greatly.

**Negative sampling.** Uniform negatives are often too easy. Hard negatives: same geography, similar interests, second-order graph proximity but not linked. This produces stronger embeddings. But be careful: a non-edge does not necessarily mean true negative. Maybe two users simply haven't connected yet.

**Non-edge is unlabeled.** This is analogous to unexposed recommendation items. $(u,v)\notin E$ does not mean: “bad recommendation.” It may mean: no opportunity yet. Supervision needs exposure/interaction context when possible. This is a subtle but important graph ML point.

**Graph neural networks.** Generic message passing:

```math
h_v^{(l+1)} = \phi \left( h_v^{(l)}, \mathrm{AGG}\lbrace h_u^{(l)}:u\in N(v)\rbrace \right)
```

This uses neighbor features directly. Powerful, but naïve full-neighborhood expansion explodes. Large-scale GNN training therefore depends on sampling.

**Neighborhood explosion.** If average sampled degree: $d=25$ and 3 layers: $25^3=15625$ nodes per seed before overlap. With batch: 1024 seeds: potentially millions of node fetches. This is why GNN systems are often memory/network bound.

**Neighbor sampling.** Per layer sample: $k_l$ neighbors. Example $k_1=25,\quad k_2=10,\quad k_3=5$. Bounded receptive field. But sampling introduces variance/bias. Importance sampling or smarter strategies may improve efficiency.

**Temporal neighbor sampling.** For time-sensitive graph: sample only edges with $t_e\le t_{\mathrm{example}}$. Otherwise future-edge leakage. This is graph version of point-in-time correctness. Extremely important in link-prediction training.

**Leakage example.** Training on edge: A befriends B on Friday. If Thursday's feature computation includes Friday's connection: model sees target future. Offline performance becomes fake. Temporal graph training must enforce causal cutoffs.

**Heterogeneous GNNs.** Different edge types need distinct transformations: friend, follow, message, membership. Could use relation-specific message functions: $m_{u\rightarrow v}^{(r)} = W_rh_u$. Then aggregate by relation. At scale, many relation types complicate serving/training. A simpler shared backbone with edge-type embeddings may be preferable depending constraints.

**Graph features without full GNN.** Often simpler features are extremely competitive: mutual friend count, shortest-path approximations, common groups, shared interests, interaction strength, degree, community IDs. These are cheap and interpretable. Do not jump to GNN before establishing graph-feature baseline. This is a Meta-style interview expectation.

**Ranking model.** Final ranker can combine: graph structural features, graph embedding similarity, user profile, candidate profile, context, integrity/privacy features. Prediction may be $P(\mathrm{connect}|u,v,c)$ or more general utility. A common mistake is making the GNN itself responsible for entire serving policy. Better architecture separates representation from ranking.

**Multi-task link prediction.** Possible outcomes: profile visit, follow, friend request, acceptance, message, hide/block. Predict multiple stages. Example:

```math
P(\mathrm{friendship}) = P(\mathrm{request}) \times P(\mathrm{accept}|\mathrm{request})
```

This separates sender interest from receiver acceptance. Important for people recommendations.

**Two-sided utility.** People recommendation affects both parties. Sending many recommendations that user A wants but recipient B rejects creates bad experience. Objective should reflect: request probability and: accept probability. Potential score:

```math
P(\mathrm{request}|u,v) \times P(\mathrm{accept}|u,v)
```

Could also include block/report risk.

**Recipient-side harm.** A candidate may be relevant to requester but undesirable to recipient. Examples: harassment, former blocked contact, spam. Graph recommendation is not purely requester utility. This is particularly important for social connection systems.

**Hard safety/privacy filters.** Examples: block, age restrictions, private-account constraints, regional legal rules, anti-abuse policy. Apply before display. These are not just negative features. Again: $\mathrm{candidate} \in \mathrm{EligibleSet}$ first.

**Block graph.** Maintain dedicated negative-edge relation: B(u,v). Serving invariant:

```math
B(u,v)=1 \Rightarrow v\notin \mathrm{Recommendations}(u)
```

Potentially symmetric depending product policy. Strong consistency/freshness is more important here than for soft affinity signals.

**Negative social edges.** Could include: block, hide, not interested, unfollow. These carry stronger signal than mere absence of positive edge. Feature them explicitly. A graph system should model positive and negative relationships.

**Temporal interaction strength.** Define decayed interaction:

```math
w_{\mathrm{uv}}(t) = \sum_{e\in \mathrm{interactions}(u,v)} e^{-\lambda(t-t_e)}
```

Recent interactions matter more. This can feed graph weighting. Streaming system can update approximately.

**Community detection.** For groups/creator discovery: communities can be useful latent features. Methods: Louvain-like clustering, spectral approaches, embedding clustering. At huge scale, exact global recomputation is expensive. Use periodic offline clustering plus incremental updates.

**Community IDs as features.** A user may belong probabilistically to several communities. Then candidates from same/adjacent communities receive boosts. But community labels can become stale and should not be treated as immutable truth. Use as one feature/source.

**Community cold start.** New user with few graph edges: cannot infer graph community reliably. Use: content preferences, locale, onboarding, session interactions. Graph signal weight increases as evidence accumulates. Again, explicit cold-start path.

**New-node cold start.** New creator/page/group: few edges. Use content embeddings and metadata. Then controlled exploration gathers graph interactions. Graph systems need hybrid content + graph representation.

**Celebrity/high-degree bias.** Random walks and GNN aggregation naturally overrepresent high-degree nodes. A celebrity appears in many neighborhoods. Could dominate candidates. Mitigations: degree normalization, sampling correction, Adamic-Adar-like weighting, downweight global hubs. Otherwise recommendations collapse toward globally popular accounts.

**Degree normalization in GCN-style message passing.** Classic normalization: $\tilde A = D^{-1/2}\mathrm{AD}^{-1/2}$. This reduces degree effects. Conceptually important even if production architecture differs. Interviewer may probe why normalization is needed.

**Training pipeline.**

```text
Graph edge/event log
        |
        v
Temporal graph snapshots
        |
        +--> graph feature jobs
        |
        +--> random-walk / embedding corpus
        |
        +--> GNN neighbor sampler
        |
        v
Distributed training
        |
        v
Embedding / model registry
        |
        v
ANN index + ranker serving
```

The temporal graph snapshot is key for reproducibility.

**Snapshot versus live graph training.** Training directly against mutable live graph makes experiment irreproducible. Better: immutable graph snapshot or bounded event-log version. Then run uses $\mathrm{GraphVersion}=v$. For fresh incremental training, record exact cutoff and event cursor. This mirrors dataset manifests elsewhere.

**Graph snapshot size.** A full snapshot may be hundreds of TB. Do not copy per experiment. Use shared immutable base snapshot plus logical version/delta references. This reduces storage.

**Dynamic graph versioning.** Represent: $G_t=G_{\mathrm{base}}+\Delta_{t}$. Training job references: base snapshot plus: edge-log interval. Serving can similarly use base + delta. This is scalable and reproducible.

**Distributed GNN training bottleneck.** Often not dense matmul. It is: neighbor sampling, remote feature fetch, network. GPU can be idle waiting for graph data. Optimize: partition locality, sampling cache, prefetching, feature replication. This is very different from transformer training.

**CPU/GPU split.** CPU graph samplers can prepare neighborhoods. GPU handles neural compute. Pipeline: CPU sample next batch while GPU trains current. Need enough buffering to hide sampling latency. If GPU utilization low, inspect sampler before adding accelerators.

**GPU-side sampling.** For some graph layouts, move sampling closer to GPU. Can reduce CPU bottleneck. But graph memory may exceed HBM. Hybrid host/GPU caches often necessary. Again, memory hierarchy is central.

**Feature cache.** Node features for popular graph nodes are repeatedly fetched. Cache hot features near trainer. Since graph access is heavy-tailed, caching can materially reduce network. Same principle as recommender embeddings.

**Sampling cache bias.** If cache influences which neighbors are easier to sample: don't accidentally alter sampling distribution. Caching should preserve algorithm semantics. Important subtlety.

**Negative sampling infrastructure.** For billions of nodes: need efficient negative sampler. Options: uniform, degree-weighted, category constrained, hard ANN negatives. Avoid expensive global random queries per example. Precompute alias tables or distributed samplers.

**Degree-weighted negatives.** For embedding training like word2vec-style graph models: sample: $P(v)\propto \mathrm{degree}(v)^\alpha$. This exposes model to realistic popular negatives. But exact exponent is model-dependent. The key point is negative distribution changes learned representation.

**ANN serving for graph embeddings.** Store vectors: $z_v$. Query user's representation. Retrieve top: K. Then remove: existing connections, blocked candidates, privacy-ineligible candidates. Rank remaining. This is often more scalable than online multi-hop traversal for every request.

**Index update frequency.** Graph embeddings may refresh hourly/daily. Recent edges need delta path. Same pattern again: $`\mathrm{ANN}_{\mathrm{base}} + \mathrm{FreshGraphCandidates}`$. This gives stability plus responsiveness.

**Existing-edge filtering.** For people-you-may-know: do not recommend current friends/follows. Checking each candidate against graph store individually could be expensive. Use: user adjacency cache/set for efficient membership filtering. For high-degree users, compressed set representations may help.

**Membership tests.** Need $v\in N(u)?$ frequently. Exact hash set for moderate degree. Bloom filter for large degree if false positives acceptable. False positive means we might suppress a valid candidate. False negative would show existing connection, often worse. Choose data structure based on error semantics.

**Privacy membership.** For block lists, false negatives are unacceptable. Use exact/strong structure. Do not use approximate filter that might allow blocked candidate. This shows nuanced data-structure choice.

**Precompute graph features.** Mutual count for every possible pair impossible. But for candidate pairs only: compute offline/precompute. Potential cache key: (u,v). Graph feature service can materialize features for likely candidates. Request-time calculates only cheap deltas.

**Pair-feature explosion.** If 1B users each have: 1000 candidate pairs: $10^{12}$ pairs. At 32 bytes each: 32TB. Still feasible across distributed storage but expensive. Only store high-value pair features, compress, TTL. Again, capacity arithmetic matters.

**Dynamic pair features.** Mutual-friend count can change. Could recompute on demand for top candidates. Or maintain approximate cached value with TTL. Ranking often tolerates slight staleness. Privacy constraints do not. Separate soft feature freshness from hard eligibility freshness.

**Candidate source blending.** Sources: two-hop graph. ANN embedding. community. shared groups. contact-import candidate. trending creators. Each source has different bias. Pre-ranker receives source features. Final candidate pool should preserve diversity.

**Candidate-source collapse.** A learned ranker may begin selecting almost entirely ANN candidates. Then graph retrieval source gets little exposure/training. Potentially lose structural diversity. Monitor source share. Keep controlled exploration or minimum source support where justified. This is feedback-loop management.

**Exposure logging.** For every recommendation: candidate, source, rank, score, graph features, model version. Later log: click/profile visit, follow/request, accept, hide/block. Without exposure logs, non-interactions cannot be interpreted correctly.

**Label hierarchy.** For people suggestion: impression. profile click. friend request. acceptance. message after connection. Each stage has increasingly stronger evidence but lower frequency. Multi-task learning is useful.

**Delayed acceptance.** Friend request may be accepted days later. Training requires label maturation. Do not label as rejection after 10 minutes. Use explicit window: $W_{\mathrm{accept}}$. Recent requests may be censored/pending.

**Negative feedback.** Block after recommendation is strong negative. Hide is weaker but meaningful. No action after impression is ambiguous. Weight accordingly. This helps avoid mistaking absence of response for rejection.

**Feedback-loop bias.** Recommendations create new graph edges. Those edges then affect future recommendations. Loop:

```math
\mathrm{Recommendation} \rightarrow \mathrm{Connection} \rightarrow \mathrm{GraphStructure} \rightarrow \mathrm{Recommendation}
```

This can amplify homophily and popular communities. Controlled exploration and diversity are important.

**Homophily amplification.** Graph algorithms naturally prefer structurally similar users. Could reduce discovery diversity. Potential final slate constraints: different communities, new creators, cross-interest exploration. But must be justified by product objective. Measure, don't assume.

**Position bias.** Top people suggestions get more profile visits. Need exploration/propensity if using impression outcomes as training labels. Same OPE principles as recommender systems.

**Privacy leakage through graph structure.** Recommendation itself can reveal: shared memberships, contacts, relationships. For example, suggesting a sensitive group member may expose hidden association. Eligibility and privacy policy must consider whether a connection may be inferred by recommendation. This is an important social-graph-specific concern.

**"People you may know" privacy concern.** Even if edge information is technically available internally: showing candidate may reveal: phone contact linkage, location co-presence, private group membership. Therefore candidate-source metadata may influence privacy policy. Not every useful structural signal is safe to expose.

**Feature provenance.** If candidate came because of: shared private group, the system may still use that internally but must ensure product policy permits derived recommendation. Some signals may be prohibited altogether. Graph ML does not override privacy semantics.

**Abuse prevention.** Attackers may create many fake accounts to increase mutual connections. Graph recommendation is vulnerable to Sybil attacks. Need: account trust, edge trust, spam detection. Do not count all graph edges equally.

**Edge trust weights.** A new account with 1000 suspicious follows should not have same influence as established relationships. Define:

```math
w_e = f(\mathrm{accountTrust},\mathrm{interactionStrength},\mathrm{edgeAge},\dots)
```

Graph candidate generation/ranking can use trusted-weighted graph. This mitigates manipulation.

**Sybil clusters.** Fraudulent accounts densely connect to one another. Community/graph anomaly detection can identify: unusual clustering, high edge creation velocity, low genuine interaction. Graph systems often support abuse detection as well as recommendation.

**Link-prediction leakage from spam.** If spam-generated edges enter positive training data: model learns spam structure. Filter/weight training edges by integrity. Training-data trust matters.

**Contact graph.** Phone/email contact imports can be strong signals. But they are sensitive. Use strict privacy/purpose restrictions. Serving and training ACLs must reflect product rules. Do not treat contact edge as ordinary follow edge.

**Graph feature platform.** A reusable service can provide: degree, mutual count, common groups, path features, interaction weight, community IDs, embedding vectors. Different products consume approved subsets. This is similar to feature platform mock but graph-specific.

**Latency budget.** Suppose recommendation endpoint target: 150ms. Possible: user/context: 10ms. graph candidate retrieval: 30ms. ANN retrieval: 20ms. feature hydration: 30ms. ranking: 40ms. final filters/slate: 10ms. slack: 10ms. Illustrative. Multi-hop graph operations must fit within bounded retrieval budget.

**Parallel candidate sources.** Run: two-hop graph, ANN, community retrieval in parallel. Merge under deadline. Optional source can timeout gracefully. Hard block/privacy lookup cannot be skipped.

**Graph traversal tail latency.** A user with degree 20: easy. Degree 50K: expensive. Use degree-aware path: small-degree exact. large-degree sampled/precomputed. Without this, p99 explodes.

**Celebrity user request.** If user follows 20K accounts: retrieving all neighborhoods is impossible. Use: precomputed user graph summary, sample by interaction strength, ANN representation. This is a classic heavy-tail systems issue.

**Caching.** Cache: user adjacency, popular node summaries, community assignments, graph embeddings. But block/privacy updates may need invalidation stronger than ordinary graph affinity. Not all graph state gets same TTL.

**Graph edge cache.** User's direct-neighbor set is frequently used. Could cache locally with version. If update arrives: invalidate/update. For recommendation staleness of seconds might be acceptable. For block edge: stronger path. Again classify semantics.

**Multi-region.** Graph reads need low latency globally. Replicate adjacency/embeddings regionally where feasible. Writes originate in nearest region, enter durable log, propagate. Some soft graph signals can be eventually consistent. Block/privacy edge propagation should be fast/fail-safe.

**Cross-region failover.** If one region lacks latest soft follow edge: recommendation slightly stale. If it lacks latest block edge: potential privacy incident. Therefore keep a stronger globally propagated deny-list path. This separation is a senior design point.

**Graph training in multiple regions.** Usually central/shared offline datasets with regional access or copies. Need data residency constraints. Some edge types may not be transferable across regions. Graph model training must respect data governance.

**Incremental graph embedding updates.** Could retrain entire graph daily. But new edges occur continuously. Options: online local updates, delta embeddings, periodic full retrain. A practical design often combines stable daily backbone embeddings with session/recent-edge features. Same slow+fast principle.

**Stability versus freshness.** If embeddings update too frequently: ANN index churn. Neighbor relationships unstable. If too slowly: miss fresh behavior. Use versioned releases and complementary real-time graph signals. Do not demand one representation satisfy both.

**Embedding drift monitoring.** Track: vector norm, neighbor overlap, ANN retrieval consistency. If new model changes nearest neighbors dramatically: could be improvement. Could be bug. Shadow compare candidate quality/source distribution.

**Graph model release bundle.** A release includes: graph snapshot/version, embedding model, embedding table, ANN index, graph feature definitions, ranker. Compatibility matters. A ranker trained on embedding v7 may not accept v8 blindly. Version explicitly.

**Shadow release.** Run candidate embedding/ranker on same requests. Compare: candidate overlap, latency, score distributions. Can do paired offline/human or downstream proxy eval. Then canary. Actual connection rates need online A/B.

**A/B testing.** User-level randomization often reasonable. But graph effects create interference: treatment recommendations may create new edges that affect control users. This violates strict independence. Magnitude depends on product.

**Graph experiment interference.** Suppose treatment recommends A to B. They connect. Later control user C sees B's new relationship reflected in graph. Treatment altered control environment. For strong network-effect changes, cluster/randomization methods may be required. This is a key Meta-specific insight.

**Cluster randomization.** Partition graph into communities. Assign clusters to control/treatment. Reduces cross-arm edges. But clusters are imperfect and reduce statistical power. Could use ego-cluster methods. The main point is recognizing network interference.

**Ego-cluster idea.** Choose seed users. Include their neighborhood in same experiment arm. This reduces contamination for graph recommendation experiments. Hard in dense overlapping graph. Trade-off: isolation versus: sample efficiency.

**Switchbacks.** For some graph candidate logic, time-based switchback can be used. But graph state persists across time, so contamination may remain. Not always ideal. Social-network experiments are inherently difficult.

**Metrics.** For friend/follow recommendations: request/follow rate, acceptance rate, subsequent meaningful interaction, block/report, retention. For group discovery: join, active participation, leave rate. For creator discovery: follow plus downstream consumption. Optimize quality after connection, not just edge creation.

**Connection quality.** A friendship accepted but never interacted with may be low value. Measure post-connection signals: messages, mutual interaction, content engagement. Long-horizon utility matters. This helps avoid maximizing raw edge count.

**Negative long-term outcomes.** Recommendations could increase: blocks, spam exposure, unwanted contact. These must be guardrails. Social discovery is more sensitive than content ranking.

**Calibration.** If model predicts P(accept)=0.7, it should be calibrated by segment. Important for thresholding and resource allocation. But ranking AUC can still be useful. As always, monitor calibration separately.

**Fairness/coverage diagnostics.** Graph density differs across: new users, regions, languages, social contexts. Users with sparse graphs may receive worse suggestions. Track performance by degree/history length. Use non-graph fallback sources. Cold-start quality is a first-class metric.

**Degree-based segmentation.** Buckets: 0–5 connections. 5–50. 50–500. 500+. Metrics can vary drastically. A model that wins average may hurt sparse users. Always slice.

**Failure: recommendations suddenly dominated by celebrities.** Likely degree/popularity bias. Check: random-walk weighting, embedding norm, candidate source mix. Use degree normalization / hub downweighting.

**Failure: two-hop source explodes latency for a subset.** High-degree users/neighbors. Add: degree caps, sampling, precomputed summaries. Tail degree distributions must be explicitly handled.

**Failure: new follow not reflected for hours.** Streaming graph delta path broken. Base graph still serves. Check: edge ingestion, cache invalidation, delta index. Slice by edge age.

**Failure: blocked users reappear.** High-severity privacy/control bug. Likely stale deny state or filter bypass. Immediate containment. Block lookup should be a hard final check, independent of embedding/index freshness.

**Failure: GNN training GPU utilization low.** Likely neighbor sampling / remote feature-fetch bottleneck. Inspect: sampler throughput, cache hit, network. Do not immediately add GPUs. Graph training often data-bound.

**Failure: offline link prediction improves but online requests fall.** Possible: selection bias, overfitting dense users, poor two-sided utility, source diversity collapse. Need online experiment. Offline non-edge labels may be misleading.

**Failure: recommendation acceptance rises but block rate also rises.** Model may over-optimize requester side. Need recipient-side risk/quality model. Multi-objective two-sided ranking. This is a strong social-graph diagnostic.

**Failure: graph embedding update causes candidate overlap to drop 80%.** Could be: legitimate representation change, encoder bug, normalization bug, index mismatch. Compare: anchor users, embedding norms, ANN exact-vs-approx recall. Don't deploy broadly until explained.

**Failure: only users with large degree degrade.** Sampling truncation bias. Model may not represent high-degree users correctly. Use degree-aware aggregators/sampling. Separate evaluation by degree.

**Failure: model recommends many existing connections.** Adjacency filtering stale or membership structure inaccurate. If Bloom filter false negatives impossible by design, maybe cache/version bug. This is a data-structure failure, not ranker issue.

**Failure: abuse accounts get recommended aggressively.** Graph trust missing. Suspicious dense edges poisoned retrieval/training. Add: edge trust, account integrity, training filters. Graph recommendation and abuse prevention must integrate.

**Failure: one community becomes isolated from discovery.** Could be graph homophily reinforcement. Analyze: candidate source diversity, embedding clustering, exploration. Potentially add cross-community discovery source if product objective supports.

**Failure: recommendation system leaks private relationship.** This is not merely relevance bug. Treat privacy policy and candidate-source exposure. Audit which graph edge/path generated candidate. Graph lineage is necessary for explanation and remediation.

**Candidate provenance.** Each candidate should carry: source, graph path summary, feature versions. Internally this helps answer: why was this person recommended? Without provenance, privacy incidents are difficult to debug.

**Why not run exact graph search online?** Because multi-hop expansion grows explosively and degree distribution is heavy-tailed. Use: bounded traversal, precomputation, ANN embeddings, sampling. The graph store is not a general interactive BFS engine for every request.

**Why not only use GNN embeddings?** Because embeddings are stale, approximate, hard to enforce policy on, and weaker for extremely fresh edges. Graph traversal and explicit structural features remain valuable.

**Why not treat every absent edge as negative?** Because non-edge often means “not yet observed.” This causes severe label bias. Use exposure logs, sampled negatives, and downstream outcomes.

**Why not use one global graph snapshot forever?** Because social structure changes continuously. Need base + delta and versioned refresh. But fully rebuilding every second is impractical. Slow+fast architecture again.

**Why not centralize the graph on one giant database?** Scale, latency, and hot-node load make it impossible. Shard, cache, replicate, precompute. Graph is a distributed systems problem before it is a GNN problem.

**Why not use strong consistency for every edge?** Expensive and unnecessary for soft affinity. Use stronger semantics only for: block, privacy, security or other hard constraints. This is nuanced consistency design.

**Strong 5-minute Meta-style answer.** A strong answer would sound like: “I would separate graph retrieval from learned graph representation. For each request, bounded graph sources such as two-hop mutual connections, shared groups, and recent interactions run in parallel with ANN retrieval over learned graph embeddings. Candidates are merged, deduplicated, filtered against current privacy/block state, and then ranked using structural graph features, embedding similarity, profile/context features, and two-sided outcome models.” Then: “The graph itself is a versioned distributed adjacency store with a durable edge log. Soft relationship updates can propagate with bounded staleness, but block and privacy edges use a stronger final-serving path because learned embeddings and caches can remain stale. High-degree users and celebrities require degree-aware execution—sampling or precomputed summaries rather than exhaustive neighborhood expansion.” Then: “For learned representations, full-neighborhood GNN training is impossible at billion-node scale because receptive fields explode. I would use bounded temporal neighbor sampling, aggressive feature caching and distributed sparse storage, and I would keep graph snapshots or base-plus-delta versions so training is reproducible and does not leak future edges. GPU utilization is often limited by sampling and remote feature fetch rather than matrix multiply.” Then: “Cold-start users and nodes use content/profile signals because sparse graph structure is insufficient. The online system also combines slower graph embeddings with fresh graph deltas so a new follow can influence recommendations within seconds without rebuilding the entire embedding index.” Finally: “I would log recommendation provenance and exposure because the system modifies the graph it later trains on. Social experiments also have network interference: treatment-created edges can affect control users, so large graph-policy changes may require graph-cluster or ego-cluster experimentation rather than naive independent-user A/B tests. The objective is not simply predicting edges—it is creating high-quality, mutually beneficial connections under privacy and integrity constraints.”

**What separates a senior answer.** A medium answer says: “Store the social graph, use mutual friends and GraphSAGE, then rank recommendations.” A senior answer recognizes that graph traversal and learned representation are separate serving primitives; handles heavy-tailed degree explicitly; treats blocks/privacy as fresh hard constraints independent of stale embeddings; enforces temporal cutoffs in GNN training to prevent future-edge leakage; understands that non-edges are not automatically negatives; identifies neighbor sampling and remote feature access as the dominant GNN scaling bottlenecks; uses base-plus-delta graph versions; models recommendation utility for both sides of a social connection; and recognizes that graph changes create experiment interference through the social network itself. That is the Meta graph-system-design level to target.

### Expert check: Mock 4 (graph-based recommendation)

**Fan-out under a skewed degree distribution.** The mock estimates two-hop fan-out as the square of the average degree, $500^2=250{,}000$. With a skewed degree distribution the typical friend has more friends than the typical user (the friendship paradox): the mean degree of a neighbour is $E[k^2]/E[k]$. For a lognormal degree distribution with mean 500, this is about 1,360 in the laboratory, so an average user has about 680,000 two-hop paths, 2.7 times the naive estimate. High-degree accounts dominate this traffic, which is why the mock's degree caps, sampling and precomputed candidates for hubs are needed (Chapter 83, "Candidate generation on graphs" and "Storage, serving, and hot nodes").

**Rubric: what fails the bar.** A candidate fails who runs multi-hop expansion online, builds graph features with future edges, ignores privacy and blocking constraints, or evaluates social recommendations with user-level A/B tests without considering network interference. A candidate passes who bounds fan-out from the degree distribution, precomputes hub neighbourhoods, enforces hard graph constraints deterministically, and uses cluster-randomized designs where interference matters (Chapter 83, "Experiments on networks").

## Mock 5: Design a Real-Time Personalization and Continual-Learning System for Feed/Reels

Assume the interviewer asks: “A user watches or skips several videos, and we want recommendations to react within seconds. At the same time, we serve billions of users and cannot retrain and redeploy the full recommendation model on every event. Design the system, including how you prevent feedback loops and instability.” The key architectural answer is:

**Fast state + Slow learned parameters**

rather than:

**retrain the entire model after every interaction.**

The central problem is that personalization operates on several timescales:

```math
\text{milliseconds/seconds} \rightarrow \text{minutes/hours} \rightarrow \text{days/weeks}
```

Trying to solve all three with one mechanism creates either stale personalization or unstable training.

**Start with the timescale decomposition.** I would open with: “I would separate adaptation into online state updates, nearline representation/model updates, and slower full-model training. A user's latest interactions should influence the next request through session state within seconds; they do not require a full gradient update to the production ranker.” Conceptually:

```math
\text{Immediate adaptation} = \text{state update}
```

while:

```math
\text{population-level learning} = \text{parameter update}.
```

For example, a user's newly watched football Reel can modify their session representation in one second. A learned change saying “this interaction pattern predicts football interest across many users” can be incorporated during the next nearline/full training cycle. That distinction is fundamental.

**High-level architecture.**

```text
User interaction
      |
      v
Durable event log
      |
      +------------------------+
      |                        |
      v                        v
Streaming state            Training pipeline
      |                        |
      v                        +--> fast/nearline updates
Session representation         |
      |                        +--> periodic full training
      v
Next recommendation
      |
      v
Retrieval + ranking
      |
      v
New interaction
```

The online path closes in seconds. The training path closes on a slower schedule. Both consume the same authoritative events, but they solve different problems.

**Three adaptation layers.** I would explicitly define three layers. The first is request/session-time adaptation. Latency from user event to effect: <1-5s. It updates recent interaction sequences, counters, session embeddings, fatigue signals, and candidate retrieval state. The second is nearline adaptation. Latency: minutes to hours. It may update user/item embeddings, lightweight adapters, calibration parameters, popularity/trend models, or selected rapidly changing components. The third is full training. Latency: hours to days. It updates the heavy sequential ranker, retrieval backbone, multi-task heads, and broad long-term representations using a larger, more mature dataset. This architecture allows freshness without making production optimization hyper-reactive.

**Immediate state update.** Suppose the user interaction sequence is $x_1,x_2,\ldots,x_t$. Maintain short-term representation: $s_t=f(s_{t-1},x_t)$. A trivial version is exponential averaging:

```math
s_t = \alpha s_{t-1} + (1-\alpha)e(x_t)
```

A more capable system can use a small recurrent/attention state updater. The important property is O(1) or bounded incremental update per event rather than recomputing a user's entire history.

**Positive and negative events should update differently.** Suppose a user watches a video to completion. That should increase affinity. A rapid skip should perhaps move representation away from the content. Conceptually: $s_{t+1} = s_t+\eta^+e_i$ for strong positive feedback, while: $s_{t+1} = s_t-\eta^-e_i$ for sufficiently reliable negative feedback. But be cautious. A skip is context dependent. Maybe the user accidentally swiped. Maybe the clip was only two seconds long.

A robust state updater consumes richer event semantics rather than mapping every event to +1/-1.

**Session state is different from long-term identity.** Represent user as:

```math
z_u = g( z_u^{\mathrm{long}}, s_u^{\mathrm{session}}, \mathrm{context} )
```

Long-term state can capture: football, AI, music. Current session might indicate: Italian cooking. If the system stores only one rapidly mutable embedding, a short session can overwrite stable interests. If it stores only long-term state, it reacts too slowly. So the fast/slow decomposition also protects against catastrophic short-term preference overwriting.

**Session intent can be multimodal.** Recent signals may include: watched content embeddings, search queries, creator interactions, audio/music preference, social activity. Instead of manually summing them, a session encoder can process: $[e(x_{t-k}),\ldots,e(x_t)]$. The output becomes $s_t$. Keep history bounded: $k=50$ or similar product-dependent range. Older behavior flows into long-term summaries.

**Event-to-personalization latency.** Measure:

```math
L_{\mathrm{personalize}} = t_{\mathrm{feature}-\mathrm{visible}} - t_{\mathrm{interaction}}
```

Break down:

```math
L= L_{\mathrm{client}} + L_{\mathrm{ingest}} + L_{\mathrm{stream}} + L_{\mathrm{store}} + L_{\mathrm{cache}}
```

If personalization reacts in 30 seconds rather than 2 seconds, you need to know whether the delay came from mobile upload, stream processing, cache invalidation, or feature serving. “Streaming system is healthy” is not enough. The SLO is end-to-end.

**Read-your-own-interaction problem.** The user watches Reel A and immediately requests the next Reel. The event may not yet have propagated through global streaming state. For very fast adaptation, the request can carry a session-local delta: $\Delta_{\mathrm{client}/\mathrm{session}}$. Ranking combines durable feature state with the just-observed interaction. Conceptually:

```math
\mathrm{State}_{\mathrm{effective}} = \mathrm{State}_{\mathrm{stream}} + \mathrm{Delta}_{\mathrm{session}}
```

This provides near read-your-write semantics without requiring global synchronous propagation.

**Session affinity and routing.** If the user's current session becomes strongly focused on football, candidate retrieval should change too. Do not update only the heavy ranker. If retrieval still supplies mostly music candidates: ranker cannot invent football content. Therefore immediate personalization should influence:

**retrieval and ranking.**

This is an important interview point.

**Fast query embedding update.** For ANN retrieval:

```math
q_u = \mathrm{Combine}(q_{\mathrm{long}},q_{\mathrm{session}})
```

No index rebuild required because item embeddings remain static. Only query vector changes. This is an extremely scalable way to obtain instant personalization.

**Candidate-source weights can also adapt.** Suppose session suggests strong friend-content intent. Increase social candidate source contribution. Later user moves toward global entertainment. Increase ANN/trending source. Thus adaptation can happen at: retrieval representation, candidate-source allocation, ranking features. Not every adaptation requires changing neural weights.

**Session fatigue.** Real-time personalization includes negative state such as: how many videos of this topic were just shown? Define:

```math
F(\mathrm{topic},t) = \text{no. }\text{recent impressions of topic}
```

Even if user likes football, after 20 consecutive football videos the marginal value may drop. Ranking uses fatigue penalty. This protects against runaway short-term feedback.

**Fast state must decay.** Suppose user watches football only because of one live match. Without decay, session state contaminates recommendations for days. Use:

```math
s(t+\Delta) = e^{-\lambda\Delta}s(t)
```

Or clear session state after inactivity. Fast state should have shorter half-life than long-term state. That is one way the architecture separates transient intent from persistent preference.

**Why not perform online SGD after every click?** Per-event gradient updates sound attractive but introduce serious issues: training instability, high write throughput, delayed-label ambiguity, policy feedback amplification, hard rollback, poor reproducibility. A click is not sufficient evidence that the model should immediately modify global parameters. Online state adaptation delivers much of the freshness at far lower risk.

**When online parameter updates can make sense.** Some parameters are safer to update frequently: calibration biases, popularity/trend models, small embedding rows, lightweight adapters, bandit statistics. For example $b_{\mathrm{topic}}$ could update rapidly as global event trends change. But the huge nonlinear ranking backbone may remain fixed for hours. The design should classify parameters by update safety and cost.

**Fast versus slow parameters.** Write:

```math
\theta= (\theta_{\mathrm{fast}},\theta_{\mathrm{slow}})
```

$\theta_{\mathrm{fast}}$ may contain: entity embeddings, biases, calibration, small adapters.

$\theta_{\mathrm{slow}}$ contains: deep sequence encoder, large interaction network, general representations. Then:

```math
\mathrm{UpdateFrequency}(\theta_{\mathrm{fast}}) \gg \mathrm{UpdateFrequency}(\theta_{\mathrm{slow}})
```

This can provide fresher learning without continuous full-model deployment.

**Nearline training.** A nearline loop might continuously consume recent data and train selected model components. For example, every 30 min produce a candidate embedding/calibration update. But promotion should still pass checks. Never make:

```math
\mathrm{training}~\mathrm{checkpoint} \equiv \mathrm{production}~\mathrm{checkpoint}
```

automatically. Continuous training does not require continuous unvalidated deployment.

**Nearline model publication.** Potential pipeline:

```text
Recent mature events
       |
       v
Incremental training
       |
       v
Offline fast eval
       |
       v
Shadow
       |
       v
Canary
       |
       v
Publish
```

The gates can be lighter than a weekly full-model release while still catching catastrophic data/model failures.

**Model version cadence.** Suppose training continuously. Do not expose users to a new version every gradient step. Publish discrete immutable versions: $M_{101},M_{102},M_{103}$. This gives: reproducibility, rollback, A/B control. Continuous optimization still produces discrete production artifacts.

**Replay is critical in continual learning.** If training only on latest hour: the model forgets older but still important behavior. Maintain replay mixture:

```math
D_t = \alpha D_{\mathrm{recent}} + (1-\alpha)D_{\mathrm{historical}}
```

Recent data provides adaptation. Historical replay provides stability. The exact $\alpha$ is a trade-off.

**Catastrophic forgetting.** Suppose a major football event dominates one day. If model trains almost exclusively on that data: general music/movie recommendations may degrade. Replay ensures stable coverage. Monitor performance on fixed historical/segment eval sets. Continual learning is not merely maximizing freshness.

**Recency weighting.** Instead of discrete recent/historical split: $w_i=e^{-\lambda(t_{\mathrm{now}}-t_i)}$. But do not decay everything equally. Long-term preferences may legitimately require older data. Different tasks/signals can have different half-lives. For example: trending topic affinity: short. language preference: very long.

**Curriculum by timescale.** A useful training mixture can explicitly include: very recent examples, weekly history, long-term anchors. This reduces the risk that model chases temporary distribution spikes. Think:

```math
D = w_rD_{\mathrm{recent}} + w_mD_{\mathrm{medium}} + w_lD_{\mathrm{long}}
```

Tune by online experiment.

**Delayed labels constrain freshness.** Clicks/skips arrive rapidly. Purchases, surveys, retention: later. A model trained on the last five minutes has only short-term labels. If it uses that as complete objective: it overoptimizes short-term signals. Therefore different heads may use different freshness windows. Fast training can optimize immediate outcomes while slower updates incorporate matured long-horizon labels.

**Censored examples.** If retention window is 7 days: an interaction from yesterday has unknown retention outcome. Not: $\mathrm{retention}=0$. Mark: pending/censored. This is fundamental to correct continual-learning datasets.

**Label maturity tiers.** Conceptually maintain: $D_{\mathrm{fast}}$ with immediate labels. $D_{\mathrm{medium}}$ with hours-old outcomes. $D_{\mathrm{mature}}$ with fully matured long-term labels. Different training components can consume different mixtures. This makes the system temporally honest.

**Training horizon mismatch.** Suppose online metric is long-term satisfaction. But frequent updates use only click/watch labels. Then fast learner may move in a direction later corrected by slow learner. This can cause oscillations. Avoid by constraining fast updates to representations/calibration or using proxy signals validated against long-term objectives.

**Proxy quality monitoring.** If short-term watch time is a proxy for satisfaction, continuously measure: Corr( shortTermProxy, longTermUtility ). If relationship drifts: the nearline learner's objective becomes unsafe. Proxy validity is not permanent.

**Feedback-loop amplification.** Recommendation policy determines exposure. Exposure creates engagement. Engagement becomes training data. Then:

```math
\theta_t \rightarrow \mathrm{Exposure}_t \rightarrow D_t \rightarrow \theta_{t+1}
```

If every cycle is fast, errors can amplify much more quickly. Fast learning requires stronger damping and monitoring than slow batch training.

**Example positive feedback runaway.** A ranking bug slightly overpromotes topic X. Topic X gets more exposure. Raw clicks increase. Nearline learner sees more positive examples for X. It promotes X more. The loop can explode. Therefore raw event volume should not be mistaken for organic preference. Exposure normalization and exploration logs matter.

**Policy-aware training data.** Store: which policy/model generated impression, position, retrieval source, propensity if randomized. This lets training distinguish: “users wanted X” from: “we showed vastly more X.” Continual learning increases importance because old policy and new policy distributions change rapidly.

**Exploration as system identification.** Maintain small controlled exploration traffic. It gives data outside current policy's deterministic support. This prevents the learner from becoming blind to content it stopped showing. It also helps estimate whether emerging trends are real rather than policy-induced.

**Safe exploration.** Do not randomize across all content. First enforce: eligibility, integrity, quality floor. Then explore among plausible candidates. Exploration must preserve product safety.

**Training on exploration traffic.** Log exploration flag and propensity. These examples are particularly valuable for counterfactual learning. Could upweight/downweight based on estimator. Do not mix them without understanding selection semantics.

**Stability versus adaptation.** The fundamental control problem is: high learning rate → rapid adaptation but instability. Low learning rate → stable but stale. Conceptually: $\theta_{t+1} = \theta_t-\eta g_t$. The choice of $\eta$ and data mixture determines temporal response. Continual learning is a dynamical system.

**Parameter-update clipping.** For nearline updates, constrain how far model may move:

```math
\|\theta_{\mathrm{new}}-\theta_{\mathrm{old}}\|\le\epsilon
```

Or constrain prediction divergence: $D_{\mathrm{KL}}(M_{\mathrm{new}}\Vert M_{\mathrm{old}})< \delta$ on anchor traffic. This limits catastrophic shifts from bad recent data.

**Prediction-change guardrails.** Even if training loss improves, compare candidate and production predictions on stable probe set. Track: rank correlation, score shift, candidate overlap. A sudden giant shift from a 30-minute update is suspicious. This is analogous to model-release change detection.

**Anchor dataset.** Maintain frozen representative traffic slices. Every incremental model evaluates on them. Purpose: detect forgetting and model drift. Recent-data metrics alone cannot reveal historical regression. Anchors should cover: languages, regions, cold users, power users, rare content categories.

**Fresh evaluation set.** Anchor data can become stale. Also maintain recent evaluation slices. So promotion checks both: $E_{\mathrm{stable}}$ and $E_{\mathrm{fresh}}$. One measures stability. One measures adaptation. This is the right continual-learning evaluation structure.

**Don't train on the release test continuously.** If engineers repeatedly optimize against one fixed anchor suite: overfitting occurs. Maintain: development anchors and: protected release slices. Same principles as frontier-model eval.

**Shadow scoring.** Before publishing a fast update: score production candidate sets in shadow. Compare: score distribution, top-K overlap, latency. This catches obvious numerical/configuration errors cheaply. But shadowing cannot measure actual user response.

**Canary.** Route small user/session fraction. Watch: engagement, negative feedback, latency, candidate-source distribution, model output distributions. Because nearline releases are frequent, automation is essential. Promotion should stop automatically if guardrails break.

**Fast rollback.** Always retain: $M_{t-1}$. If latest model behaves badly: router switches back. Do not require retraining to undo update. Continual deployment without fast rollback is dangerous.

**Rollback training state too.** Suppose production rolls back but trainer continues from bad model. Next candidate inherits failure. Training control plane should know: production-approved checkpoint. Potentially restart incremental training from last clean state. Otherwise rollback is only cosmetic.

**Bad data incident.** Suppose one client version logs every skip as a like. A fast learner may absorb corruption within minutes. Need source-quality validation before events enter trusted training data. Monitor: event-rate changes, label ratios, client/version slices. Fast learning makes data-quality defenses more important.

**Quarantine suspicious event streams.** If client version's like rate jumps: $20\times$, quarantine or downweight it. Do not wait for model regression. A mature continual system protects the training loop at ingestion.

**Training data provenance.** Each example carries: event source, client version, model exposure version, label maturity, integrity status. Then if bad source discovered: exclude/reweight. Without provenance, contaminated continual-learning data is difficult to unwind.

**Poisoning and strategic users.** Creators/users may deliberately generate interactions to influence recommendations. Nearline learning shortens time between manipulation and impact. Use: trust-weighted labels, fraud filtering, rate limits, integrity features. Do not allow a burst of low-trust activity to dominate updates.

**Trust-weighted gradient contribution.** Conceptually: $L = \sum_i w_iL_i$ where:

```math
w_i=f(\mathrm{sourceTrust},\mathrm{labelReliability})
```

But ensure trust weights do not introduce hidden unfairness. Treat them as integrity controls with explicit semantics.

**Trend detection versus manipulation.** A sudden event spike could be: real breaking event or: coordinated spam. Use independent evidence: many established users, geographic distribution, creator trust, content diversity. Real-time personalization and integrity systems must interact.

**Fast global trend state.** Global trends need faster updates than model retraining. Maintain streaming topic/popularity features: Trend(topic,t). Then ranking can react immediately. The model learns how to use trend features from slower training. This is a powerful fast-state/slow-model pattern.

**User-specific versus global adaptation.** There are two distinct “real-time” problems. User adaptation: “What does this person want now?” Global adaptation: “What is happening in the world now?” Use separate state: $s_u(t)$ and g(t). Ranker consumes both. This prevents conflating local preference with global trend.

**Item-side real-time state.** A fresh video's performance can change rapidly. Maintain: recent impressions, completion, hide/report, velocity. But exposure-adjust these signals where possible. Otherwise new items shown aggressively appear artificially strong. Fast item state is another adaptation layer.

**Fresh item exploration.** New item: little history. Start with content-based prior. Grant limited exploration. Update posterior as observations arrive. This is a bandit-like cold-start loop. But integrity constraints remain hard.

**Bayesian intuition.** Prior quality: $\theta\sim \mathrm{Beta}(\alpha,\beta)$. Observed successes/failures update posterior. Small sample doesn't create extreme confidence. You do not need actual Beta-Bernoulli implementation; the interview point is calibrated uncertainty for sparse new content.

**Per-user online learning versus shared model learning.** Per-user state update is safe because impact is localized. Global parameter update impacts billions. Therefore global updates should be more conservative. Blast radius determines validation rigor. This is a strong system-design principle:

**the wider the blast radius, the slower and more validated the update.**

**Hierarchy of blast radius.** Session state affects: one session. User embedding affects: one user. Item embedding affects: everyone seeing one item. Global ranker affects: everyone. Update cadence should generally decrease as blast radius increases. This gives a principled design instead of arbitrary schedules.

**Online user embedding writes.** If storing per-user mutable embedding, use versioning: $(z_u,\mathrm{version},\mathrm{timestamp})$. Concurrent updates can arrive out of order. Only apply update based on event-time/version semantics. Otherwise old mobile event can overwrite newer state.

**Out-of-order events.** Suppose events:

$e_2$ occurs after $e_1$ but arrives first. State update may be noncommutative. Options: reorder within watermark, use commutative aggregation, or accept bounded inconsistency. Sequence-sensitive session representation may need event ordering. This is a streaming-systems detail worth mentioning.

**Duplicate events.** A duplicate like should not update session state twice. Use: event ID and bounded deduplication. Again, fast learning magnifies seemingly small data plumbing bugs.

**Stateful processor recovery.** Stream worker crashes. Recover: checkpointed state plus replay from event log offset. Need exactly reproducible-enough update semantics. State store itself should not become irrecoverable source of truth. Authoritative event log enables reconstruction.

**Event log as source of truth.** Online state is derived. If corrupted: replay. This is important operationally. Persist raw event stream long enough to rebuild critical state. Do not make mutable feature store the only record of user history.

**Session-state TTL.** After inactivity: expire session. Long-term embedding remains. This prevents dormant sessions consuming enormous memory. Suppose: 1B daily users and 2KB active session state: 2TB for all daily users before replication. TTL and active-user sparsity matter.

**Active-user cache.** Only active users need ultra-fresh session state in expensive low-latency memory. Cold users can reconstruct from durable recent history when they return. This saves capacity. Hot/warm/cold tiers apply to user state too.

**Reconstructing returning users.** On first request after long inactivity: load long-term representation. Fetch recent durable interactions if useful. Initialize: $s_0$. Then continue streaming updates. No need keep everyone permanently hot.

**Online state consistency across regions.** User may switch region or fail over. Latest session state may be in region A. Region B may have slightly stale copy. Possible design: session affinity where possible. Async replication. Carry request/session delta. For recommendation, bounded staleness is generally tolerable. Privacy/block state is different and requires stronger semantics.

**Model-serving compatibility.** Fast state representation schema must match model. If session vector changed from: 128 dimensions to: 256, old model cannot consume blindly. Version: SessionStateSchema. During rollout, dual-produce if necessary. This is similar to feature schema migration.

**Dual-writing state during migration.** For new model requiring state v2: stream processor can produce $s^{v1},s^{v2}$ temporarily. Shadow new model. Cut over. Then retire v1 once old model removed. This avoids all-at-once migration.

**Continual-learning model registry.** Each release should record: base checkpoint, incremental updates, training window, replay mixture, feature versions, label definitions. If model goes bad, you need to identify which training interval introduced it. Lineage is essential.

**Incremental checkpoint chain.** You might have:

```math
M_{100} \rightarrow M_{101} \rightarrow M_{102}
```

But indefinite incremental chaining accumulates drift. Periodically retrain/rebase from larger clean dataset. This reduces compounding errors.

**Periodic full rebase.** For example: nearline updates all day. Nightly/weekly full training on large curated dataset. Then nearline process restarts from fresh baseline. This combines responsiveness with regular correction. Think:

**fast incremental adaptation + periodic global reset/reconciliation.**

**Why rebasing matters.** Incremental training can accumulate: sampling bias, stale optimizer state, data anomalies, specialization. Full rebase reintroduces representative distribution and mature labels. It's analogous to compaction in storage systems.

**Optimizer state.** If continual learner keeps Adam state indefinitely: moments reflect old distributions. Could hinder adaptation or accumulate stale bias. Options: decay/reset moments periodically, rebase training, different optimizer for nearline updates. Optimizer state is part of continual-learning state.

**Learning-rate schedule.** Classic finite training schedule may not fit never-ending stream. Use: constant small LR, periodic restarts, adaptive schedule. But monitor stability. The correct answer isn't one formula; recognize continual optimization requires different scheduler semantics.

**Batch normalization / global statistics.** If model uses stateful normalization statistics, rapidly changing distribution can make online updates tricky. Modern recommender architectures often use alternatives better suited to variable distributions, but system should ensure statistics are versioned and synchronized. Do not silently mix batch-stat versions across replicas.

**Calibration updates can be much faster than ranker updates.** Suppose ranking ordering remains good but click base rate shifts. Instead of retraining entire network: update calibrator: $p'=\mathrm{Calibrate}(s,\mathrm{context})$. This is cheap and lower risk. Separating representation, ranking, calibration gives better control over adaptation cadence.

**Regional calibration.** Traffic distributions vary by: country, device, time. Nearline calibrators can adapt quickly by slice. But small slices need smoothing to avoid overfitting. Hierarchical calibration can share statistical strength.

**Continual evaluation.** Every candidate model should be measured on three axes: freshness gain, stability/regression, systems cost. For example, a 30-minute fresher model that gives +0.1% engagement but doubles publication and feature load may not be worth it. Real-time ML has operational cost.

**Publication frequency optimization.** Let: $\mathrm{Benefit}(\Delta t)$ be value from fresher model. Let: $\mathrm{Cost}(\Delta t)$ be training, deployment, instability overhead. Optimal cadence is not necessarily fastest possible. Solve:

```math
\max_{\Delta t} \mathrm{Benefit}(\Delta t)-\mathrm{Cost}(\Delta t)
```

This is a good senior-level framing.

**Real-time personalization without model updates can already be very strong.** If the model consumes: recent sequence, session embedding, global trends, item velocity, you can react within seconds even with a ranker frozen for hours. This is often preferable. Do not conflate “real-time personalization” with “online gradient descent.” This is one of the main answers to the interview question.

**Training-serving temporal mismatch.** If model trains on fresh state features but offline pipeline reconstructs them differently: regression. Point-in-time correctness remains essential. A session feature at historical impression should represent exactly what the serving model could have known then. Do not use later session events.

**Sequence leakage.** Training a sequential model on whole session including events after the target impression leaks future behavior. For impression at step t, input sequence must be $x_{1:t-1}$, not: $x_{1:T}$. This is a frequent subtle bug.

**Session boundary leakage.** If sessions defined using future inactivity, offline pipeline may know session ended while online system does not. Be careful with session features that require future knowledge. Use online-definable sessionization logic where possible. This is an advanced temporal-data issue.

**Delayed negative feedback.** A user may hide creator after five impressions. Those earlier impressions become retrospectively informative. But at decision time, hide had not happened. You can use future label as target. You cannot use it as historical feature. This distinction between labels and features is fundamental.

**Catastrophic model collapse from self-generated labels.** If model's own predictions or pseudo-labels enter nearline training too aggressively: errors reinforce. Separate: user/environment signals from: model-generated labels. Synthetic/self-training data needs provenance and quality gates. The same Goodhart/feedback lessons recur.

**Stability monitors.** Watch: embedding norms, prediction distributions, candidate entropy, topic concentration, creator concentration, model disagreement, loss, gradient norms. Abrupt change often precedes online metric degradation. Continual systems need early-warning signals.

**Gradient norm spike.** Could indicate: bad data batch, schema shift, extreme label distribution. Nearline trainer should pause rather than publish. Do not let one pathological batch immediately move production. Use gradient clipping and anomaly checks.

**Representation drift.** Compare candidate user/item embeddings to prior version. Metrics: cosine similarity, norm, nearest-neighbor overlap. Large drift may be expected during real trend shift but deserves investigation. Embedding drift affects retrieval and ranking simultaneously.

**Candidate-set drift.** Even small embedding change can radically alter ANN candidates. Monitor: $\mathrm{Jaccard}(C_{\mathrm{new}},C_{\mathrm{old}})$. If overlap collapses unexpectedly: check representation/index compatibility. This can catch errors before user-facing experiment.

**Model/index synchronization.** If item embeddings are updated nearline, ANN index must update accordingly. Do not publish new query encoder while querying incompatible old index. Bundle: (userEncoder,itemEncoder,indexVersion). Nearline freshness increases migration complexity.

**Delta indexes.** Instead of rebuilding full index every 30 minutes: stable base plus: incremental delta index. Periodically compact. Query: $`\mathrm{ANN}_{\mathrm{base}}\cup \mathrm{ANN}_{\mathrm{delta}}`$. This is especially useful for new/updated items.

**Hot-item representation updates.** A viral item gets massive new data. Updating embedding too aggressively may cause instability. Could update scalar fast features immediately and embedding more conservatively. Again, use multiple timescales even within item representation.

**Traffic spikes.** Breaking event causes: 10× engagement volume. Stream processor and online state service must autoscale. But training data should not simply overweight the spike proportional to raw event count. Sampling/reweighting preserves distributional balance. Volume does not equal importance.

**Sampling recent data.** If one power user produces thousands of events: don't let them dominate gradients. Sample/reweight by user/session. Continual learning must control entity-frequency imbalance. Otherwise active users dictate global model.

**Replay-buffer design.** A useful replay buffer can be stratified by: time, region, user degree, content type, label class. Pure uniform historical replay may underrepresent rare but important slices. The buffer is a distribution-design system, not merely storage.

**Reservoir sampling for long history.** If historical events enormous: keep bounded representative sample. But retain rare/critical strata explicitly. Reservoir sampling can maintain unbiased stream sample. Use specialized buffers for high-value rare events.

**Hard negative freshness.** Retrieval model needs hard negatives from current representation/index. If hard negatives mined months ago: too easy/stale. Nearline hard-negative mining can improve quickly. But mining from production policy adds selection bias. Log provenance.

**Teacher-student updates.** A heavy periodically trained model can distill into lighter nearline model. Or nearline learner can update small retrieval/pre-rank models while heavy ranker stays stable. This reduces blast radius and compute. Use each training timescale where it creates most value.

**Personalization through adapters.** Another possible architecture: shared global model plus: small user/segment adapter. Updating adapter is cheaper than full model. However billions of per-user adapters are expensive. More practical at cohort/segment or local-device level in some settings. Mention only if useful; don't make architecture unnecessarily complex.

**On-device personalization.** Some fast user state can live on device. Advantages: low latency, privacy. Challenges: device resource limits, cross-device consistency, model/version management. Server can consume compact client-side state rather than raw history where product policy allows. This can be a useful alternative.

**Federated learning is not automatically required.** On-device personalization does not imply federated learning. A server-side streaming state system may be simpler. Use federated approaches only if privacy/product constraints justify them. Avoid architecture inflation.

**A/B testing nearline cadence.** Compare: daily updates versus: hourly versus: 30-minute. Measure incremental value. Maybe most freshness benefit comes from session features, not faster model publication. This is exactly the experiment you want before building complex continuous training.

**Experiment contamination over time.** If treatment uses faster learner, it creates a different data distribution. If both control and treatment train on combined traffic: treatment effects can leak into control model. For clean experiments, consider isolated training data/model pipelines or careful logging. This is a subtle continual-learning experimentation issue.

**Policy-learning interference.** Suppose treatment policy changes exposure. Global training pipeline ingests treatment and control interactions. Tomorrow's control model indirectly learns from treatment traffic. Long experiments become contaminated. Solutions can include: arm-specific model training or: freeze model during experiment for certain studies. The right answer depends on objective.

**Model update during A/B test.** If ranker updates every hour: experiment treatment is no longer a fixed treatment. Need record: model version by time and define whether the tested policy includes continual updates. For experimental validity, sometimes pin versions. For testing continual system itself, update both arms according to assigned policy. Be explicit.

**Network effects.** Recommendation changes creator exposure. Creators may alter content. That alters future data. Real-time learning can accelerate these ecosystem feedbacks. Marketplace/social interference still matters. Not every effect is identifiable from independent-user A/B testing.

**Failure: user watches one football video and feed becomes all football.** Fast state too aggressive. Session update weight/decay wrong. Diversity/fatigue insufficient. Blend fast state with long-term representation more conservatively. This is a canonical overshoot failure.

**Failure: user behavior changes but recommendations barely react.** Potential: stream lag, cache staleness, fast-state weight too low, retrieval ignores session state. Trace event-to-candidate path. A ranker-only session feature cannot help if retrieval never supplies relevant items.

**Failure: hourly model outperforms daily offline but hurts online.** Possible: recent data feedback bias, immature labels, forgetting, deployment instability. Compare anchor performance and exposure distribution. “Fresher” does not imply “better.”

**Failure: model improves every hour then catastrophically collapses.** Potential: bad data batch, self-reinforcing feedback, optimizer drift. Pause publication. Rollback both serving and training state. Replay from last clean checkpoint with quarantined data. This should be a rehearsed operational process.

**Failure: model becomes increasingly narrow.** Candidate/topic entropy declines over successive updates. Could be feedback-loop collapse. Increase replay/exploration/diversity. Inspect whether training treats unexposed content as negative. Continual systems need diversity monitors.

**Failure: long-tail content disappears.** Recent-data training overweights currently popular items. Historical replay and exploration insufficient. Check exposure concentration. Potentially stratify replay or apply debiasing.

**Failure: old user interests disappear.** Catastrophic forgetting from short windows. Increase long-term replay. Separate long-term representation from session representation. Do not force fast training to preserve all history alone.

**Failure: new user behavior corrupts global model.** One event source or bot attack overrepresented. Use per-user caps/trust weighting. Fast user-local state can adapt strongly while global model remains conservative. Localize uncertain updates.

**Failure: training is healthy but publication system serves mixed versions.** Some rankers use: M105, others: M106. If intentional canary, okay. If accidental, metric noise/behavior inconsistency. Deployment control plane must know exact serving percentages and versions.

**Failure: stale optimizer state prevents adaptation.** Loss stops improving after distribution shift. Check optimizer moments and replay mixture. Periodic rebase/reset may be required. Continual training state includes more than weights.

**Failure: only long-term metrics degrade.** Fast learner overoptimized immediate proxies. Nearline label window too short. Reduce update scope or constrain using stable long-horizon model/eval. Proxy optimization is a classic risk.

**Failure: engagement rises but reports/hides spike.** Fast system chasing attractive but low-quality content. Hard integrity constraints and negative-feedback heads should protect. Do not optimize recent clicks alone.

**Failure: new model suddenly favors one creator cluster.** Could be real trend. Could be feedback loop. Inspect exploration traffic and exposure-normalized response. If effect exists only in policy-selected data, suspect self-reinforcement.

**Failure: session state becomes inconsistent across devices.** Phone and web interactions race. Use event timestamps/versioned updates. Long-term state converges. Session state may be device-specific or merged depending product semantics. Define rather than leave accidental.

**Failure: region failover loses last few seconds of personalization.** Often acceptable. Use durable events to recover. Don't sacrifice availability for perfect session-state synchronization unless product demands it. But privacy/block state must remain stronger. Again, consistency is semantic.

**Failure: continuous trainer falls behind event stream.** Training lag grows:

```math
\mathrm{Lag}=t_{\mathrm{now}}-t_{\mathrm{latestTrainingEvent}}
```

At some point “nearline” model isn't fresh. Scale training, reduce workload, or skip obsolete intermediate updates. Do not process hours-old incremental checkpoints sequentially if latest data matters.

**Coalescing updates.** If trainer is 10 releases behind: skip publishing all intermediate versions. Train/rebase toward latest window. Publication system should optimize useful freshness, not preserve every intermediate candidate.

**Freshness SLO.** Define:

```math
\mathrm{ModelFreshness} = t_{\mathrm{now}}-t_{\mathrm{maxDataInModel}}
```

Similarly:

```math
\mathrm{FeatureFreshness} = t_{\mathrm{now}}-t_{\mathrm{latestEventReflected}}
```

Track separately. A fresh model with stale features is not real-time personalization.

**Cost model.** Continuous updates incur: training GPU/CPU, feature compute, index refresh, deployment churn, evaluation. Measure incremental product value per unit cost. Often the best economic architecture is: very fresh state plus: moderately fresh parameters. This is an important design conclusion.

**The deeper principle.** Real-time personalization is fundamentally about:

**putting fast-changing information into state, not necessarily weights.**

Weights encode reusable patterns. State encodes current context. When these roles are separated correctly, the system becomes both more responsive and more stable. Strong 5-minute Meta-style answer A strong answer would sound like: “I would not retrain the full recommender on every interaction. I would decompose adaptation by timescale. User and item state updates in seconds, selected representations/calibrators can update nearline in minutes or hours, and the heavy retrieval/ranking backbones update more slowly. The serving model combines a stable long-term user representation with a rapidly changing session representation, so a user's latest watches or skips can influence both ANN retrieval and ranking immediately.” Then: “The interaction stream is durably logged and a stateful streaming system maintains recent sequences, fatigue signals, topic affinities and global trend state. The key SLO is end-to-end event-to-personalization latency, not merely stream-processor latency. To handle read-your-own-interaction cases, the next request can also carry a session-local delta before the global stream has propagated.” Then: “For continual parameter learning, I would train on a mixture of recent and historical replay. Recent data provides adaptation while replay and frozen anchor suites prevent catastrophic forgetting. Delayed outcomes remain censored until mature, so the fast learner cannot pretend next-day retention is known after five minutes. Each incremental model is an immutable release candidate that goes through automated offline checks, shadowing and a small canary before publication, with instant rollback to the last clean model.” Then: “The hardest issue is the feedback loop: the current policy determines exposure, exposure determines the recent training distribution, and a fast learner can amplify its own mistakes. I therefore preserve exploration traffic and logged propensities, monitor exposure concentration and prediction drift, constrain how far incremental updates can move, and keep model/event provenance so bad data can be quarantined.”

Finally: “The blast radius determines update speed: session state can change aggressively because it affects one user, while global ranker parameters change conservatively because they affect billions. The goal is seconds-level personalization without seconds-level global-model instability.” That is the answer to internalize. 

**What separates a senior answer.** A medium answer says: “Use streaming features and retrain the model every few hours.” A senior answer recognizes that state adaptation and parameter adaptation solve different problems; ensures session changes affect retrieval as well as ranking; explicitly handles read-your-own-interaction latency; separates long-term and transient preference representations; reasons about label maturity and temporal leakage; uses replay and periodic rebasing to prevent continual-learning drift; understands that faster training accelerates policy-induced feedback loops; rolls back both production and trainer state after a bad update; and chooses update cadence based on blast radius and marginal value rather than simply making every component “real time.”

### Expert check: Mock 5 (real-time personalization and continual learning)

**How often to update is a bias–variance choice.** Faster updates track drift but estimate from fewer events. If the quantity being learned drifts like a random walk with variance $\sigma_d^2$ per minute and each update averages $r\Delta$ events of noise variance $\sigma_e^2$, the excess squared error of updating every $\Delta$ minutes is about $\sigma_d^2\Delta/2+\sigma_e^2/(r\Delta)$, minimized at $\Delta^\ast=\sqrt{2\sigma_e^2/(r\sigma_d^2)}$. With the laboratory's illustrative values the optimum is 3 minutes, and hourly updates cost about nine times its error. In practice the mock's split between fast components (calibration, embeddings of new items, bias terms) and slow ones (the backbone) applies this argument per component: each is updated at the rate its drift and data support.

**Rubric: what fails the bar.** A candidate fails who updates every parameter online without guardrails, labels in-window interactions as negatives before their outcome window closes, lets the fast path learn from its own exploration-free feedback, or has no rollback for a bad update. A candidate passes who separates fast state from slow weights, chooses update rates from drift and data, bounds each update, and monitors calibration continuously.

## Mock 6: Design an Experimentation Platform for Feed, Reels, Ads and Social Recommendation

> **Interview prompt.** Design an experimentation platform for Feed, Reels, Ads, and social recommendation systems at billion-user scale. The platform must support user-level A/B tests, delayed outcomes, variance reduction, sequential monitoring, network interference, advertiser-budget interference, and safe progressive ramps.

> **What this mock combines.** This mock asks you to cover deterministic user assignment, metric pipelines, variance reduction, CUPED, sequential monitoring, switchbacks, network interference, graph-cluster randomization, marketplace/budget interference, delayed outcomes, heterogeneous treatment effects, guardrails, experiment collisions, ramp systems, and the hardest practical question:

The key mistake is to frame this as:

**randomly split users and compare means**

That works only when treatment units are independent and outcomes are simple. At Meta scale, ranking systems change: what users consume, which creators receive exposure, which social edges form, how advertisers spend budget, and therefore the environment experienced by other users. The central system-design principle is:

**Randomization is easy. Identifying the correct experimental unit and interference structure is hard.**

**Start with the causal estimand.** Before building infrastructure, define what we want to estimate. For treatment $T\in\lbrace 0,1\rbrace$, potential outcomes: $Y_i(1),Y_i(0)$. Average treatment effect: $\mathrm{ATE} = E[Y_i(1)-Y_i(0)]$. But in a network or marketplace: $Y_i$ may depend on assignments of other units: $Y_i(T_i,T_{-i})$. Now ordinary SUTVA assumptions fail. This changes experimental design fundamentally.

**Product examples have different units.** Feed ranking change: user-level randomization may often be appropriate. Social recommendation: user outcomes depend on other users and edges. Ads auction change: advertisers share budgets across users. Creator-ranking change: creator behavior responds to treatment exposure. Marketplace change: supply and demand interact. Therefore the experimentation platform should support multiple randomization schemes rather than hard-code “user ID mod 100.”

**High-level architecture.**

```text
Experiment Definition
        |
        v
Assignment / Randomization Service
        |
        v
Serving Configuration Layer
        |
        +----------------------+
        |                      |
        v                      v
    Control                 Treatment
        |                      |
        +----------+-----------+
                   |
                   v
              Event Logging
                   |
                   v
           Metric Computation
                   |
          +--------+---------+
          |                  |
          v                  v
   Online Monitoring     Mature Analysis
          |                  |
          +--------+---------+
                   |
                   v
         Decision / Ramp / Rollback
```

But underneath this, we need special support for clusters, switchbacks, shared budgets, and delayed labels.

**Experiment definition should be immutable.** Define experiment:

```math
E= ( \mathrm{population}, \mathrm{unit}, \mathrm{arms}, \mathrm{allocation}, \mathrm{start}, \mathrm{metrics}, \mathrm{guardrails}, \mathrm{analysisPlan}, \mathrm{versions} )
```

For example: unit: user_id population: eligible Reels users allocation: 50/50 primary_metric: 7d retained watch satisfaction guardrails: - report rate - p99 latency - creator exposure concentration Once experiment starts, arbitrary changes should create a new version. This preserves interpretability.

**Deterministic assignment.** For user-level experiment:

```math
\mathrm{bucket} = \mathrm{Hash}(\mathrm{userID},\mathrm{experimentSalt})\bmod N
```

This gives stable assignment. Advantages: same user remains in same arm, no centralized lookup required, assignment scales horizontally. The salt prevents correlated assignments across experiments when desired.

**Why stable assignment matters.** If user switches arm between requests: conversation/feed experience becomes inconsistent. Treatment effects become diluted. Stateful recommendation models may carry contamination across arms. For user-facing ranking, persistent assignment is usually preferable.

**Exposure versus assignment.** A user can be assigned treatment but never actually encounter the changed feature. Therefore distinguish: Assignment from Exposure. ITT—intention-to-treat—estimates effect of assignment. Triggered/exposed analysis estimates something different and may be biased if exposure is endogenous. This distinction matters greatly.

**Estimate the effect of assignment first.** Let $T$ denote randomized assignment and $Y$ the outcome measured for every assigned unit. The difference in mean outcomes between assigned arms estimates the effect of offering the policy, including users who never see it. This is the intention-to-treat effect. It answers a deployment question and keeps the randomized population intact. Check outcome availability and interference between units before interpreting the estimate.

A triggered analysis can increase precision for a more specific question. For example, compare users who reached the same search page before receiving any change from the experiment, if reaching that page was itself unaffected by assignment. Record eligibility in both arms using the same rule. Filtering to users who received a treatment-only experience selects a different set and can break randomization. A treatment-blind label for whether the feature would have been shown can help, but verify that the underlying data and calculation are not changed by the assigned policy. State which population the result describes, because a larger effect in the triggered group is not the expected average effect of rolling out to everyone.

**Experiment collisions.** A user may participate in many experiments. Two ranking experiments can interact. Need namespaces/layers. Example: Feed ranking layer allows only one mutually exclusive experiment. UI layer separate. Ads layer separate. This reduces unintended interactions.

**Orthogonal experiment layers.** Hash independently by layer. Experiments in different layers can coexist. Within one layer: exclusive allocation. This gives scalable concurrent experimentation without combinatorial arm explosion. But important known interactions may still require explicit factorial experiments.

**Factorial experiment.** Suppose: ranking model A/B and: slate diversity off/on. A $2\times2$ design estimates: main effects and interaction: $\tau_{\mathrm{AB}}$. If systems interact strongly, testing separately can mislead. Platform should support factorial designs when justified.

**Primary metrics versus guardrails.** Primary metric answers: did treatment improve the target objective? Guardrails answer: did it damage something unacceptable? For Feed: primary: long-term satisfaction. Guardrails: report rate, latency, crashes, creator concentration. A treatment that improves primary metric but violates hard guardrail should not ship.

**Metric hierarchy.** Useful categories: primary decision metric, secondary explanatory metrics, guardrails, diagnostics. Do not promote a treatment because one of 200 diagnostics is positive. Predeclare primary endpoints. This reduces metric fishing.

**Metric definitions need versioning.** “Watch time” can mean: total, qualified, foreground, non-autoplay. A metric definition change during experiment invalidates comparison. Define: MetricVersion. Historical analysis must reference exact metric semantics.

**Event pipeline.** All experiment-relevant events should include: experiment assignment, release/model version, user/session ID, timestamp, exposure metadata. Then analysis can join outcomes reliably. Do not reconstruct assignment after the fact when avoidable.

**Assignment logging.** Hash-based assignment can be recomputed. But logging actual served configuration is still valuable because: fallbacks, feature flags, region outages, model rollbacks can make actual exposure differ from intended assignment. Serving truth matters.

**Sample-ratio mismatch.** If experiment intended: 50/50 but observed: 52/48, something may be wrong. Test SRM. Potential causes: assignment bug, logging loss, eligibility asymmetry, treatment crash. SRM should be automatic and treated seriously.

**SRM is not a minor dashboard metric.** If randomization is broken: causal estimates may be invalid. Do not continue interpreting lift. First diagnose experiment integrity. This is one of the most important experimentation-system checks.

**Delayed outcomes.** Some metrics mature slowly. Examples: next-day retention, 7-day activity, friend-request acceptance, purchase conversion. At day 1: the 7-day metric is censored. Do not fill missing future outcomes with zero. Platform needs maturity logic.

**Metric maturation.** For metric window: $W=7d$, an exposure at time t becomes mature at t+7d. Dashboard should distinguish: partial estimate from: fully matured cohort. This prevents premature conclusions.

**Cohort analysis.** For delayed metrics, analyze users based on assignment/exposure cohort. Example: users enrolled Monday. Measure their 7-day outcome after next Monday. Rolling dashboards must avoid mixing mature and immature cohorts incorrectly.

**Variance reduction.** At billion-user scale, small effects matter. Variance reduction can dramatically reduce experiment duration. A common method: CUPED. Given pre-treatment covariate X correlated with outcome Y: $Y_{\mathrm{adj}} = Y-\theta(X-E[X])$. Choose: $\theta = \frac{\mathrm{Cov}(Y,X)}{\mathrm{Var}(X)}$. Variance becomes $\mathrm{Var}(Y_{\mathrm{adj}}) = \mathrm{Var}(Y)(1-\rho^2)$ under idealized assumptions.

**CUPED intuition.** If users who historically watch a lot continue watching a lot: pre-period watch time predicts experiment-period watch time. Subtracting predictable baseline variation leaves treatment signal clearer. This can substantially improve power. But X must be pre-treatment. Using treatment-affected covariates introduces bias.

**Regression adjustment.** More generally:

```math
Y_i = \alpha+\tau T_i+\beta^\top X_i+\epsilon_i
```

With randomized T, regression adjustment can improve precision. Use robust standard errors appropriate to randomization unit. The experimentation platform should support standardized covariate sets.

**Stratified randomization.** If important subgroups differ strongly: region, device, user activity. Randomize within strata. This ensures balance. But too many strata complicate implementation. Hash-based bucket systems can implement stratification through separate allocation maps.

**Clustered standard errors.** If randomization unit is: user, but repeated observations per user exist: do not treat events as independent. Aggregate to user-level or use cluster-robust variance. Otherwise confidence intervals become artificially narrow. This is a classic analytics mistake.

**Randomization unit and analysis unit must align.** If experiment assigned by creator but analysis treats every impression independently: variance is understated. Effective sample size is number of independent randomized units, not event count. At Meta scale, billions of events can still correspond to only thousands of independent clusters.

**Minimum detectable effect.** Before experiment: estimate baseline variance $\sigma^2$. For desired power and significance, compute approximate required: $n \propto \frac{\sigma^2}{\mathrm{MDE}^2}$. If expected effect is tiny and metric noisy: experiment may need enormous duration. Do power analysis before running.

**Practical significance versus statistical significance.** At 1B users, a trivial effect may be highly statistically significant. Example +0.001% watch time. Question: does product impact justify complexity/cost? Report effect size and CI, not merely p-value.

**Sequential monitoring problem.** Teams want to look at results every hour. Repeated significance testing at fixed 5% threshold inflates false-positive rate. Need: alpha spending, group sequential tests, always-valid confidence sequences, or predefined decision checkpoints. Do not repeatedly peek with ordinary t-test.

**Sequential testing.** One conceptual approach: allocate total error budget: $\alpha$ across interim analyses. Early stop if strong evidence. Continue otherwise. The exact statistical method matters less than recognizing repeated peeking changes inference.

**Safety stopping rules.** Even if primary efficacy test uses formal sequential method, guardrails may have aggressive safety thresholds. Example: report rate +20%. Stop immediately. Safety rollback need not wait for full-powered primary outcome. Separate efficacy stopping from operational/safety stopping.

**Novelty and primacy effects.** A UI/ranking change may perform unusually well initially because users notice it. Or poorly because users need adaptation. Plot treatment effect over time. Do not rely only on experiment-wide average. Longer tests reveal persistence.

**Day-of-week effects.** User behavior varies by weekday/weekend. Run experiments over full weekly cycles when metrics sensitive. A 2-day Monday–Tuesday test can misestimate weekend product effects. Randomization controls contemporaneous variation, but duration still matters for delayed and adaptive effects.

**Carryover effects.** Suppose ranking treatment changes what creators a user follows. If user later returns to control: their state remains altered. This makes crossover designs difficult. Persistent systems require persistent assignment or washout.

**Switchback experiments.** Useful when unit is a shared marketplace/system rather than individual user. Alternate whole market/region between: control, treatment over time blocks. Example: ads auction policy. At time block b: $T_b\in\lbrace 0,1\rbrace$. Compare matched blocks. This reduces simultaneous interference.

**Switchback design details.** Choose block length longer than: system response lag, pacing stabilization, cache effects. But shorter than major demand drift where possible. Randomize treatment order. Use time fixed effects/blocking. Too-short blocks cause carryover. Too-long blocks reduce number of independent units.

**Ads budget interference.** Suppose campaign budget: B is shared across control and treatment users. Treatment wins/spends more. Remaining budget for control decreases. Then $Y_{\mathrm{control}}$ depends on treatment assignment elsewhere. Ordinary user randomization fails. This was central in the ads mock.

**Virtual budget splitting.** Partition campaign into $B_C,\quad B_T$. Each arm has independent pacing/ledger. Then treatment cannot consume control's budget. This improves isolation. But splitting reduces liquidity and can alter auction dynamics. Experiment design itself changes market. Need quantify that.

**Marketplace equilibrium effects.** Even with budget isolation, advertisers may later change bids when system rolls out. Short experiment estimates partial-equilibrium response. Long-run effect includes advertiser adaptation. Thus experiment result may not equal global launch equilibrium. For major auction changes: staged scale tests and longer observation are important.

**Creator-side interference.** A ranking treatment gives some creators more exposure. Creators respond by: posting more, changing format, changing timing. Their new content reaches both treatment and control users. Treatment changes supply. Again, interference.

**Two-sided experiments.** Possible randomization on: users, creators, both. A two-sided marketplace experiment can have quadrants: control user/control creator, control user/treatment creator, treatment user/control creator, treatment user/treatment creator. This can help decompose direct and supply-side effects. But complexity grows rapidly. Use only when needed.

**Graph interference.** Social recommendation creates edges. If treatment recommends user A to B and they connect, that edge affects future recommendations for C. Potential outcome: $Y_i(T_i,T_{\mathrm{neighbors}})$. Individual randomization is contaminated. Use cluster/ego-cluster experiments.

**Graph cluster randomization.** Partition social graph into communities. Assign cluster-level treatment. Minimize edges crossing arms. Goal: cut edges small. This reduces spillovers. But cluster sizes vary and independent unit count drops. Power can become much lower than user-level tests.

**Ego-cluster randomization.** Choose ego users and include relevant neighborhoods in same treatment arm. This localizes social effects. Challenges: overlapping egos, coverage, complex assignment. Still useful conceptually.

**Partial interference assumptions.** Sometimes assume interference occurs primarily within known clusters. Then $Y_i$ depends on assignments inside cluster but not outside. This makes analysis tractable. The validity of this assumption should be tested, not asserted.

**Exposure models for interference.** Instead of binary treatment, define neighborhood exposure:

```math
Z_i = \frac{\text{no. }\text{treated neighbors}} {\text{no. }\text{neighbors}}
```

Then study: $Y_i(T_i,Z_i)$. This estimates spillover effects. Useful in social-network experiments.

**Instrumentation for graph experiments.** Need log: user arm, neighbor treatment exposure, graph snapshot/version. Otherwise later interference analysis is impossible. Experiment infrastructure should support graph-aware metadata.

**Recommendation experiments can alter training data.** Suppose control and treatment both feed interaction logs into tomorrow's global model. Treatment changes exposure distribution. Tomorrow's global model incorporates treatment behavior. Now control indirectly receives treatment influence. This is training-loop interference.

**Freeze or isolate training during key experiments.** For clean short-term test: freeze global model. Or: train arm-specific models from arm-specific data. The latter is expensive. Alternative: log and model contamination explicitly. For important continual-learning experiments, this must be considered.

**Model version pinning.** An experiment that starts with: M1 control, M2 treatment should not silently become: M1.3 versus M2.7 unless continual updates are part of treatment. Pin release bundle when testing a specific model. Experiment definition should state model-update policy.

**Triggered metrics.** Some ranking change only affects users who open Reels. Primary overall-user ITT may dilute effect heavily. You can report: overall ITT and: pre-treatment-defined eligible/trigger population. The triggering condition should not depend on treatment outcome. For example: “users who opened Reels before assignment period” is safer than: “users who opened Reels after treatment.”

**Ratio metrics.** Example: CTR:

```math
\mathrm{CTR} = \frac{\sum \mathrm{clicks}} {\sum \mathrm{impressions}}
```

Its variance is not same as simple average of independent Bernoullis if impressions/user vary. Use: delta method, bootstrap, user-level aggregation. Experiment platform should provide correct estimator implementations.

**Heavy-tailed metrics.** Watch time, creator revenue, spend can be extremely heavy-tailed. A few users dominate. Techniques: winsorization, log transforms, robust estimators. But altering metric changes estimand. Document explicitly. Do not quietly clip because variance is inconvenient.

**Bootstrap.** User-level bootstrap can estimate uncertainty for complex metrics. At billion-user scale, exact bootstrap is expensive. Use: Poisson/bootstrap weights, distributed aggregates, analytical approximations. Platform should abstract this.

**Metric computation architecture.** Rather than scanning raw events for every dashboard query: pre-aggregate sufficient statistics by: experiment, arm, day, metric, segment. Examples: count, sum, sum-of-squares, covariate sums. Then analysis can compute effects quickly. This is essential at scale.

**Streaming metrics.** Operational canary metrics need near-real-time: errors, latency, crashes, report rate. Compute via streaming aggregates. Primary long-term product metrics can use slower exact pipelines. Do not use one pipeline for both.

**Fast versus authoritative metrics.** Fast dashboard: minutes delay, approximate. Authoritative analysis: hours/day, fully deduped, matured, corrected. Label clearly. Avoid teams making final launch decisions on noisy streaming preview.

**Experiment ramp service.** Typical stages: internal, 0.1%, 1%, 5%, 25%, 50%, 100%. Promotion based on: service health, guardrails, experiment integrity, statistical evidence. A ramp is itself a state machine.

**Automatic rollback.** If: crash rate, latency, critical safety metric exceeds threshold: reduce allocation automatically. Rollback mechanism should be tested. Do not require human code deployment to stop bad treatment.

**Ramp changes affect analysis.** If treatment share changes: assignment probabilities vary over time. For simple stable hash buckets, user cohorts may be added incrementally. Analysis should track enrollment time. Do not mix pre-ramp and post-ramp periods blindly.

**Sticky ramps.** When moving: 1%→5%, keep original 1% treated users treated. Add new users. Avoid arm switching. Hash threshold assignment naturally supports this.

**Ramp-up bias.** Early 1% cohort may not be representative if bucket assignment accidentally correlated with geography/device. Good hashing should prevent. Still verify balance and SRM at every stage.

**Holdouts.** Maintain long-lived global holdout against accumulated product changes. Purpose: estimate cumulative effect of months of experimentation. But long-term holdout users may have materially different experience. Use carefully and ethically. Still valuable for measuring aggregate system drift.

**Cumulative experimentation effect.** Individual wins may each be tiny. Together they can interact. Global holdout helps answer: did years of launches actually improve long-term metrics? This is difficult to infer from isolated tests.

**Heterogeneous treatment effects.** Average effect can hide: +5% new users, -3% power users. Analyze prespecified slices: region, device, user tenure, graph degree, content category. But many slices create multiple-comparison problems. Use hierarchical/predeclared analysis.

**Personalization of treatment.** If treatment effect heterogeneous, eventually policy may choose: treat users where beneficial. But then this becomes a contextual policy/bandit problem. First estimate heterogeneity robustly. Do not overfit noisy subgroup effects.

**Multiple comparisons.** If 100 metrics tested at 5%: false positives expected. Primary metric predeclared. For broad explorations: FDR control or confirmation experiments. Experiment platform should visually distinguish exploratory from decision metrics.

**Novel metric creation after seeing result.** Dangerous: “primary metric was flat, but metric #137 is +2%, let's ship.” This is post-selection bias. Useful discovery can seed a new confirmatory test. Do not retroactively redefine success.

**Experiment metadata and reproducibility.** For every experiment store: code/config version, model/release IDs, population query, randomization salt, metrics, analysis version. Then months later reproduce why decision was made. This matters in huge organizations.

**Configuration changes during experiment.** If urgent bug fix changes both arms identically: record it. If treatment config changes: new experiment version. Do not silently mutate treatment while keeping same experiment ID.

**Logging loss.** If treatment logs fewer events due instrumentation bug: metrics can falsely appear lower. Cross-check client/server counters. Use invariant metrics: daily active assigned users, request count. Experiment integrity monitoring should detect logging asymmetry.

**Missing-not-at-random outcomes.** Suppose treatment crashes app before engagement event can log. Observed watch time among survivors may look good. Guardrail crash metric reveals issue. Do not condition primary metrics only on successfully logged sessions. ITT and reliable exposure logging matter.

**Experiment-induced latency.** New model increases: p99 by 50ms. That can itself reduce engagement. End-to-end A/B captures total effect. Offline quality evaluation does not. This is why systems and ML metrics should be evaluated jointly.

**Mediation analysis.** If ranking treatment changes engagement because latency changed, perhaps model quality itself is fine. Mediation analysis may help diagnose: Treatment → latency → outcome versus: Treatment → recommendations → outcome. But release decision is usually about total product effect unless latency can be independently optimized.

**Counterfactual decomposition.** Shadow inference can estimate model-quality differences at fixed candidate sets. Online A/B captures total system effect. Together they help localize. Do not replace randomized experiment with offline decomposition.

**Long-horizon treatment effect.** For recommender: day 1: more watch. day 14: fatigue. Therefore estimate effect curve: $\tau(t)$. Retention/cohort analysis should be native to platform. One scalar at day 2 is insufficient for long-term changes.

**Repeated exposure and treatment dosage.** Treatment might only influence some requests. Define dosage: number/fraction of treatment exposures. Could study dose-response. But dosage is post-treatment and generally endogenous. Use for diagnostics, not naïve causal subgrouping.

**Creator metrics require creator-level variance.** A treatment's effect on creator ecosystem might be: revenue, exposure, posting frequency. Randomization often at user side, but outcomes correlated by creator. Standard errors may need two-way clustering or specialized marketplace analysis. This is an advanced point.

**Two-way clustered errors.** Observations may correlate within: users and: creators. For impression-level marketplace metrics, one can consider two-way clustered variance. At massive scale, implementation is more complex. A platform can provide approved estimators instead of letting every team implement ad hoc statistics.

**Ads experiments need financial consistency.** Treatment can alter: spend, billing, pacing. Metric pipelines must reconcile with authoritative financial ledger. Do not estimate revenue solely from click logs if billing corrections/refunds exist. Use final authoritative data for decision metrics.

**Delayed advertiser metrics.** Advertiser ROI may mature days later. A treatment increasing immediate revenue but hurting 7-day ROAS could be bad. Ads experiments require multiple maturation horizons. Same principle as user retention.

**General-equilibrium warning.** An experiment on 1% traffic may not predict 100% launch. Why? At 1%: budget constraints may barely bind. At 100%: they bind strongly. Creator supply may adapt. Caches/capacity may saturate. Therefore consider: Effect(scale) not constant. Ramp experiments themselves provide information about scale dependence.

**Treatment effect by ramp level.** Track effect at: 1%, 5%, 25%, 50%. If lift shrinks systematically with scale: interference/equilibrium likely. This is important evidence before global rollout.

**Capacity interference.** Treatment ranker may consume more GPU. Shared serving pools can increase latency for control. Control is contaminated. For clean performance experiment: partition capacity or include congestion as part of system-level effect intentionally. Be clear which estimand you want.

**Capacity-isolated experiment.** Reserve: control compute pool, treatment compute pool. Then each arm's latency reflects its own load. This is more expensive but gives clearer causal comparison. Useful for major inference architecture changes.

**Experiment prioritization.** At large company, thousands of concurrent experiments. Need governance to avoid: resource exhaustion, conflicting changes, user overexposure. Experiment platform tracks allocations and incompatible namespaces. Potential quota per product/team.

**User experiment load.** If one user simultaneously sees 50 experiments: interactions become difficult to interpret. Orthogonal layers help. May impose max active experiments/user in sensitive products. This is a platform policy choice.

**Guardrail ownership.** Some metrics should be centrally enforced: privacy, integrity, crashes, latency. Teams should not remove them from their experiment definition. Central guardrails ensure consistent safety.

**Metric computation correctness tests.** Experiment metric code can itself be wrong. Maintain: synthetic datasets with known lift, A/A tests, invariant metrics. A/A should produce roughly uniform p-values and no systematic bias.

**A/A tests.** Randomly split identical treatment. Expected: $\tau=0$. Use to validate: assignment, logging, metric pipeline, variance estimation. Run continuously. If A/A shows frequent false positives: platform statistics are untrustworthy.

**Synthetic effect injection.** Take historical data and inject known treatment effect. Check estimator recovers it. Useful for complex metrics/CUPED pipelines. Testing experimentation infrastructure should itself be systematic.

**Metric guard against Simpson's paradox.** Global effect positive while every major region negative can arise from composition shifts. Randomization usually balances composition, but eligibility/logging bugs can still create issues. Always inspect arm balance and prespecified strata. Don't rely on aggregate alone.

**Experiment population changes.** Eligibility logic may be dynamic. If treatment affects eligibility for future exposure: population itself becomes endogenous. Use assignment cohort defined pre-treatment where possible. Be explicit about estimand.

**Notification of metric degradation.** Near-real-time alert: “Treatment report rate +35%.” But avoid automatic repeated statistical spam on noisy tiny samples. Use minimum exposure thresholds and severity rules. Operational versus inferential alerting should differ.

**Decision service.** At experiment end, produce: effect estimate, CI, maturity status, SRM status, guardrail status, segment analysis, interference notes. Not merely: GREEN / RED. Human decision-makers need enough context.

**Automated launch criteria.** Routine low-risk changes can auto-promote if: experiment integrity passes, primary metric non-inferior/improved, guardrails pass, capacity pass. High-impact changes may require review. Automation should encode policy, not replace judgment where externalities are complex.

**Non-inferiority.** Sometimes goal is cost reduction at matched quality. Hypothesis: $\tau > -\delta$. If user metric remains within tolerance while compute drops 30%, treatment can be a win. This is common for ranking/inference efficiency experiments. Do not require every change to increase engagement.

**Equivalence tests.** For infrastructure migration: want no meaningful product change. Test: $|\tau|< \delta$. Ordinary “not significant” does not prove equivalence. This distinction is important.

**Experiment with very large sample size.** With massive n, virtually any tiny difference becomes significant. Set practical decision thresholds: $|\tau|>\delta_{\mathrm{practical}}$. Otherwise teams optimize statistically detectable noise.

**Failure: treatment looks great in first 6 hours, flat after 7 days.** Likely novelty or short-term effect. Do not ship based on early peek. Use predeclared duration and long-term metrics.

**Failure: treatment and control sample ratio is 55/45.** Stop causal interpretation. Check assignment/eligibility/logging. This is an experiment-integrity incident.

**Failure: primary metric flat but one obscure metric huge positive.** Treat as hypothesis generation. Run confirmatory experiment. Do not post-select.

**Failure: control latency increases when treatment ramps.** Shared capacity interference. Partition pools or model congestion explicitly. Control is no longer independent.

**Failure: ad treatment boosts revenue but control revenue falls simultaneously.** Shared campaign budgets/pacing. User-level randomization invalid. Use virtual budget split or marketplace-level design.

**Failure: graph recommendation treatment effect vanishes at higher ramp.** Likely network spillover or saturation. Inspect cross-arm edges and graph evolution. Cluster experiment may be required.

**Failure: creator supply shifts after one week.** Treatment altered marketplace behavior. Short-term user metric underestimated long-run effects. Extend experiment or use creator-side randomization.

**Failure: treatment lift disappears after model retraining.** Training data contaminated across arms. Pin model or isolate training pipelines. Experiment was not testing a stable treatment.

**Failure: A/A tests repeatedly show positive lift.** Potential metric bias, assignment imbalance, or variance estimator bug. Do not trust platform until fixed. This is analogous to model-eval canaries.

**Failure: metric dashboard shows lift before labels mature.** UI/data issue. Maturity metadata must be explicit. Never display immature delayed metric as final.

**Failure: treatment improves average but hurts low-degree/new users badly.** Heterogeneous effect. Decide whether to: reject, target treatment, fix cold-start path. Average effect alone insufficient.

**Failure: 0.01% lift statistically significant, deployment doubles complexity.** Assess practical value. Experiment platform should show: absolute effect, relative effect, confidence, estimated annual/product impact. Statistical significance is not decision utility.

**Failure: experiment result changes after authoritative batch pipeline arrives.** Streaming preview was approximate or dedup incomplete. Final decisions should use authoritative data for material launches. Fast metrics are for monitoring, not necessarily final inference.

**Strong 5-minute Meta-style answer.** A strong answer would sound like: “I would build the platform around explicit causal estimands and multiple randomization units rather than assuming every test is user-level. The experiment manifest defines population, unit, allocation, release bundle, primary metrics, guardrails, maturity windows and analysis plan. Deterministic hash assignment gives sticky user treatment at enormous scale, while cluster and switchback assignment handle graph and marketplace cases.” Then: “Every served request logs both assignment and actual exposure, and the metric system has two lanes: a near-real-time pipeline for operational guardrails and an authoritative batch pipeline for deduplicated, fully matured product and financial outcomes. Sample-ratio mismatch, A/A health, metric maturity and assignment integrity are first-class gates before interpreting lift.” Then: “For precision I would support pre-treatment regression adjustment such as CUPED, correct clustering at the randomization unit, power/MDE calculations and sequential-testing methods so teams cannot repeatedly peek with fixed-threshold p-values. I would report effect sizes and confidence intervals because billion-user experiments can make meaningless changes statistically significant.” Then: “The hard part is interference. Ads treatments share campaign budgets, graph treatments create social edges, creator-ranking treatments alter supply, and compute-heavy ranking treatments can congest control traffic. Depending on the mechanism I would use virtual budget splitting, graph or ego-cluster randomization, switchbacks, capacity-isolated pools, or marketplace-level experiments.” Finally: “I would also account for training-loop contamination: if treatment-generated interactions train tomorrow's global model, control can indirectly receive the treatment. For critical tests I would pin model versions or isolate training data. The experiment platform is therefore not just an A/B calculator—it is the causal control plane for a system in which users, creators, advertisers, models, and the graph all react to the treatment.”

**What separates a senior answer.** A medium answer says: “Hash users into control and treatment, compute metrics, and use a t-test.” A senior answer distinguishes assignment from exposure and ITT from triggered analyses; treats delayed outcomes as censored until mature; understands CUPED and clustering; handles sequential peeking correctly; tests experiment infrastructure with A/A runs and SRM detection; recognizes that user-level randomization breaks under shared ad budgets and social-network spillovers; understands training-data contamination between arms; and anticipates that treatment effect may change materially with rollout scale because the marketplace itself moves toward a new equilibrium.

### Expert check: Mock 6 (experimentation platform)

**Sample sizes that decide what the platform must offer.** Detecting a 0.5% relative change in a metric with a coefficient of variation of 5 needs about 15.7 million users per arm at the 5% level with 80% power. CUPED with a pre-period covariate correlated at 0.7 removes 49% of the variance and halves this to 8.0 million (Chapter 96, "Variance reduction"). Triggering matters even more when an effect is confined to a subpopulation. If only 10% of users can see the change, an all-user analysis sees an effect ten times smaller and needs about 1.6 billion users per arm. A triggered analysis needs 15.7 million triggered users, about 157 million per arm, provided the trigger is evaluated identically in both arms, as the corrected paragraph above explains.

**Rubric: what fails the bar.** A candidate fails who peeks without sequential methods, ignores sample-ratio mismatch, randomizes users where interference crosses them (creators, advertisers, social graphs), or conditions on exposure that depends on the arm. A candidate passes who builds the platform around power (variance reduction, triggering, sequential tests), validates with A/A tests, and offers cluster, budget-split and switchback designs where users are not independent.

### Follow-up on a missing source of recommendations

The source that supplies new creators stops responding for ten minutes. The system falls back to familiar candidates, and average watch time rises. Check how candidate recall, new-creator exposure, hides and return visits moved during the outage. A result set can have more watch time today and less discovery value over the week. Replay matched requests with and without the missing source and give both versions the same candidate and scoring budget. Use online exposure data to evaluate the effect on users and creators. Historical data collected under one ranking policy may not tell you how an unexposed creator would have performed.

## Laboratory: the numbers in the expert checks

The laboratory recomputes the numbers of the six expert checks: how much of a heavy ranker's top 20 a pre-ranker keeps as a function of their correlation and the cut, budget pacing with the dual multiplier against spending until the budget is gone, Zipf cache hit rates, two-hop fan-out under a skewed degree distribution, the bias–variance optimum of an update interval, and experiment sizes with CUPED and triggering. It runs on a CPU in about a second.

```python
# Laboratory: the numbers behind the expert checks of the Meta-style mocks (Chapters 73, 78, 80, 83, 96).
import math, numpy as np
from scipy import stats
m137_rng = np.random.default_rng(13701)
# Mock 1. How many candidates must the pre-ranker pass on to keep the heavy ranker's top 20 out of 5,000?
n_c, trials = 5000, 400
for rho in (0.6, 0.8, 0.9):
    keep = {K: [] for K in (100, 300, 1000)}
    for _ in range(trials):
        heavy = m137_rng.normal(0, 1, n_c)
        pre = rho * heavy + math.sqrt(1 - rho ** 2) * m137_rng.normal(0, 1, n_c)
        top = np.argsort(-heavy)[:20]; rank = np.argsort(np.argsort(-pre))
        for K in keep: keep[K].append(np.mean(rank[top] < K))
    print(f"Mock 1: pre-ranker correlation {rho}: share of the heavy top-20 kept in the pre-ranker's top K: " +
          ", ".join(f"K={K}: {np.mean(v):.3f}" for K, v in keep.items()))
# Mock 2. Budget pacing as a dual variable: bid alpha*v with alpha = 1/(1+lambda); compare with no pacing (spend until the budget is gone).
T = 100_000                                                    # opportunities over one day, traffic peaks in the evening
hour = np.sort(m137_rng.uniform(0, 24, T)); weight = 1 + 0.8 * np.sin((hour - 14) / 24 * 2 * np.pi)
keep_idx = m137_rng.random(T) < weight / weight.max(); hour = hour[keep_idx]; n = len(hour)
v = m137_rng.lognormal(0, 0.6, n)                              # advertiser value of each opportunity
price = m137_rng.lognormal(0.3, 0.5, n)                        # highest competing bid (second-price: pay it if we win)
budget = 0.15 * np.sum(np.where(v > price, price, 0))
def m137_run(alpha):
    win = alpha * v > price; spend = np.cumsum(np.where(win, price, 0)); ok = spend <= budget
    return np.sum(np.where(win & ok, v, 0)), np.sum(np.where(win & ok, price, 0)), hour[np.argmax(~ok)] if (~ok).any() else 24.0
val0, sp0, end0 = m137_run(1.0)
lo, hi = 0.0, 50.0
for _ in range(60):                                            # bisection on lambda so that paced spend meets the budget
    lam = (lo + hi) / 2; _, sp, _ = m137_run(1 / (1 + lam))
    lo, hi = (lam, hi) if sp > budget * 0.999 else (lo, lam)
val1, sp1, end1 = m137_run(1 / (1 + lam))
print(f"Mock 2: no pacing: budget gone at hour {end0:.1f}, value {val0:,.0f}; paced (lambda {lam:.2f}, alpha {1 / (1 + lam):.3f}): "
      f"spend {sp1 / budget:.3f} of budget, value {val1:,.0f} ({val1 / val0 - 1:+.1%})")
# Mock 3. Cache hit rate for feature reads under Zipf(1) popularity over 1e9 entities.
for K in (10 ** 6, 10 ** 7, 10 ** 8):
    hit = (math.log(K) + 0.5772) / (math.log(1e9) + 0.5772)
    print(f"Mock 3: cache of the hottest {K:.0e} of 1e9 entities: hit rate {hit:.3f}; misses at 20B reads/s {20e9 * (1 - hit) / 1e9:.1f}B/s")
# Mock 4. Friend-of-friend fan-out with a skewed degree distribution (mean about 500): the friendship paradox.
deg = m137_rng.lognormal(math.log(500) - 0.5 * 1.0 ** 2, 1.0, 2_000_000)
print(f"Mock 4: mean degree {deg.mean():.0f}; mean degree of a friend E[k^2]/E[k] {np.mean(deg ** 2) / deg.mean():,.0f}; "
      f"two-hop paths for a typical user ~ {deg.mean() * np.mean(deg ** 2) / deg.mean():,.0f} (vs 500^2 = 250,000)")
# Mock 5. How often to update: random-walk drift sigma_d^2 per minute against estimation noise sigma_e^2/(n * interval).
sd2, se2, rate = 1e-6, 0.25, 50_000                            # drift variance per minute, per-event noise, events per minute
for D in (1, 5, 15, 60, 240):
    print(f"Mock 5: update every {D:>3} min: excess squared error {sd2 * D / 2 + se2 / (rate * D):.2e}")
print(f"Mock 5: optimum interval sqrt(2 se2 / (rate sd2)) = {math.sqrt(2 * se2 / (rate * sd2)):.0f} min")
# Mock 6. Users needed: a 0.5% relative change in a metric with coefficient of variation 5, with CUPED and with triggering.
za, zb = stats.norm.isf(0.025), stats.norm.isf(0.2)
n0 = 2 * (za + zb) ** 2 * 5 ** 2 / 0.005 ** 2
print(f"Mock 6: users per arm {n0:,.0f}; with CUPED at rho 0.7: {n0 * (1 - 0.49):,.0f}")
f = 0.1                                                        # 10% of users trigger; the effect exists only among them
print(f"Mock 6: effect only in a triggered 10%: an all-user (ITT) analysis sees a 10x smaller effect with about the same variance, "
      f"so it needs {n0 / f ** 2:,.0f} users per arm; a triggered analysis needs {n0:,.0f} triggered users, {n0 / f:,.0f} users per arm")
```

**Measured output.** The share of the heavy ranker's top 20 kept in the pre-ranker's top 100, 300 and 1,000 is 0.378, 0.609 and 0.872 at $\rho=0.6$; 0.690, 0.899 and 0.994 at $\rho=0.8$; and 0.890, 0.988 and 1.000 at $\rho=0.9$. Without pacing the budget is gone at hour 3.4 with value 5,250; with $\lambda=1.36$ (multiplier 0.424) the budget is spent exactly and the value is 10,379 (+97.7%). Caches of $10^6$, $10^7$ and $10^8$ of $10^9$ entities hit 0.676, 0.784 and 0.892 of reads, leaving 6.5, 4.3 and 2.2 billion misses per second. With mean degree 500 the mean degree of a friend is 1,359, and a typical user has about 679,000 two-hop paths. The excess squared error is $5.5\times10^{-6}$, $3.5\times10^{-6}$, $7.8\times10^{-6}$, $3.0\times10^{-5}$ and $1.2\times10^{-4}$ for updates every 1, 5, 15, 60 and 240 minutes, with the optimum at 3 minutes. An experiment needs 15,697,759 users per arm, 8,005,857 with CUPED; for an effect confined to 10% of users, 1,569,775,947 per arm without triggering and 156,977,595 with it.

## Fundamentals and follow-up

### Feed quality and interference

**Fundamentals.** A team randomizes users to feeds and measures average watch time. What is the assignment unit?

**Follow-up.** Creators adjust their behavior based on aggregate audience response. Why can a user-level experiment understate a launch effect? How could you test that?

### Worked solutions

**Fundamentals.** The user is the randomized unit, even if each user watches many videos or opens multiple sessions.

**Follow-up.** Treatment and control users may share creators, so both groups experience supply changes induced by treatment. The difference between users then measures a partial exposure setting. A cluster or market-level experiment can reduce spillovers when clusters are sufficiently separate. Check cross-cluster traffic and account for cluster-level uncertainty.
