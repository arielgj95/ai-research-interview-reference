# Cross-company adversarial mocks I: scale, incidents, cost and scaling failures

Latency doubles and quality falls, but the service has the same software version as yesterday. The incident might be in upstream data, the traffic mix, or the resources each request consumes. Start with a symptom and find a measurement that can tell two explanations apart.

The cases below change one important constraint at a time. Use the numbers to decide what to inspect first and what would justify a fix.

| Mock | Prompt | Related chapters |
|---|---|---|
| 1 | Rank billions of dynamic candidates under 100 ms | Chapters 78, 82, 100 |
| 2 | Quality down 15%, p99 doubled, GPU utilisation halved, no deployment | Chapters 77, 102 |
| 3 | Offline quality excellent, serving cost ten times too high | Chapters 45, 74, 89 |
| 4 | A/B lift vanished after two days and long-term metrics turned negative | Chapters 4, 96 |
| 5 | A 200B model scales only 2.5 times from 64 to 1,024 GPUs | Chapters 41–43, 98 |

## Cross-Company Adversarial Mocks

These adversarial mocks are designed to remove the comfort of a named template. Several begin with symptoms rather than a product prompt; others mix model quality, systems performance, causality, privacy, and reliability. Diagnose the first-order bottleneck before proposing a redesign.

## Mock 1 — “Rank Billions of Dynamic Candidates Under a 100 ms SLA”

Assume an interviewer at Meta, Amazon, Google DeepMind, OpenAI, or Anthropic gives you only: “Design an ML system that ranks billions of dynamic candidates for each request. The service must respond in under 100 ms.” This is deliberately underspecified. The first thing being tested is not whether you know Transformers, vector databases, or two-tower retrieval. It is whether you recognize that:

**“ranking billions of candidates” is not yet a well-defined ML problem.**

You first need to determine what kind of decision system you are building.

**Do not immediately say “use ANN + ranker”.** That is a reasonable architecture for many systems, but it is premature. “Candidate” could mean: - videos in a recommendation feed, - products in search, - ads in an auction, - tools/models in an LLM router, - accounts in social recommendation, - actions in an agent, - transactions requiring fraud intervention. The objective and constraints differ radically. For example, in recommendation: maximize long-term user utility. In ads: maximize constrained marketplace value. In fraud: minimize expected decision cost. In search: maximize relevance and downstream task success. So I would begin: “Before choosing the retrieval and ranking stack, I want to clarify what a candidate represents, what action follows ranking, whether candidates have hard eligibility constraints, and what the ultimate success metric is. The architecture for ads, search, recommendation, and risk can look superficially similar while having very different correctness requirements.” That is a strong opening.

**Clarify the decision contract.** I would ask or establish assumptions around four things:

1. What is the candidate?
2. What is the objective?
3. What state changes after selection?
4. Which constraints are hard?

Suppose the interviewer says: “Think of a personalized content/product recommendation surface. Candidates arrive continuously, and we need to return the top 20.” Now we can proceed. Assume $N_{\mathrm{corpus}}=5\times10^9$ active or potentially eligible candidates. Peak traffic: $`Q=1M~\mathrm{requests}/s`$. Return $K=20$. Backend latency: p99 < 100ms. Candidates change continuously. User context changes continuously. The system must support personalization.

**State the impossibility result immediately.** You cannot score all: 5B candidates per request. At 1M requests/s: $5\times10^{15}$ candidate scores/s. Even if each score took only 1000 FLOPs, that is $`5\times10^{18}~\mathrm{FLOP}/s`$. And 1000 FLOPs is unrealistically cheap for a serious personalized model. Therefore:

**the fundamental architecture must be multi-stage candidate reduction.**

This is the first derived design decision.

**The canonical architecture.** A generic solution is:

```math
5B \rightarrow 10^4 \rightarrow 10^3 \rightarrow 10^2 \rightarrow 20
```

For example:

```text
Request
   |
   v
Context / User State
   |
   +------------------------+
   |          |             |
   v          v             v
Retriever A Retriever B  Retriever C
   |          |             |
   +----------+-------------+
              |
              v
       Candidate Union
        ~10K candidates
              |
              v
      Eligibility / Dedup
              |
              v
         Pre-ranker
         10K -> 1K
              |
              v
        Heavy Ranker
          1K -> 100
              |
              v
      Slate / Constraints
          100 -> 20
              |
              v
           Response
```

This architecture appears across Meta, Amazon, Google, and many other large-scale ranking systems. But what changes by company is what each stage means.

**Candidate generation optimizes recall, not final utility.** This distinction is critical. The retrieval layer should aim for $\mathrm{Recall}@K$ of potentially excellent candidates under a strict compute budget. The heavy ranker then optimizes final utility. A good phrase to use:

**Candidate generation optimizes recall under a compute budget; ranking optimizes utility within the retrieved support.**

If retrieval never returns candidate i, no downstream model can recover it. Therefore the upper bound on final quality is constrained by candidate-generation recall.

**Multi-source retrieval.** Using one retrieval mechanism is dangerous. I would generally combine sources such as: lexical/structured retrieval, dense ANN retrieval, graph-based retrieval, behavioral collaborative retrieval, fresh/trending source, exploration source. Why? Because every representation has blind spots. Dense ANN may miss exact identifiers. Lexical search may miss semantic similarity. Collaborative retrieval can suppress new items. Trending sources handle rapidly emerging content. The candidate portfolio provides robustness.

**Two-tower dense retrieval.** For personalized semantic retrieval: $q=f_\theta(\mathrm{user},\mathrm{context})$ $`v_i=g_\phi(\mathrm{candidate}_i)`$.
Score: $s(q,i)=q^\top v_i$. Candidate embeddings are precomputed. At request time: compute q, query ANN. This converts billions of candidates into perhaps $10^3-10^4$ approximate nearest neighbors.

**Why two towers are useful.** They factor the expensive cross-candidate computation. If instead score were: f(user,item) with arbitrary cross-attention, you would need to evaluate it on every candidate. Two-tower architecture gives $f(\mathrm{user})^\top g(\mathrm{item})$ which is indexable. The price is reduced interaction expressivity. That is why two-tower is usually retrieval, not final ranking.

**Why ANN is still approximate.** Approximate nearest neighbor introduces a quality-latency trade-off. You choose: index type, probe count, search depth, quantization. Higher recall: more computation. Lower latency: may miss true nearest neighbors. Measure: $\mathrm{Recall}@K_{\mathrm{ANN}}$ against exact brute-force evaluation on sampled subsets. This is a systems metric, not simply an algorithm choice.

**Index size arithmetic.** Suppose 5B candidate embeddings. Dimension: $d=256$. FP16 storage: $5B\times256\times2 = 2.56\mathrm{TB}$. That is raw vectors only. ANN index structures add overhead. Replication for throughput/HA multiplies again. Therefore: sharding, compression, quantization become important. For example INT8: $5B\times256\times1 = 1.28\mathrm{TB}$. Product quantization can reduce further at some recall cost.

**Sharding strategy.** Could shard by: ID, region, category, language, time. Pure hash sharding gives load balance. Semantic sharding reduces fanout but risks recall if query should cross partitions. A common solution: route to several likely semantic partitions plus fallback/global partitions. Then merge local top-K.

**Fanout and tail latency.** Suppose ANN query fans out to: 100 shards. Request latency may approach: $\max(T_1,\dots,T_{100})$ rather than mean. One slow shard can dominate p99. Therefore reduce fanout or use: replication, hedging, deadline-aware partial merge, partition pruning. At scale, tail latency is a first-class design constraint.

**Dynamic candidates require base + delta indexes.** If new candidates arrive continuously, rebuilding a 5B-item index every minute is impossible. Use $\mathrm{Index} = \mathrm{Base} + \mathrm{Delta}$. Base index: large, compact, periodically rebuilt. Delta index: small, mutable, fresh. Query both: $C=C_{\mathrm{base}}\cup C_{\mathrm{delta}}$. Periodically compact delta into base. This is one of the most reusable large-scale retrieval patterns.

**Index/model compatibility.** If item encoder changes from $g_{\phi_1}$ to $g_{\phi_2}$, then old index embeddings may no longer live in a compatible representation space. So release must couple: query encoder, candidate encoder, index version. A strong invariant is:

```math
\mathrm{EncoderVersion}_q \leftrightarrow \mathrm{EncoderVersion}_i \leftrightarrow \mathrm{IndexVersion}
```

Do not deploy them independently.

**Fresh candidates and cold start.** A new candidate has no engagement history. If retrieval relies entirely on collaborative behavior: it never gets exposed. Use content representation: text, image, metadata, creator/product attributes. Generate initial embedding immediately. Then refine as interactions accumulate. Unknown should not mean bad.

**Fresh user state.** User behavior can change much faster than candidate embeddings. Maintain: long-term representation plus: fast session state.

```math
q_u = \mathrm{Combine}(q_{\mathrm{long}},q_{\mathrm{session}},\mathrm{context})
```

A user watching several football videos can shift query embedding immediately without retraining global model. This is real-time personalization through state rather than model weights.

**Retrieval source budgets.** Suppose sources return: dense ANN: 4000. behavioral: 3000. graph: 2000. fresh/exploration: 1000. Total: 10K. After dedup maybe: 7000. These budgets can be dynamic. Cold user might receive more popularity/content candidates. Established user might receive more personalized ANN candidates. Retrieval itself can be context-aware.

**Eligibility should happen as early as possible.** Some candidates should never consume expensive ranking capacity: blocked content, unavailable product, restricted region, invalid ad, privacy-ineligible account. So architecture is not: retrieve everything → expensive rank → filter. Rather:

```math
\mathrm{Candidate} \rightarrow \mathrm{CheapEligibility} \rightarrow \mathrm{Ranking}
```

But some state is too expensive/fresh to check on all billions. Hence multi-tier filtering.

**Coarse versus exact eligibility.** For example in commerce: retrieval index may contain coarse: “available in Europe.” Then top candidates receive fresh: region-specific available-to-promise. At final stage: exact eligibility. Same idea for ads and permissions. You progressively spend more correctness/computation on fewer candidates.

**Pre-ranker.** After retrieval, suppose 7000 candidates. Heavy ranking all 7000 may still be too expensive. Use a cheap model: small MLP, GBDT, shallow interaction model. Reduce: $7000\rightarrow1000$. The objective is to preserve heavy-ranker winners. Measure: $\mathrm{Recall}@1000$ relative to heavy-ranker/top-outcome candidates.

**Pre-ranker training.** Possible: train directly on engagement/outcomes, distill heavy ranker, or combine. Teacher score: $s_T$. Student: $s_S$. Loss can include: $L_{\mathrm{distill}}=(s_S-s_T)^2$ or ranking loss. But don't let teacher become unquestioned ground truth. Production outcomes matter.

**Heavy ranker.** Now perhaps 1000 candidates. Use richer features: cross candidate-user interactions, sequence history, context, dynamic state. Could be: deep MLP, Transformer, mixture-of-experts, specialized ranker. The design question is not: “What is the fanciest model?” It is:

```math
\frac{\Delta \mathrm{Utility}} {\Delta \mathrm{Latency}+\Delta \mathrm{Compute}}
```

**Candidate-conditioned history attention.** A fixed user embedding compresses all preferences. Heavy ranker can instead ask: Which historical events matter for this candidate? For candidate i: $`h_{u,i} = \mathrm{Attention}(i,\mathrm{History}_u)`$. This improves relevance. But cost scales roughly $O(N_{\mathrm{candidates}}\times |\mathrm{History}|)$. Therefore reserve for late-stage ranking.

**Precompute candidate-side transformations.** Suppose $`h_i=g(\mathrm{candidateFeatures}_i)`$ does not depend on request. Precompute. Online score: $\mathrm{score}=f(h_i,h_u,\mathrm{context})$. This saves enormous repeated compute. At 1M QPS, even small per-candidate savings matter.

**Feature-bandwidth arithmetic.** Suppose heavy ranker scores: 1000 candidates. Each candidate requires: 1KB of features. Per request: 1MB. At 1M QPS: 1TB/s.
That is already enormous. And this ignores replication/protocol overhead. So naïve remote feature hydration is likely the bottleneck. The candidate representation must be: compressed, packed, cached, colocated or precomputed.

**Avoid per-feature RPCs.** A design like: for candidate: get(feature_1) get(feature_2)... is impossible. Use: bulk multi-get, packed feature records, candidate metadata attached during retrieval, local caches. At massive ranking scale:

**network fanout often dominates model FLOPs.**

This is a senior-level observation.

**Latency budget.** Assume 100ms backend p99. One possible budget: request/context: 8ms. retrieval: 25ms. candidate merge/filter: 7ms. pre-rank: 12ms. feature hydration: 15ms. heavy rank: 20ms. slate: 5ms. slack/network: 8ms. The actual split can differ. The important thing is to budget explicitly. Without stage SLOs, one subsystem consumes all latency.

**Run retrieval sources in parallel.** If retrieval sources take: 20ms, 15ms, 18ms, serial execution: 53ms. Parallel execution: approximately 20ms+merge overhead. Each source gets deadline. If optional source misses it: use partial candidates. Do not allow one non-critical retriever to block entire response.

**Deadline propagation.** Request has absolute deadline: D. Each stage knows remaining budget. If only: 10ms remain, heavy ranker may: score fewer candidates, use fallback model, skip optional source. Deadline-aware degradation is better than timing out while computing ideal ranking.

**Graceful degradation.** A strong system has several fallback levels. Normal: all retrieval + heavy ranker. Degraded: missing one candidate source. More degraded: pre-ranker as final ranker. Severe: cached popular/personalized candidates. The service should return something useful rather than: 500 timeout. But hard safety/privacy constraints must remain enforced.

**P99 quality matters too.** Latency fallback can change recommendation quality. You should monitor: quality under normal path and: quality under fallback path. A fallback returning 20 identical popular items may satisfy latency but damage user experience. Therefore fallback should preserve at least: relevance, diversity, eligibility.

**Final slate is not independent top-20 sorting.** The request asks for a list. The utility of item i depends on what else is shown. Need: diversity, fatigue, duplicates, category/creator balance, policy constraints. Thus:

**a ranking request is a slate decision, not 20 independent classifications.**

**Slate objective.** Conceptually:

```math
\max_{S:|S|=20} \sum_{i\in S}U_i - \lambda \mathrm{Redundancy}(S)
```

subject to constraints. Could use greedy MMR-like selection:

```math
\mathrm{Score}(i|S) = U_i - \lambda\max_{j\in S}\mathrm{Sim}(i,j)
```

This is usually much cheaper than globally solving combinatorial optimization exactly.

**Hard constraints versus soft penalties.** Hard: privacy, legal restriction, stock unavailable, blocked user, unsafe content. Soft: topic diversity, creator fatigue, novelty. Hard constraints should not be represented merely as a learned negative score. A million-dollar/high-engagement candidate should not override: $\mathrm{Eligible}=0$. 

**Training labels are policy-selected.** The previous ranker determined which items were shown. Only shown candidates generate observable user outcomes. Therefore training data is not IID. Every impression should log: candidate, position, retrieval source, score, model/index versions. For randomized traffic also: propensity. A strong phrase:

**Impression logging is part of the ML system, not analytics exhaust.**

**Unshown candidates are not negatives.** If item wasn't shown: we don't know whether the user would like it. Therefore: $\mathrm{unshown} \neq \mathrm{negative}$. Random negatives from billions of candidates are often too easy and can teach the wrong distribution. Retrieval training should use: exposed negatives, in-batch negatives, hard negatives with awareness of selection bias.

**Position bias.** Observed response:

```math
P(\mathrm{click}) = P(\mathrm{examine}|\mathrm{position}) P(\mathrm{click}|\mathrm{examined},\mathrm{item})
```

Top positions receive more interactions. If model learns directly from raw clicks: historical position becomes self-reinforcing. Mitigation includes: randomized swaps, position features, propensity correction, counterfactual estimators.

**Exploration.** Without exploration, new candidates and blind spots never receive evidence. Reserve a bounded exploration budget among eligible plausible candidates. You can use: uncertainty bonuses, Thompson-style sampling, randomized source quotas. But exploration must stay inside safety/quality constraints.

**Propensity logging.** If logging policy probability: $\mu(a|x)$ is known, offline policy evaluation can use:

```math
\mathrm{IPS} = \frac{1}{n} \sum_i \frac{\pi(a_i|x_i)} {\mu(a_i|x_i)} r_i
```

SNIPS normalizes weights. Doubly robust combines propensity and outcome model. But huge ranking/slate action spaces create high variance. Use OPE as screening, not guaranteed replacement for A/B tests.

**Feedback loops.** The core loop:

```math
\mathrm{Policy}_t \rightarrow \mathrm{Exposure}_t \rightarrow \mathrm{Engagement}_t \rightarrow \mathrm{TrainingData}_t \rightarrow \mathrm{Policy}_{t+1}
```

This can amplify: popularity, bias, spam, narrow interests. Monitoring must include: candidate-source concentration, exposure distribution, diversity, new-item coverage. Not only CTR.

**Real-time personalization.** A user action should often influence next request within seconds. But do not retrain the whole network. Maintain session state: $`s_t=f(s_{t-1},\mathrm{event}_t)`$. Then $q_t=\mathrm{Combine}(q_{\mathrm{long}},s_t)$. This affects retrieval and ranking. A key sentence: “Real-time personalization usually means updating user state in seconds, not retraining global model weights after every click.”

**Model training cadence.** Use several timescales: session state: seconds. popularity/trend features: seconds/minutes. embeddings/calibration: minutes/hours. heavy backbone: hours/days. This matches update frequency to blast radius. Global model affects everyone and should be changed more conservatively than one user's state.

**Point-in-time correctness.** Historical training row at time t must only contain state available then. Sequence input: $x_{1:t-1}$ not: $x_{1:T}$. Candidate popularity: as of t. User features: as of t. Future behavior can become a label but not a feature. Temporal leakage is one of the most common real ranking-system bugs.

**Training-serving parity.** Parity does not merely mean: same Python code. It means: same temporal semantics, same defaults, same feature version, same normalization. A feature can use identical code but be wrong if online uses 5-minute-old state while offline uses perfect future-complete data. So:

**offline-online parity includes time semantics.**

**Serving-state versioning.** A request should carry or log: model version, feature version, index version, retrieval configs. If behavior changes unexpectedly: you need to reconstruct exactly what served the user. Large ranking systems are multi-component releases. Not simply: model.pt.

**Release bundle.** Conceptually:

```math
R= ( \mathrm{RetrieverModels}, \mathrm{Indexes}, \mathrm{PreRanker}, \mathrm{Ranker}, \mathrm{FeatureSchema}, \mathrm{SlatePolicy} )
```

Compatibility constraints matter. A new embedding model with old ANN index can destroy quality even though both components are individually healthy. Release/rollback should operate on compatible bundles.

**Shadow deployment.** New stack runs on live requests without affecting output. Compare: latency, candidate overlap, score distributions, feature failures. Shadow detects integration issues. It does not reveal user response to changed ranking. For that: A/B test.

**Canary.** Small live traffic. Check: latency, errors, candidate counts, retrieval source shares, policy violations, score distribution. Then begin product experiment. Canary answers: “Is the system operationally safe?” A/B asks: “Is the new policy actually better?”

**A/B testing.** For many recommendation/search surfaces: user-level sticky randomization. But do not automatically assume independence. Shared resources can create interference: creators, inventory, budgets, social graph. The correct experiment unit depends on the system being ranked. This is where company context matters.

**How the answer changes for Meta.** If candidates are Feed/Reels content: emphasize: long-term user satisfaction, creator ecosystem, short-term session state, diversity, social graph, network interference. Candidate generation may combine: follow graph, collaborative ANN, fresh/trending. Labels strongly affected by exposure feedback.

**How the answer changes for Amazon.** If candidates are products: hard availability, price, seller quality, delivery. Product versus offer matters. Ranking feedback can deplete inventory. A/B tests can interfere through supply. Search may also require lexical exact match.

**How the answer changes for ads.** Now candidate score is not enough. Need: bid, predicted action probability, calibration, budget pacing, pricing, auction rules. The final decision is constrained marketplace allocation. The exact same ANN/ranker architecture can sit underneath a completely different policy layer.

**How the answer changes for fraud.** “Ranking candidates” might mean prioritizing risky events/actions. Now top-K utility isn't engagement. It's: expected loss reduction. False positives are expensive. And intervention changes future labels. The problem becomes cost-sensitive decisioning, not recommender ranking.

**How the answer changes for OpenAI model routing.** Candidates might be: models, reasoning budgets, tools. Corpus may be only dozens/hundreds, so retrieval scale vanishes. Dominant constraints become: latency, cost, capacity, expected success. Score:

```math
E[\mathrm{Utility}] - \lambda \mathrm{Cost} - \mu \mathrm{Latency}
```

Now the “billions of candidates” assumption itself would be challenged. A strong candidate notices that.

**How the answer changes for Anthropic agent actions.** Candidates may be tool actions/plans. Hard authorization dominates. A learned ranker may propose: $`a^*`$. But execution must satisfy:

```math
\mathrm{Authorize}(\mathrm{principal},a,\mathrm{state})=\mathrm{ALLOW}
```

No utility score can bypass deterministic security. Again, same generic ranking pattern is insufficient without domain constraints.

**Capacity arithmetic for the pre-ranker.** Suppose 1M QPS and 7000 retrieved candidates. That's: 7B pre-ranker candidate scores/s. If pre-ranker costs: 10K FLOP/candidate, that's: $7\times10^{13}$ FLOP/s. Huge. This tells us even “cheap” rankers must be heavily vectorized, batched, quantized, or candidate counts lower. Capacity arithmetic should influence stage sizes.

**Heavy-ranker arithmetic.** Suppose: 1000 candidates/request. At: 1M QPS: 1B heavy candidate scores/s. If each costs: 1M FLOP: $10^{15}$
FLOP/s. That is an enormous serving fleet. Maybe heavy-rank only: 200. Or use better pre-ranking. This is why small architecture decisions can save millions in infrastructure cost.

**Dynamic compute budgets.** Not every request needs identical candidate depth. For highly predictable request: retrieve: 3K and heavy-rank: 100. For uncertain user/query: retrieve: 10K and rank: 500. Could estimate uncertainty. Then allocate compute adaptively. This creates better quality-cost frontier. But only add after baseline works; complexity must earn itself.

**Resource-aware ranking.** During serving overload: reduce: ANN probes, candidate count, ranker complexity. Quality may degrade gracefully. This is preferable to indiscriminate timeout. A production system optimizes:

```math
\text{goodput} = \text{useful successful responses per unit time}
```

under latency SLO. Not maximum theoretical model quality.

**Caching strategy.** Do not primarily cache final personalized ranking. Instead cache reusable pieces: candidate embeddings, query-independent transforms, popular candidate pools, graph neighbors, candidate features. Final ranking remains request-specific. For head queries or low-personalization surfaces, candidate caches can save enormous retrieval compute.

**Cache staleness.** A 99% cache-hit rate can still be bad if state is stale. Monitor: cache hit and: age. For rapidly changing candidates, stale availability/safety state is dangerous. Cache TTL should follow semantics. Hard deny state may require push invalidation.

**Observability funnel.** Track candidate counts through: eligible corpus → retrieval source → merge → pre-rank → heavy rank → slate → impression → response. If quality drops: this funnel localizes the stage. For each stage also log: latency, version, score distribution. This is much more useful than one end-to-end CTR graph.

**Failure scenario 1: fresh candidates vanish.** Likely: delta index broken, embedding-generation lag, fresh source timeout. Check candidate age distribution and retrieval-source shares. Do not start retraining ranker.

**Failure scenario 2: quality collapses after encoder deployment.** Possible: query encoder/index mismatch, embedding normalization bug, ANN recall regression. Compare exact versus approximate retrieval. Check release manifest.

**Failure scenario 3: p99 latency spikes, median stable.** Likely: straggling index shard, remote feature-store tail, hot partition. Inspect per-shard tail. Average fleet CPU may look fine.

**Failure scenario 4: GPU utilization low but latency high.** Likely ranker waiting on: features, CPU preprocessing, network. GPU underutilization can mean starvation, not excess hardware. Profile pipeline stages.

**Failure scenario 5: engagement rises, satisfaction falls.** Objective mismatch. Ranker overoptimized immediate proxy. Inspect: negative feedback, retention, diversity, long-term outcomes. Do not assume model architecture is wrong. The target may be wrong.

**Failure scenario 6: one candidate source dominates.** Maybe source-score scales changed. Maybe retrieval model became overconfident. Monitor source shares and calibrated utility. A diverse retrieval portfolio is useless if downstream ranker systematically suppresses every source except one.

**Failure scenario 7: new candidates never get exposure.** Cold-start loop. Behavioral history dominates. Use content retrieval + exploration. Track exposure by item age.

**Failure scenario 8: candidate counts suddenly double.** A retrieval/eligibility change can multiply: feature QPS, ranker FLOPs, latency. This is why every release needs capacity replay. A “small retrieval tweak” can be a huge serving change.

**Failure scenario 9: offline NDCG rises, online performance falls.** Potential: position bias, training-serving skew, objective mismatch, candidate distribution mismatch, diversity loss. Offline ranking metric is not causal evidence. A/B remains essential.

**Failure scenario 10: all regions healthy except one.** Possible: regional index version, feature replication, traffic mix, language model calibration. Global aggregate hides. Slice everything geographically and by language/device.

**Failure scenario 11: score distribution unchanged but outcomes drop.** Maybe environment changed: inventory, content supply, user mix. Or model is being evaluated on changed downstream slate. Stable scores do not guarantee stable utility. Need environment and label monitoring.

**Failure scenario 12: model wins at 1% rollout, loses at 50%.** Likely: interference, capacity saturation, marketplace response, feedback-loop effects. Treatment effect can depend on scale. This is especially important for Amazon/Meta marketplace systems.

**“Why not rank all candidates?”.** Because compute is O(N) per request and N is billions. Multi-stage retrieval gives sublinear approximate search and concentrates expensive compute on plausible candidates.

**“Why not one gigantic model?”.** Because retrieval requires indexability. A giant cross-attention model cannot cheaply score billions. Different stages have different compute budgets. The optimal architecture is heterogeneous.

**“Why not only ANN?”.** ANN optimizes similarity in one embedding space. It can miss: exact constraints, graph relationships, fresh candidates, policy state. Use multi-source retrieval.

**“Why not only collaborative filtering?”.** Fails cold-start candidates/users and can amplify historical popularity. Content and context provide generalization.

**“Why not cache final rankings?”.** Because user/session state and candidate availability change quickly. Cache intermediate reusable representations instead. Final ranking often needs fresh state.

**“Why not train after every click?”.** Global parameter updates are too costly, noisy and unstable. Update session state immediately. Update model parameters at a cadence matched to blast radius.

**“Why not treat unshown candidates as negative?”.** Because they were never observed. The previous policy censored them. This introduces selection bias and self-reinforcement.

**“Why not optimize CTR?”.** CTR is a proxy. It may favor clickbait or low-value behavior. Optimize downstream utility appropriate to the product. At Amazon: purchase/returns. At Meta: long-term satisfaction. At ads: advertiser + user + platform value.

**“Why not use the same experiment design everywhere?”.** Because social graphs, creators, advertiser budgets, inventory, and compute capacity can couple treatment and control. Randomization unit must match interference structure.

**The 45-minute interview pacing.** A strong time allocation would be approximately: first 5 minutes: clarify candidate/objective/hard constraints. Next 5: scale arithmetic and architecture. Next 10: retrieval/index design. Next 10: ranking/features/training. Next 5: serving/latency/failover. Next 5: feedback/evaluation/experimentation. Final 5: failure drills and trade-offs. Do not spend 25 minutes discussing model architecture before establishing the serving system.

**What the interviewer may interrupt with.** “Your ANN index is too stale. Fix it.” Answer: base + delta index, incremental embeddings, versioned compaction, fresh candidate source. “Your p99 is 180 ms.” Look at: fanout, feature RPCs, candidate count, heavy-ranker batch delay. Then reduce optional source depth, use deadline-aware fallback, and parallelize. “CTR is up 5%, but retention is down.” Objective misalignment. Reweight long-term utility and investigate content concentration/negative feedback. “New items are never selected.” Cold-start + feedback loop. Introduce content embeddings and bounded exploration. “You deployed encoder v2 and quality collapsed.” Suspect index/encoder incompatibility first. “How do you evaluate a candidate ranker offline?” Retrieval Recall@K, ranking NDCG/log loss/calibration, OPE with caveats, then A/B. “What if one source service fails?” Deadline-based partial response and fallback; hard constraints must remain. “How do you prevent one team/model release from overloading shared serving?” Capacity replay, quotas, resource admission, staged canary.

**Cross-company pressure points.** At Meta, the interviewer may push: “What if creator supply changes because of your ranking?” Talk about ecosystem feedback and interference. At Amazon: “What if your ranking depletes inventory?” Talk about shared-resource feedback and fulfillment-aware experiments. At OpenAI: “What if the best model is overloaded?” Talk about constrained contextual routing and resource shadow prices. At Anthropic: “What if the highest-ranked action is unsafe?” Authorization and deterministic policy must dominate learned score. At DeepMind: “What if the retrieval/ranking model itself needs huge distributed training?” Move into sparse/dense distributed training, eval infrastructure, and experiment reproducibility.

**Strong general principle.** Across all of these:

**The learned model estimates value; the system decides under constraints.**

The system may need to enforce: latency, budget, security, inventory, diversity, capacity, safety. A neural ranking score is not the system.

**Senior-level architecture summary.** A senior candidate would say: “I would first classify the decision problem because the same retrieval/ranking skeleton can represent recommendation, search, ads, routing, or risk while their utility and hard constraints differ. Under a billions-candidate and 100 ms SLA, exhaustive scoring is impossible, so I would use multi-source retrieval to reduce the corpus to thousands, a cheap pre-ranker to reduce further, a rich request-conditioned ranker for hundreds, and a final constrained slate optimizer.” Then: “Dense two-tower ANN is one retrieval source, not the entire system. I would pair it with structural or lexical sources where appropriate, and use base-plus-delta indexes so fresh candidates become visible without full index rebuild. The query encoder, candidate encoder and ANN index are versioned as one compatible artifact.” Then: “The serving design is dominated by candidate count, feature bandwidth and tail latency. I would batch and pack candidate features, precompute request-independent transforms, parallelize retrievers under deadlines, and explicitly budget the 100 ms SLO. If capacity degrades, I would reduce candidate depth or fall back to a cheaper ranker rather than timing out.” Then: “Training data is policy-selected: unshown candidates are unlabeled, positions bias observed engagement, and the system creates its own future dataset. Every impression therefore carries source, position and release provenance; controlled exploration supports new candidates and counterfactual learning. Real-time personalization updates session state within seconds rather than globally retraining weights after every event.” Finally: “I would evaluate retrieval recall, ranking calibration and offline ranking quality, but major releases require online randomized evidence because the policy changes exposure. The experiment design depends on interference—social graph, creator supply, inventory or advertiser budgets may invalidate naïve user-level A/B. The production unit is a release bundle of retrieval models, indexes, features, ranker and slate policy so shadowing, canarying and rollback are consistent.”

That is a strong 5-minute answer even before the interviewer pushes deeper.

**What separates a senior answer.** A medium answer says: “Use a two-tower model with FAISS, then a Transformer reranker.” A senior answer first determines whether the system is actually search, recommendation, ads, risk, or constrained routing; performs capacity arithmetic before choosing stage sizes; distinguishes retrieval recall from ranking utility; recognizes that feature bandwidth and fanout can dominate model FLOPs; treats model/index compatibility and delta freshness as release concerns; understands that observed labels are generated by the previous policy; updates fast-changing state rather than blindly retraining weights; treats the final output as a constrained slate; and adapts the experiment design to interference in the underlying domain. That is the level you want to reach for ambiguous top-tier system-design interviews.

### Expert check: Mock 1 (ranking billions of candidates under 100 ms)

**Memory and tail budgets in numbers.** The mock computes 2.56 TB of raw FP16 vectors for 5 billion candidates. Product quantization to 64 bytes per vector brings this to 0.32 TB, and 32 bytes to 0.16 TB, small enough to replicate for throughput; an exact re-ranking of the top few hundred by full vectors recovers most of the recall lost to compression (Chapter 82, "How deep to re-rank"). If retrieval fans out to 100 shards and the end-to-end tail target is 1%, each shard may exceed its budget with probability 0.0001, so its budget applies at its 99.99th percentile. That is why the mock routes queries to a subset of shards and hedges, rather than tightening every shard (Chapter 69). The pre-ranker cut is sized in the expert check of Chapter 137's Mock 1.

**Rubric: what fails the bar.** A candidate fails who scores the corpus, budgets latency by averages, fans out to every shard without routing or hedging, or measures retrieval by its own recall without asking whether the final ranker's choices survive. A candidate passes who states the impossibility arithmetic, sizes each stage's cost and tail, compresses the index with a re-ranking step, and keeps hard constraints out of learned scores.

## Mock 2 — “Quality Dropped 15%, p99 Doubled, GPU Utilization Fell from 70% to 35%. No Code Was Deployed. Diagnose It.”

> **Interview prompt.** Your ML system was healthy yesterday. Today quality is down 15%, p99 latency doubled, and GPU utilization fell from 70% to 35%. No code was deployed. Diagnose it.

> **What this mock combines.** This mock asks you to be an incident-style system-design interview where the challenge is to separate data, feature, index, serving, distributed systems, traffic, and model failures without changing random components blindly.

Assume the interviewer says: “Yesterday the ML system was healthy. Today online quality is down 15%, p99 latency doubled, and GPU utilization fell from 70% to 35%. No application or model code was deployed. What do you do?” This is a very strong interview question because several symptoms are correlated: $\mathrm{Quality}\downarrow$ $\mathrm{Latency}\uparrow$ $\mathrm{GPUUtilization}\downarrow$ and the tempting reaction is: “The GPU fleet is broken.” That is not justified. Low GPU utilization combined with high latency very often means:

**the GPU is waiting for something upstream**

rather than:

**the GPU is the bottleneck.**

The correct approach is systematic localization.

**Start with containment, not random fixes.** I would answer: “I would first establish impact and stop further amplification. Then I would compare the request path stage by stage against the last known-good period, correlate the quality and latency regressions, and determine whether the root cause is upstream data/features, candidate generation, resource contention, traffic distribution, or inference itself.” The incident loop is:

**Detect → Contain → Compare → Localize → Reproduce → Fix → Verify**

Do not immediately: restart GPUs, increase replicas, rollback unchanged code. Those actions can erase evidence.

**First question: what exactly does “quality down 15%” mean?** I need to know whether quality is: CTR, purchase rate, NDCG proxy, task success, human satisfaction, fraud recall, LLM correctness. Also determine whether it dropped: globally, in one region, one device class, one model version, one candidate source, one traffic segment. If quality only drops in one slice, diagnosis changes dramatically.

**Establish incident timeline.** Find first moment where metrics diverged. Suppose: 02:12 — feature freshness starts degrading. 02:17 — candidate counts decline. 02:20 — GPU utilization drops. 02:22 — p99 latency rises. 02:30 — quality metric begins degrading. That ordering strongly suggests: upstream data/feature issue rather than GPU fault. Temporal ordering is evidence.

**Correlation does not imply common root cause.** There may be: one failure causing all symptoms or: two simultaneous failures. For example: feature-store outage increases latency while: catalog data issue reduces quality. Do not force a single narrative prematurely. But because all three began together, first search for shared dependencies.

**Build the request critical path.** Write down:

```text
Request
   |
   v
Routing / Admission
   |
   v
Candidate Retrieval
   |
   v
Feature Hydration
   |
   v
CPU Preprocessing
   |
   v
GPU Inference
   |
   v
Postprocessing / Slate
   |
   v
Response
```

Then compare yesterday versus today at each stage: latency, queue depth, throughput, error/fallback rate, payload size, candidate counts. This usually localizes quickly.

**The key relationship: high latency + low GPU utilization.** Suppose GPU inference itself is healthy: kernel duration unchanged, batch compute unchanged. Yet GPU utilization falls. That implies fewer ready batches reach the GPU. Possible causes: feature fetch is slower, CPU preprocessing slower, input queues starved, network degradation, retrieval slower, batch scheduler malfunction, traffic routed incorrectly. This is a classic starvation pattern.

**Distinguish starvation from GPU slowdown.** Measure: GPU queue depth. If $`\mathrm{QueueDepth}_{\mathrm{GPU}}\approx0`$ while utilization low: GPU is starved. If queue depth high but GPU utilization low: possible GPU/runtime issue. Also inspect: kernel execution time, memory bandwidth, host-to-device transfer, CUDA errors, clock throttling. This immediately splits the investigation.

**Compare stage latency decomposition.** Suppose yesterday: retrieval: 20 ms. features: 15 ms. CPU preprocessing: 5 ms. GPU: 20 ms. postprocess: 5 ms. Today: retrieval: 20 ms. features: 70 ms. CPU: 7 ms. GPU: 20 ms. Then root cause is not GPU despite lower utilization. GPU waits for feature batches. This is exactly why end-to-end latency must be decomposed.

**Candidate count changes can explain both quality and utilization.** Suppose candidate retrieval suddenly returns: 500 candidates instead of: 5000. Effects: less GPU work → utilization falls. quality drops → retrieval recall degraded. Latency could still rise if retrieval service itself is timing out before returning partial results. This is a very plausible single-root-cause pattern. Therefore inspect: CandidateCountBySource. 

**Candidate-source health.** Track: ANN candidates, lexical candidates, graph candidates, fresh candidates, fallback candidates. If one major source disappears: quality falls. The remaining pipeline may also underfill batches, reducing GPU utilization. Meanwhile retrieval waits for the failed source until timeout: p99 increases. This elegantly explains all three symptoms.

**Example: ANN service degradation.** Suppose ANN shard group becomes unhealthy. Requests wait: 50 ms extra. Eventually return fewer candidates. Heavy ranker receives fewer rows. Result: $\mathrm{Latency}\uparrow$ $\mathrm{GPUUtilization}\downarrow$ $\mathrm{Quality}\downarrow$. No model code deployment required. Maybe an index compaction, shard loss, or data refresh caused it. This would be one of my first hypotheses.

**Check index and data versions even if “no code deployed”.** “No code deployed” does not mean: “nothing changed.” Potential changes include: new ANN index, new catalog snapshot, feature backfill, schema update, traffic routing, autoscaler configuration, certificate rotation, network route, data-source behavior, model artifact refresh, embedding refresh. The first operational principle is:

**deployment history includes data and configuration, not only code.**

**Compare release manifests.** Compare yesterday's and today's: model hash, index version, feature schema, calibrator, retrieval configuration, runtime image, routing policy. Even if application deployment dashboard shows nothing: a background index rebuild may have changed production state. The behavior-producing artifact is a bundle.

**Feature-store hypothesis.** Suppose feature service p99 increased. Consequences: requests wait before inference. GPU starves. Some requests hit deadline and use default/missing features. Those defaults degrade model quality. This also explains all symptoms. So inspect: feature read latency, missingness, freshness, fallback/default rates.

**Missing features can reduce quality without errors.** A dangerous case: feature fetch fails. Client silently substitutes: 0. Service returns 200 OK. Infrastructure dashboards look healthy. But model receives corrupted distribution. Therefore monitor: $\mathrm{MissingRate}(F_j)$ and $\mathrm{Distribution}(F_j)$. Not only RPC failures.

**Feature age.** A feature can be present but stale. For example: user-session state last updated 30 minutes ago. Ranking quality drops. If reads become slower due to cache misses, latency also rises. Track:

```math
\mathrm{FeatureAge} = t_{\mathrm{request}}-t_{\mathrm{featureUpdate}}
```

Freshness is part of correctness.

**Cache failure hypothesis.** Suppose distributed feature cache hit rate drops from: 95% to: 20%. Then: backend reads explode. Latency increases. GPU waits. Backend may serve stale/default values under timeout. Quality falls. No application code changed. Possible causes: cache eviction storm, TTL misconfiguration, capacity loss, cold restart. Check: cache hit rate, eviction rate, memory pressure, backend amplification.

**Cache stampede.** If a widely used cache expires simultaneously: millions of requests hit origin. Origin latency spikes. Feature hydration slows. GPU starves. Quality may degrade if origin deadlines trigger defaults. Mitigation: jitter TTLs, request coalescing, stale-while-revalidate. This is a strong distributed-systems diagnosis.

**Traffic distribution shift.** Maybe system is healthy but traffic changed. Examples: major event, new country traffic, bot surge, large customer query pattern. If requests become: longer, broader, higher candidate fanout, more cold-cache, the same fleet can show worse latency. Quality may fall because model is out-of-distribution. GPU utilization could paradoxically fall if upstream stages become bottlenecks. Compare input distributions.

**Measure request-shape changes.** Inspect: query length, user history length, candidate counts, region mix, device mix, category mix, request type. If traffic moved toward expensive broad queries: retrieval fanout may rise. If toward cold/new users: quality may decline. No internal code change needed.

**Query mix example.** Yesterday: 70% head queries, cache-friendly. Today after a major event: 70% long-tail queries. Consequences: query cache hit drops, ANN/lexical retrieval more expensive, feature diversity increases, model faces more OOD inputs. This can increase latency and lower quality. GPU may be starved behind more expensive retrieval.

**Network degradation.** A network problem between: rankers and: feature servers can produce high latency with low GPU utilization. Inspect: packet loss, retransmits, cross-zone traffic, NIC saturation, connection errors. No code change. If requests eventually succeed but late: service-level error rate may stay low. p99 tells the story.

**Cross-zone rerouting.** Suppose a topology event moved feature traffic from local zone to remote zone. Latency increases by tens of milliseconds. Bandwidth bottleneck appears. GPU starves. Potential quality loss arises from deadline-induced fallback. Check: request locality, zone routing, cross-region traffic. Topology awareness matters.

**DNS/service-discovery issue.** A subset of clients may route to unhealthy or distant backend replicas. Median can remain acceptable while p99 doubles. Inspect backend distribution. One slow endpoint can dominate tail. This is a reason to inspect per-shard/per-host latency, not fleet average.

**Hot partition.** Maybe one key/shard became hot due viral item/user. Shard latency rises. Requests touching it wait. If significant traffic fraction hits that shard: p99 rises. Feature/retrieval starvation lowers GPU utilization. Quality can fall if partial candidate/fallback path triggers. Look for skew:

```math
\mathrm{QPS}_{\mathrm{maxShard}}\gg \mathrm{QPS}_{\mathrm{medianShard}}
```

**ANN hot shard.** If semantic partitioning sends a new popular query cluster to one shard: that ANN shard saturates. Others idle. Global CPU/GPU metrics may look moderate. Per-shard queue depth reveals issue. Possible fixes: replicate hot partition, split shard, adaptive routing.

**CPU preprocessing bottleneck.** Before GPU, perhaps tokenization, tensorization, feature transforms run on CPU. If CPU workers become saturated: GPU starves. Latency rises. Quality could drop if preprocessing falls back/truncates inputs. Inspect: CPU queue, thread pools, GC, serialization. This is especially important for LLM or sequence rankers.

**Garbage collection.** A runtime configuration or traffic-shape change can increase allocation pressure. GC pauses raise p99. GPU waits. Potential deadline fallbacks reduce quality. No explicit deployment may have happened if payload distribution changed. Look at: GC pause, heap, allocation rates.

**Host-to-device copy.** GPU compute kernels may be healthy but H2D transfer slower. Causes: pinned-memory exhaustion, NUMA mismatch, PCIe issue. GPU utilization falls. Latency rises. Quality usually shouldn't drop directly, unless timeouts cause fallback. This is less likely if quality and latency started simultaneously, but still possible.

**GPU clock throttling.** If GPUs thermal/power throttled: utilization may appear low or misleading. Kernel durations increase. Here inference stage itself gets slower. Check: GPU clocks, temperature, ECC, power, kernel time. If GPU queue remains high and kernel latency doubled: now GPU hypothesis becomes stronger.

**GPU memory fragmentation.** Allocator fragmentation can cause: more allocations, synchronization, OOM retries. But again, quality would only fall via fallback/timeouts. Check: allocated vs reserved memory, OOM logs, kernel stalls. Do not jump here before pipeline decomposition.

**Batch scheduler issue.** GPU utilization often depends on batching. Suppose dynamic batcher stopped combining requests. Average batch: 64 → 8. GPU efficiency collapses. Per-item inference slower. p99 may rise. Quality should normally remain same unless deadlines/fallbacks alter model path. Check: batch size distribution, batch wait time, scheduler queue.

**Why quality can fall due batching incident.** Suppose service responds to overload by invoking smaller fallback ranker whenever queue deadline is near. Batch scheduler failure makes more requests hit fallback. Then: GPU utilization low, latency high, quality low. So inspect: FallbackRate. This is often the bridge between systems failure and product-quality regression.

**Fallback rate should be a top-level metric.** Every degradation path should emit reason: retrieval timeout, feature timeout, ranker deadline, model unavailable. Monitor: $P(\mathrm{Fallback} | \mathrm{reason})$. If quality dropped 15%, a large fallback increase is an obvious suspect. Without reason-coded fallback, diagnosis is much harder.

**Data ingestion lag.** Suppose streaming events lag by: 30 minutes. Real-time personalization becomes stale. Quality drops. If serving still waits synchronously on state that is under pressure: latency can increase. GPU utilization may decrease from fewer/less-ready candidate batches. Inspect: consumer lag, watermarks, event rates.

**Training data issue is less likely for same-day incident if model unchanged.** If no model was retrained or redeployed: training pipeline is unlikely immediate cause. But online features/data remain likely. This is another useful prioritization principle. Don't investigate optimizer behavior first if production weights are unchanged.

**Label metric lag can mislead quality diagnosis.** Suppose “quality down 15%” is a delayed business metric. Maybe current serving incident began yesterday. Correlate quality metric by event time, not reporting time. If purchase labels arrive hours later: today's dashboard drop may reflect yesterday's traffic. Always align timestamps correctly.

**Instrumentation bug possibility.** Could quality appear lower due: logging loss, event pipeline delay, metric definition issue. Before assuming user experience degraded, compare independent indicators. Example: CTR dashboard down 15%, but raw clicks and impressions disagree with client-side counters. A telemetry failure can masquerade as quality regression.

**But latency and GPU changes suggest a real serving issue.** Since we also have: p99 latency doubled and: GPU utilization halved, a pure quality-metric logging bug is unlikely to explain everything. Still, quality metric validity should be checked. The incident may contain both real serving and monitoring changes.

**Compare control groups / regions.** If there is: another region, another model pool, another traffic slice not affected, compare them. Suppose EU healthy, US bad. Then global model is unlikely. Focus on regional infrastructure/data. Differential diagnosis is much faster than inspecting everything.

**Compare model replicas.** If half fleet healthy: host/routing issue. If all replicas degrade identically: upstream shared dependency or traffic shift. If one availability zone bad: network/storage. Scope narrows root cause.

**First containment options.** Depending severity: route traffic to healthy region/pool, disable failing retrieval source if optional, force known-good feature cache, reduce candidate count, switch to stable fallback, roll back index/config. But containment should preserve evidence and hard correctness constraints. The goal is: restore SLO safely.

**If candidate source is timing out.** Suppose ANN source contributes 40% quality but now waits 80 ms. Immediate containment may be: lower its deadline to 20 ms and return partial candidates. Latency improves. Quality may remain degraded but service recovers. Then repair source. This is better than timing out entire request.

**If feature service is slow.** Possible containment: serve last-known cached features, reduce optional feature set, use fallback model designed for reduced feature schema. Do not blindly default critical features to zero. Fallback should be explicitly trained/tested for missing data.

**If batcher is broken.** Can restart batch scheduler or route to known-good serving pool. But first capture: queue metrics, batch distribution, logs. A blind fleet restart may temporarily cure symptom and destroy root-cause evidence.

**If traffic shift is root cause.** Options: autoscale upstream bottleneck, route hot workload differently, reduce retrieval depth, activate overload policy. Long-term: make capacity model account for request shape, not just QPS. Because: QPS alone often underestimates load.

**Workload-aware capacity.** For ranking:

```math
\mathrm{Load} \propto \mathrm{QPS}\times \mathrm{CandidatesPerRequest}
```

For search: $\mathrm{QPS}\times \mathrm{ShardFanout}$. For LLM: tokens/s. For graph: neighbors sampled/s. If autoscaler uses only request count, traffic-shape changes can overload the system without QPS increasing.

**Quality degradation can originate at retrieval.** One of the most common mistakes is inspecting only final model. Measure: retrieval Recall@K on sentinel/query set. Candidate-source coverage. Candidate age. Eligible count. If retrieval quality collapsed, reranking model can be perfectly healthy. This is especially important because lower candidate count also fits the GPU-utilization symptom.

**Quality degradation can originate from features.** Replay a set of known requests using: today's features and: yesterday's features against same model. If prediction/ranking changes substantially: feature issue. This is a powerful controlled experiment. Hold model and candidate set fixed. Vary one dependency at a time.

**Quality degradation can originate from index.** Similarly: same query encoder, same ranker, compare: Index_yesterday versus: Index_today. If candidate quality returns with old index: root cause localized. This is why immutable versioned artifacts are essential.

**Quality degradation can originate from serving fallback.** Replay requests through: full healthy path versus: current production degraded path. If model predictions themselves are fine but fallback changes final output: operational failure, not model failure. This distinction matters for remediation.

**2×2 isolation experiments.** A powerful debugging pattern: old feature snapshot / new feature snapshot crossed with: old index / new index. For example:

|  | $`\mathrm{Index}_{\mathrm{old}}`$ | $`\mathrm{Index}_{\mathrm{new}}`$ |
|---|---|---|
| $`\mathrm{Features}_{\mathrm{old}}`$ | A | B |
| $`\mathrm{Features}_{\mathrm{new}}`$ | C | D |

Evaluate quality offline. This isolates which changed component causes regression. Same approach works for: model/runtime, router/model, policy/model.

**Check upstream producer changes.** Even if your service had no deployment: another team may have changed: event schema, catalog feed, feature computation, index builder. Shared ML systems are dependency graphs. Incident investigation should query: “What dependencies changed?” not: “Did my repository deploy?”

**Configuration drift.** Potential: feature TTL changed, ANN probe count changed, service timeout changed, batch max size changed, autoscaler threshold changed. Configuration is production code in practical terms. It must be versioned and audited. “Nothing deployed” often means “nothing in the main binary deployed.”

**Secret/certificate rotation.** Can cause repeated connection setup or auth failures. Feature/backend calls become slower. Retries increase. GPU starves. Check: TLS handshake rates, connection reuse, auth failures. This is a good infrastructure edge case.

**Retry storms.** Suppose downstream service starts returning 1% timeouts. Clients retry aggressively. Load multiplies. Service gets slower. More retries. Positive feedback:

```math
\mathrm{Failures} \rightarrow \mathrm{Retries} \rightarrow \mathrm{Load} \rightarrow \mathrm{MoreFailures}
```

Latency explodes. GPU may starve waiting for dependencies. Use: bounded retries, exponential backoff, retry budgets, circuit breakers.

**Hedging can also amplify overload.** Hedged requests help tail latency under light failures. Under overload they can double traffic and worsen collapse. Check whether hedging rate increased. A well-designed system limits hedging according to current capacity.

**Queueing interpretation.** As utilization approaches capacity: latency grows nonlinearly. A small increase in upstream load can cause huge p99 jump. Even if average CPU is only 70%, one bottleneck shard/thread pool may be near saturation. Look at: queue depth, service time, arrival rate per component. Not just utilization averages.

**Little's Law intuition.** $L=\lambda W$. If request arrival rate unchanged but waiting time doubles: number of in-flight requests grows. Queue-depth growth can identify where waiting accumulates. A queue building before feature service points upstream of GPU. Queue telemetry is invaluable.

**Saturation versus starvation signatures.** Starvation: GPU queue empty. GPU utilization low. Upstream queue high. Saturation: GPU queue high. GPU utilization high. GPU latency increases. The provided symptom: GPU utilization fell from 70% to 35% makes starvation more plausible. This should guide investigation priority.

**Candidate batching starvation.** Suppose batching waits until enough candidate tensors ready. Feature fetch slows. Batches arrive irregularly. GPU runs short bursts then idles. Observe: inter-arrival time between batches. This is a direct starvation metric.

**Data-loader starvation analogy.** Same phenomenon in training: GPU utilization low because data loader too slow. Serving equivalent: feature/retrieval pipeline starves inference. This connection is useful in interviews.

**Check memory pressure on CPU hosts.** Swapping or page-cache eviction can increase preprocessing latency. GPU remains idle. Quality might decline only if deadlines/fallbacks increase. Inspect: RSS, swap, major page faults. Again, host-level health can affect accelerator utilization.

**Storage degradation.** If candidate/index files served from local SSD and cache misses force network/object-store reads: latency rises sharply. Could follow node replacement or cache loss. Check: local disk hit rate, IO latency, object-store calls. No model code change.

**ANN index compaction incident.** Background compaction may consume CPU/IO and evict caches. Search latency rises. Partial indexes or stale delta may reduce recall. This can directly explain: quality ↓ latency ↑ GPU utilization ↓. Background maintenance tasks must be considered.

**Feature backfill incident.** A large offline backfill may saturate shared storage/network. Online feature reads slow. GPU starves. Quality degrades via stale/default features. This is exactly why offline/online resource isolation matters. Check concurrent bulk jobs.

**Autoscaler scale-down bug.** Maybe traffic fell overnight. Autoscaler removed too many upstream replicas. Morning traffic returns faster than scale-up. Queues form. GPU may remain underutilized if upstream serving bottlenecked. Quality drops if fallbacks. Check: desired vs actual replicas, scale-up latency, warm-up.

**Cold caches after autoscaling.** New instances: empty caches. Origin load increases. Latency spikes. If many replicas replaced simultaneously: cache hit collapses globally. This can cause transient quality/latency issues without application code changes. Use gradual replacement and warm caches.

**Model server autoscaling can lower GPU utilization while latency rises.** Counterintuitive example: too many tiny replicas create small batches. Overall GPU utilization per replica drops. Batch efficiency falls. Latency may increase due poor batching or routing. Autoscaling based only on CPU/QPS can hurt GPU services. Need: batch-aware goodput metrics.

**Quality effect through model-routing changes.** Suppose load balancer begins routing more traffic to cheaper fallback model due perceived capacity pressure. Quality falls. GPU utilization on high-quality pool also falls. Latency may still rise from router retries or overloaded fallback. Check model-selection distribution. This is especially relevant to OpenAI-style routing.

**Region failover.** If another region failed, traffic may have shifted. Your region now receives: more QPS, different user mix, more cross-region feature calls. Even if total service dashboards show normal QPS, local fleet may be overloaded. Check failover events.

**Client retry changes.** A mobile/browser client update could increase duplicate requests. Even if server code unchanged. Traffic volume and request shape change. Quality metric denominator may also change. Always inspect client-version distribution.

**Bot or abuse traffic.** Automated traffic can: inflate QPS, hit unusual candidate spaces, reduce cache efficiency, pollute quality metrics. Filter legitimate-user metrics. Check bot/risk signals. If quality drop only exists including bots, product quality may be unaffected.

**Quality metric contamination.** Suppose bot traffic has zero engagement and now represents 20% of requests. CTR falls. Infrastructure load rises. GPU utilization can fall if bot queries are expensive upstream. This single cause explains all symptoms. Traffic-quality analysis should be early.

**Search-specific diagnosis.** For Amazon/search-like system, inspect: query distribution, zero-result rate, lexical shard latency, ANN recall, availability filtering, price/inventory freshness. If inventory service became slow: search waits, products get filtered incorrectly, quality/purchase drops, ranker GPU starves.

**Recommendation-specific diagnosis.** For Meta-like recommender, inspect: real-time event lag, user-state freshness, candidate-source distribution, ANN/index freshness, creator/content availability. If session-state stream is 20 minutes behind: quality falls. If state fetch is also slow: latency rises and GPUs starve.

**Ads-specific diagnosis.** Inspect: eligibility candidate counts, pacing service latency, budget state, calibrator, inventory/seller state. If pacing or budget service is slow: auction waits. GPU prediction fleet can be underutilized because fewer auctions reach scoring stage. Quality/revenue drops.

**Fraud-specific diagnosis.** GPU underutilization may be irrelevant if main path uses CPU model. But if deep escalation service involved, a slow feature/graph service can increase decision latency while model compute drops. Also distinguish: true fraud-quality decline from: label reporting delay. Risk incident response must avoid loosening controls blindly.

**LLM inference diagnosis.** For OpenAI/Anthropic-like service: GPU utilization down + latency up could mean: prefill/decode scheduling issue, KV allocation stalls, CPU tokenization, safety filter/tool gateway bottleneck, router queueing, batch fragmentation. Inspect: TTFT, TPOT, batch size, KV occupancy, queue wait, prefill/decode utilization. Different stage metrics matter.

**LLM-specific signature: TTFT up, TPOT unchanged.** Likely upstream/prefill queueing rather than decode compute. If: TTFT doubles but: tokens/sec during decode unchanged, GPU core model may be healthy. Candidate: router/safety/prefill scheduling bottleneck. Same decomposition principle.

**LLM-specific signature: TPOT up.** Now decode path itself may be slower: batch fragmentation, GPU issue, memory pressure, KV paging. This is why aggregate request latency is insufficient. Break down generation phases.

**DeepMind training analogue.** If this were training rather than serving: loss quality degrades, step time increases, GPU utilization drops. Likely: data loader stalls, communication imbalance, bad data shard, storage issue. Same debugging hierarchy: data → communication → compute. Don't assume optimizer/model first.

**Establish golden request replay.** Maintain a small deterministic corpus of requests. Replay through production dependencies. Compare with yesterday. For each request record: candidate set, features, scores, final output, stage latency. This makes regression localization far faster. Golden requests are invaluable operationally.

**Deterministic replay caveats.** Real-time features and distributed ANN may be nondeterministic. Still record: versions, snapshots, random seeds where possible. At least reproduce qualitatively. Replayability is a system feature.

**Request tracing.** Assign: TraceID. Each stage records: start/end, backend host, cache status, candidate count, fallback reason, model/index/feature version. Then compare slow/low-quality requests to normal ones. Without end-to-end tracing, distributed ML debugging becomes guesswork.

**Correlate latency and quality per request.** Ask: Are low-quality requests the same requests with high latency? If yes: fallback/degradation path likely. If no: maybe two separate problems. For example: latency issues affect region A while quality issues affect new users globally. This correlation test is extremely useful.

**Correlate GPU utilization with candidate count.** Plot: GPUUtil against: CandidatesPerBatch. If both fell simultaneously: retrieval underfilling likely. If candidates unchanged but utilization fell: batching/runtime issue. Simple correlations can rapidly narrow cause.

**Correlate feature latency with fallback rate.** If feature p99 rises and fallback rate tracks it: quality degradation is likely secondary to dependency latency. This establishes causal chain candidate:

```math
\mathrm{FeatureLatency} \rightarrow \mathrm{Fallback} \rightarrow \mathrm{QualityDrop}
```

Then verify via controlled replay.

**Hypothesis ranking.** I would prioritize hypotheses based on symptom fit. Given: quality ↓ p99 ↑ GPU util ↓ and no model code change, my initial ranking would be:

1. upstream dependency slowdown causing fallback/starvation;
2. candidate retrieval/index degradation;
3. traffic distribution or cache change;
4. batching/scheduler issue;
5. GPU/runtime issue;
6. unrelated quality-metric logging problem.

This ordering is not certainty, but it is efficient.

**Do not restart everything first.** Why? Restart can: clear queues, warm/cold caches differently, reset evidence, temporarily hide issue. Capture: metrics, traces, host states, versions before disruptive action if service impact permits. Containment should be surgical.

**Incident commands, conceptually.** A strong incident leader asks: What changed? Where is time spent? Where is queueing occurring? Where did candidate/feature distributions shift? Which fallback path increased? Which region/host/source first diverged? These questions are far more useful than: “Is Kubernetes healthy?”

**If the root cause is feature-store latency.** Immediate remediation: shift to healthy replicas. Increase cache TTL temporarily for safe features. Disable noncritical expensive features. Use tested fallback model. Throttle offline workloads. Long-term: capacity isolation, bulk fetch, cache prewarming, backpressure.

**If the root cause is index corruption/staleness.** Immediate: route to previous index. Disable bad delta. Use lexical/secondary retrieval sources. Then rebuild/validate. Add stronger index validation: entity count, embedding norms, sample Recall@K, sentinel queries before publishing.

**If the root cause is candidate-source timeout.** Fix source or lower deadline. Maintain source quotas/fallback. Long-term: source-level SLO, circuit breaker, partial response, candidate-count guardrails. A candidate source should not be able to hold entire request hostage.

**If root cause is batch scheduler.** Rollback scheduler config/runtime. Restore known-good batch policy. Add metrics: batch size, wait time, GPU queue depth, inference efficiency. Schedulers are production-critical components and should be versioned like models.

**If root cause is traffic mix.** Scale appropriate bottleneck. Introduce request-shape-aware admission/autoscaling. Potentially reduce expensive optional features for overload. Train/evaluate OOD traffic if product shift persistent. Do not “fix” a legitimate new workload with random rollback.

**If root cause is network.** Reroute to local replicas. Drain bad zone. Reduce cross-zone dependency fanout. Long-term: topology-aware placement, network SLO monitoring, local caches. Distributed ML serving should treat network as part of model latency.

**Verification after fix.** Don't stop when latency recovers. Verify all three original dimensions: $\mathrm{Quality}\rightarrow \mathrm{baseline}$ $p99\rightarrow \mathrm{baseline}$

```math
\mathrm{GPUUtilization}\rightarrow \mathrm{expected} \mathrm{range}
```

Also confirm: fallback rates, candidate counts, feature freshness. A partial recovery can hide residual damage.

**Beware GPU utilization “recovery” as success criterion.** Higher GPU utilization isn't itself good. If it reaches 99% and queues grow: system may now be saturated. The desired outcome is: healthy goodput under latency SLO with expected quality. Utilization is diagnostic, not objective.

**Post-incident action.** After root cause: add invariant or monitor that would have detected it sooner. Examples: candidate-source share alert, feature freshness SLO, ANN sentinel recall, fallback-rate alert, batch-size distribution, cache hit-rate alert, index compatibility check. A good postmortem improves system observability, not only fixes one bug.

**Example complete diagnosis.** Suppose investigation finds: at 02:11 an automated ANN delta-index compaction failed. 30% of delta shards became unavailable. Retrieval waited until 60 ms timeout, then returned base-index-only candidates. Fresh/recent candidates disappeared. Heavy ranker received 40% fewer candidates. Therefore: retrieval p99 rose, GPU batches shrank and utilization fell, recommendation quality dropped because fresh high-value candidates vanished. No application code was deployed. Immediate mitigation: rollback to previous delta index, disable failed compaction artifact, reduce source timeout during recovery. Long-term: atomic index publication, sentinel Recall@K, candidate-age monitoring, partial-source circuit breaker. That is a coherent root-cause chain.

**Another complete diagnosis.** Feature-cache fleet was restarted by infrastructure maintenance. Hit rate: 96% → 18%. Origin feature store became overloaded. Feature p99: 12 ms → 90 ms. Ranking requests increasingly crossed deadline and used a reduced-feature fallback model. GPU ranker saw fewer complete batches and utilization fell. Quality dropped because fallback model was weaker. This also explains all three symptoms. Mitigation: restore cache capacity/prewarm, throttle offline reads, temporarily extend safe-feature TTLs. Long-term: staggered cache restart, stale-while-revalidate, origin capacity isolation, fallback-quality monitoring.

**What if interviewer says “all upstream latencies are normal”?** Then move downstream. Inspect: CPU preprocessing, batcher, H2D, GPU runtime, postprocessing. If GPU queue is empty despite upstream timing “normal,” maybe instrumentation misses waiting between stages. Use trace spans around queue enqueue/dequeue. There is always a queue somewhere where time accumulates.

**What if GPU queue is full?** Now GPU path likely bottleneck. Inspect: batch size, kernel duration, clock rate, memory pressure, runtime/driver. If batch size unchanged but kernel time doubled: hardware/runtime. If batch size much smaller: scheduler. If H2D time increased: host/PCIe/pinned memory.

**What if GPU utilization is low but queue full?** Could indicate: memory stalls, frequent synchronization, kernel launch gaps, CPU-controlled sequential execution. Use profiler. “Utilization” can be misleading depending metric. Look at: SM occupancy, memory BW, kernel gaps. But this is later-stage analysis after excluding upstream starvation.

**What if quality is down but candidate sets unchanged?** Check: feature distributions, model inputs, calibration, postprocessing/slate. Same candidates can be misordered because one important feature went stale. Compare score distribution and per-feature attribution.

**What if scores unchanged but quality down?** Environment changed or metric issue. Examples: inventory changed, user traffic changed, labels delayed, content quality shifted. The model may rank same but outcomes differ. This is concept drift/environment shift. Need inspect external state.

**What if only p99 is bad, median normal?** Focus on: stragglers, hot shards, one region, retry/hedging, GC. Do not globally scale whole fleet immediately. Tail path likely localized.

**What if p50 and p99 both doubled?** Systemic dependency or service-time increase. Less likely one rare shard. Inspect: global feature/cache/network change, traffic mix, runtime. Scope metrics guide investigation.

**What if quality drop affects only fallback requests?** Then primary model quality is fine. Fix reliability/dependency. This is an important distinction for ownership. Do not retrain a perfectly good model because serving path is broken.

**What if quality drop affects normal-path requests too?** Then suspect: data/features, index, traffic shift, model input distribution. Now quality degradation is not only caused by fallback. Replay requests with prior feature/index versions.

**What if no production artifact changed at all?** Then likely: dependency, traffic, infrastructure, external environment. Examples: carrier outage for ETA, content supply shift, holiday traffic, fraud attack, inventory depletion. Machine-learning systems live inside changing environments. “No deployment” never means “system state is constant.”

**Strong 5-minute answer.** A strong answer would sound like: “The combination of higher p99 and lower GPU utilization makes me suspect starvation rather than GPU saturation. I would first decompose end-to-end request time into retrieval, feature hydration, preprocessing, inference and postprocessing, and inspect queue depth on both sides of the GPU. If the GPU queue is empty while an upstream queue grows, the accelerator is waiting rather than causing the latency.” Then: “At the same time I would localize the 15% quality loss through the candidate funnel: candidate count and source shares, feature missingness/freshness, fallback rate, score distribution and final slate. One plausible common cause is a retrieval or feature dependency that is both slow and incomplete—for example a degraded ANN source waits until timeout, returns fewer candidates, reduces heavy-ranker batch size, lowers GPU utilization and hurts quality.” Then: “I would not accept ‘no code deployed’ as evidence that nothing changed. I would compare the full release and dependency manifests—indexes, feature versions, caches, configurations, routing, upstream schemas and traffic mix—against the last known-good period. Background index refreshes, cache loss, traffic shifts and network/topology changes can all produce this incident.” Then: “For localization I would replay known requests while holding components fixed: old versus new feature snapshots, old versus current index, and normal versus fallback serving paths. That distinguishes model quality from data, retrieval and operational degradation. I would contain the incident by routing to known-good dependencies or bundles, lowering optional-source deadlines, or using a validated fallback, while preserving hard safety and eligibility constraints.” Finally: “After the fix I would verify all original symptoms—not only latency—and add the missing invariant: for example candidate-source share, ANN sentinel recall, feature age, fallback rate or batch-size distribution. GPU utilization is diagnostic; the actual objective is healthy goodput, latency and quality together.”

**What separates a senior answer.** A medium answer says: “Check GPU logs, restart the servers, and autoscale.” A senior answer reads the symptom combination as a pipeline clue; distinguishes starvation from saturation using queue depth; investigates candidate counts and fallback rates as the bridge between infrastructure and quality; treats indexes, features, configurations and traffic as deployable system state even when code is unchanged; uses controlled old/new replays to isolate dependencies; preserves incident evidence before broad restarts; and verifies product quality after latency recovery rather than declaring victory when GPU utilization rises.

### Expert check: Mock 2 (quality, p99 and GPU utilization degrade with no deploy)

**How a slow dependency lowers quality without a release.** The mock looks for a cause outside the code. One mechanism connects all three symptoms quantitatively. Suppose the ranker waits up to 20 ms for features from a store whose latency is lognormal with a median of 5 ms, and fills in defaults on timeout. Then 1% of requests are ranked with default features. If the store's median rises to 7 ms, 4% are; at 10 ms, 12.4%. Quality falls because one request in eight is ranked blind. The p99 rises because requests wait for the timeout. GPU utilization falls because the GPUs wait for features. The fallback rate is therefore a first-class metric, with an alert, because it is the only signal that ties a dependency's latency to model quality (Chapter 77, "Defences against silent failures").

**Rubric: what fails the bar.** A candidate fails who retrains the model first, reads low GPU utilization as an over-provisioned fleet, ignores silent defaults on timeouts, or does not check data freshness and upstream schemas. A candidate passes who builds a timeline across layers, tests whether GPUs are starved or slow, measures fallback and default rates, and uses two-by-two swaps (old or new features, old or new index) to isolate the cause.

## Mock 3 — “Offline Quality Is Excellent, but Serving Cost Is 10× Too High. Redesign It Without Losing Much Quality.”

> **Interview prompt.** “You have a model with excellent offline quality, but it is 10× too expensive to serve. Redesign the system so that online quality stays nearly unchanged while serving cost falls by an order of magnitude.”

> **What this mock combines.** This mock forces trade-offs across distillation, cascades, retrieval depth, adaptive compute, caching, quantization, speculative execution, feature costs, batch scheduling, and product-level experiment design—the kind of cost/quality optimization expected from senior ML systems candidates.

Assume the interviewer says: “You trained a model that significantly improves offline quality, but serving it would increase production cost by roughly 10×. Latency is also close to the service limit. Redesign the system so that online quality remains nearly unchanged while cost falls by about an order of magnitude.” The weak answer is: “Quantize the model.” Quantization may help, but a 10× efficiency target usually requires changes across the entire serving architecture. The central principle is:

**Do not spend expensive-model compute uniformly on requests and candidates that do not need it.**

The goal is to move from:

**expensive model everywhere**

to:

**cheap by default + expensive computation only where its marginal value is high.**

**Clarify what “10× too expensive” means.** Before changing architecture, decompose cost. It might mean: 10× FLOPs, 10× GPU-hours, 10× HBM, 10× feature-store traffic, 10× ANN fanout, 10× latency, or some mixture. I would say: “I first want to identify whether the cost increase comes primarily from model FLOPs, candidate multiplicity, feature hydration, memory bandwidth, communication, or serving inefficiency. A model that is 10× more FLOPs is a different problem from a model that triggers 10× more remote feature reads.” This prevents solving the wrong bottleneck.

**Express total cost explicitly.** For a ranking system:

```math
C_{\mathrm{request}} \approx C_{\mathrm{retrieval}} + N_{\mathrm{pre}}C_{\mathrm{pre}} + N_{\mathrm{heavy}}C_{\mathrm{heavy}} + C_{\mathrm{features}} + C_{\mathrm{slate}}
```

For an LLM-like service:

```math
C \approx C_{\mathrm{prefill}} + T_{\mathrm{output}}C_{\mathrm{decode}/\mathrm{token}}
```

For an agent:

```math
C \approx \sum_{t=1}^{H} ( C_{\mathrm{model},t} + C_{\mathrm{tool},t} + C_{\mathrm{environment},t} )
```

The first optimization step is understanding which term dominates.

**Establish a quality-cost frontier.** Do not optimize cost in isolation. Define: Q(C) as achievable quality under serving cost C. The target is not necessarily: $C_{\mathrm{new}}=0.1C_{\mathrm{expensive}}$ at exactly identical offline score. Instead identify a Pareto point such as $C_{\mathrm{new}}\approx0.1C_{\mathrm{expensive}}$, while retaining: 98%-99.5% of the incremental product value. The exact tolerance must be defined.

**“Nearly unchanged quality” needs a product definition.** Maybe: NDCG loss < 0.2%. Purchase rate non-inferior within 0.1%. Task success within 0.5 points. Long-term satisfaction unchanged. For infrastructure optimization, use a non-inferiority hypothesis: $Q_{\mathrm{cheap}}-Q_{\mathrm{expensive}}>-\delta$. This is more appropriate than demanding statistically significant quality improvement.

**Start with profiling.** I would profile one request end to end. Measure: retrieval time, candidate count, feature bytes, CPU preprocessing, GPU kernel time, batch size, memory utilization, network time, cache hit rate, postprocessing. If expensive model runs for only 20% of wall time and features consume 60%, compressing weights cannot deliver 10×.

**Decompose cost per successful outcome.** A useful business metric is:

```math
\frac{\text{Serving Cost}} {\text{Successful Outcome}}
```

such as: cost per purchase, cost per successful agent task, cost per satisfied recommendation session. A model that is 10× more expensive but improves success 2× is still approximately 5× worse economically. Cost should be tied to useful output, not just requests.

**First major lever: reduce how often the expensive model runs.** Suppose baseline runs expensive model for every request. Instead build a cascade:

Request | v Cheap Model | +—- high confidence —> return | +—- uncertain/high value —-> Expensive Model If only fraction p escalates: $`E[C] = C_{\mathrm{cheap}} + \mathrm{pC}_{\mathrm{expensive}}`$. If:

```math
C_{\mathrm{expensive}}=10, \quad C_{\mathrm{cheap}}=1, \quad p=0.1
```

then $E[C]=2$, rather than 10. That is already 5× cheaper.

**Confidence-based escalation.** The cheap model estimates both prediction and uncertainty. Escalate when: top candidates are close, entropy high, confidence low, request is high-value, policy risk high. For ranking: $\mathrm{margin} = s_1-s_2$. Large margin: cheap model likely enough. Small margin: expensive reranking may change decision. This concentrates compute where decision is unstable.

**Marginal value of computation.** The ideal rule is run expensive model if $E[\Delta U|x] > \lambda \Delta C$.
Where $E[\Delta U|x]$ is expected utility improvement from extra computation. This is more principled than a fixed confidence threshold. It turns adaptive compute into a decision problem.

**High-value requests deserve more compute.** A USD 5 purchase recommendation and a USD 50,000 fraud decision should not have the same compute budget. Likewise: low-stakes casual query versus: complex coding task. Define request value: V(x). Then compute budget can increase with: uncertainty and: stakes. A senior design allocates computation economically.

**Second major lever: reduce candidate count before heavy scoring.** Suppose expensive model ranks: 5000 candidates/request. If a stronger pre-ranker reduces to 500, heavy compute falls: $10\times$. If heavy model dominates cost, this alone may hit target. The question becomes: can we preserve heavy-ranker top-K recall?

**Pre-ranker objective.** Do not optimize ordinary classification accuracy. Optimize: $\mathrm{Recall}@K$ of candidates that the expensive model would have selected or that produce downstream value. Example: heavy ranker's top 20 should almost always survive pre-ranking into top 500. If $`\mathrm{Recall}_{\mathrm{heavyTop}20@500}=99.7\%`$, then candidate pruning may have negligible product impact.

**Teacher-student distillation for pre-ranking.** Use the expensive model as teacher. Teacher: $s_T(x,i)$. Cheap student: $s_S(x,i)$. Train student to preserve: teacher ordering, score distribution, and true labels. Possible objective:

```math
L = \alpha L_{\mathrm{task}} + \beta L_{\mathrm{distill}}
```

Distillation is especially valuable because student learns subtle structure without reproducing teacher architecture.

**Pairwise distillation.** Rather than matching exact scores: preserve ordering. If teacher says: i>j, student loss encourages: $s_S(i)>s_S(j)$. This can be more useful for ranking. A lightweight student may mimic teacher's top-K surprisingly well.

**Distill representations too.** Teacher may generate expensive contextual embeddings. Train cheaper encoder to approximate them. For example $\Vert h_S-h_T\Vert^2$. Then retrieval/pre-ranking can reuse student embeddings. This may recover semantic quality with much smaller network.

**But don't train only against the teacher.** If teacher has bias/errors, pure distillation reproduces them. Use: ground-truth outcomes plus teacher supervision. The teacher is a rich inductive signal, not absolute truth.

**Third lever: move computation offline.** Ask for every expensive transformation: Does it actually depend on the current request? If not: precompute it. Suppose model has $`h_i=g(\mathrm{candidate}_i)`$ and $\mathrm{score}=f(\mathrm{user},h_i)$. Compute $h_i$ offline. Do not recompute product/image/text tower on every request. At massive QPS, request-independent computation should almost always move out of the hot path.

**Factor expensive cross-encoder where possible.** Suppose expensive model jointly encodes query and candidate. Cross-encoder: high quality, but: $O(N_{\mathrm{cand}})$ expensive forward passes. Approximate with: two-tower retrieval/pre-rank plus cross-encoder only for top: $K=50-100$. This is the classic retrieve-and-rerank decomposition.

**Late interaction.** Between two-tower and full cross-encoder, use late-interaction architecture. Precompute token/candidate embeddings. At request time compute query representation and lightweight token-level matching. This can retain more fine-grained interaction than single-vector retrieval at far lower cost than full cross-attention. Useful if two-tower quality loss is too large.

**Fourth lever: feature cost reduction.** A heavy model may appear computationally expensive because it introduced: hundreds of remote features. For each feature ask: How much incremental quality per serving cost? Define:

```math
\mathrm{Value}(F_j) = \frac{\Delta Q_j}{\Delta C_j}
```

Remove low-value/high-cost features. This can yield huge savings without touching model architecture.

**Feature ablation.** Perform systematic ablation: remove feature family, retrain/evaluate. Examples: expensive graph features, deep user-history features, real-time seller metrics. Some may contribute: 0.01% quality while adding: 20ms or enormous QPS. That is a poor trade.

**Feature materialization.** If expensive feature changes slowly: precompute. Example: candidate text encoding, seller quality summary, creator representation. Only request-dependent interactions remain online. This trades: storage for: compute. At high QPS, storage often wins.

**Feature packing.** Instead of 30 RPCs: one packed read. Network latency dominates small feature operations. Pack correlated features by entity: user blob, candidate blob, campaign blob. This can improve both: cost and: tail latency.

**Cache high-value expensive features.** Heavy-tail access patterns mean a small set of candidates/users receive large fraction of traffic. Cache: popular candidate representations, graph summaries, retrieval vectors. If hit rate high: backend compute and network fall significantly. But cache correctness/freshness must remain aligned with feature semantics.

**Fifth lever: quantization.** Now model-level optimization. FP32: 4 bytes/parameter. BF16/FP16: 2. INT8: 1. INT4: 0.5. Quantization can improve: memory footprint, memory bandwidth, batch size, sometimes throughput. But speedup is hardware/kernel dependent. Do not assume: INT8 ⇒ exactly 2× throughput.

**Weight-only quantization.** For large memory-bound models: quantize weights. Activations remain higher precision. Benefits: lower HBM bandwidth, larger model fits, higher batch capacity. Quality loss often modest with good calibration. Particularly useful for large inference networks/LLMs.

**Activation quantization.** More aggressive. Can accelerate matrix multiplication further. But sensitive layers may lose quality. Use mixed precision: INT8 most layers, BF16 sensitive layers. Evaluate slice-specific degradation.

**Quantization-aware training.** If post-training quantization causes unacceptable loss: simulate quantization during training/fine-tuning. The model learns robust weights. This can recover much of lost accuracy. But adds training complexity, not serving cost.

**Sixth lever: pruning.** Structured pruning removes: channels, heads, layers, experts. Structured pruning is often more useful for hardware speed than unstructured sparsity. A model with 50% random zero weights may not run 2× faster unless hardware/kernel exploits them. Prefer actual executable reduction.

**Layer dropping.** If deeper layers provide diminishing returns: early-exit or permanently remove some. Measure quality curve: Q(L) versus: layers L. Often final layers add little on easy examples. This motivates adaptive depth.

**Early exit.** Intermediate classifier/ranker heads: $y_l$ at multiple layers. If confidence at layer l is high: stop. Expected cost: $`E[C] = \sum_l P(\mathrm{reaches}~l)C_l`$. Easy requests exit early. Hard ones use full depth. This is another adaptive-compute mechanism.

**Mixture-of-experts.** MoE can increase parameter capacity while activating only subset of experts. But if replacing dense model: serving can become cheaper for same quality only if: routing, expert communication, batching are efficient. MoE is not automatically a cost reduction. At low batch/poor locality it can be worse.

**Seventh lever: sparsify request history.** A heavy ranker may attend over: 10,000 historical events. But candidate relevance may depend on: top 100. Retrieve relevant history first. Instead of $O(N_{\mathrm{cand}}\times H)$ for full history H, perform history selection. For candidate i, retrieve: $H_i\subset H$. Then attention over $|H_i|\ll H$. This can drastically cut compute.

**Hierarchical history compression.** Maintain: recent raw events plus: older summarized state. For example: last 50 events explicitly, long-term interests in 32 latent vectors. Then expensive sequence model does not process years of history every request. This often improves both latency and quality by reducing noise.

**Eighth lever: reduce retrieval cost itself.** Sometimes heavy model isn't the dominant term. ANN search may be too expensive. Trade ANN recall for cost: fewer probes, more compression, better coarse partitions. But ensure downstream quality remains. Measure final product quality, not only nearest-neighbor recall. A small ANN recall loss may be invisible if other retrieval sources compensate.

**Multi-source redundancy can allow cheaper individual sources.** If lexical, graph, and ANN sources overlap heavily: you may reduce ANN depth. Measure marginal candidate contribution. For source s:

```math
\mathrm{MarginalRecall}_s = \mathrm{Recall}(C_{\mathrm{all}}) - \mathrm{Recall}(C_{\mathrm{all}\setminus s})
```

A costly source with tiny marginal recall may be trimmed.

**Candidate-source cost budgeting.** Assign each source a budget based on: marginal utility per millisecond/cost. Dynamic allocation: easy query: mostly lexical. semantic long-tail query: more ANN. new user: more popularity/content. This prevents fixed over-provisioning.

**Ninth lever: batching.** GPU efficiency often increases strongly with batch size. Suppose model cost/request halves when batch increases: 8 → 64. Use dynamic batching. But latency SLO limits wait time. Optimization: $\max \text{throughput}$ subject to p99<L. Deadline-aware microbatching is the serving problem.

**Batching versus personalization.** Candidate shapes may vary. Bucket requests by: candidate count, sequence length, model path. This reduces padding waste. For Transformers: length-aware batching can materially increase throughput. Don't batch a 20-token request with a 2000-token request naïvely.

**Padding waste.** If batch sequences lengths: 100, 100, 100, 2000, padding all to 2000 wastes most compute. Use length buckets. Similarly in ranking: candidate-count buckets. This is a simple serving optimization with large real impact.

**Tenth lever: compilation/kernel optimization.** Fuse operations: normalization, activation, projection where possible. Use: optimized GEMM kernels, FlashAttention-style attention, fused embedding bags, graph compilation. But kernel optimization is usually after architectural wins. Do not spend weeks getting 15% kernel gain if candidate pruning can save 8×.

**Memory-bound versus compute-bound.** Use roofline intuition. If arithmetic intensity low: memory bandwidth dominates. Quantization/fusion/caching help. If FLOPs dominate: smaller model/candidate count helps. Profile instead of guessing.

**Eleventh lever: speculative execution.** For autoregressive models: small draft model proposes multiple tokens. Large model verifies. If acceptance high: fewer expensive sequential decode steps. Expected speedup depends on: draft quality, verification efficiency, batching. This is especially relevant for OpenAI/Anthropic inference.

**Speculative decoding quality.** Unlike ordinary approximation, exact speculative decoding can preserve target distribution under correct algorithm. So quality need not decrease. But serving complexity increases. This is attractive when decode dominates. Not relevant to standard rankers.

**Twelfth lever: prefix caching.** For LLM workloads, many requests share: system prompt, tool schemas, conversation prefix. Cache KV for shared prefix. This removes repeated prefill. If prefix hit rate high, major savings. Need strict cache isolation by: tenant, model, prompt/runtime version.

**Thirteenth lever: prompt/context compression.** For LLM/agent systems: retrieving 100K tokens every turn is expensive. Compress context: relevant retrieval, summaries, structured state. Reduce: $T_{\mathrm{input}}$. Prefill cost and KV memory both fall. But preserve critical facts. Context engineering can outperform model quantization economically.

**Fourteenth lever: reduce output length.** For autoregressive services: cost roughly proportional to generated tokens. If model outputs verbose reasoning or explanations that users don't need: cap or adapt reasoning/output budget. A 40% token reduction can directly cut decode cost. Product UX and model instruction design are serving optimizations.

**Reasoning-budget routing.** For a hard reasoning model: allocate: small budget to easy requests, large budget to hard requests. This mirrors early exit. Score expected marginal value: $E[\Delta \mathrm{Success}|\Delta \mathrm{Tokens}]$. Stop reasoning when marginal benefit drops below cost threshold. This is especially relevant to OpenAI-like routing.

**Fifteenth lever: model routing.** Use multiple models: small, medium, large. Route based on difficulty. Expected cost: $E[C] = p_sC_s+p_mC_m+p_lC_l$. If 80% of traffic can use small model with equal success: enormous savings. But router errors can erase quality. Router itself must predict relative model utility, not just request category.

**Cascade verification.** A powerful pattern: small model produces answer. Cheap verifier estimates confidence/correctness. Escalate only failures. For coding: run tests. For math: symbolic checker where possible. For retrieval: consistency verifier. Deterministic verification can make cheap-generation cascades especially effective.

**Verification can be cheaper than generation.** This is a recurring principle. If $C_{\mathrm{verify}}\ll C_{\mathrm{largeGenerate}}$, then: small generate → verify → large fallback can dominate: large generate always. This is central to cost-efficient agent/LLM systems.

**Sixteenth lever: reduce tool/agent horizon.** For agents, cost may be dominated by repeated steps. If average trajectory: 50 model calls, reduce to: 20 through: better planning, state summaries, parallel tool calls, deterministic workflows. A 2.5× reduction in horizon can exceed model compression gains.

**Parallelize independent agent steps.** If tasks independent: perform in parallel. This may reduce latency, though not necessarily total compute. If shared context reuse/batching improves efficiency, can reduce cost too. But speculative parallel actions can waste work if most branches discarded. Use when branch value justifies it.

**Search tree pruning.** For reasoning/search systems: best-of-N: N multiplies cost. Use: learned value model, early pruning, adaptive branching. Expand only promising trajectories. Cost becomes concentrated on ambiguous states. Same adaptive-compute principle again.

**Seventeenth lever: optimize cache hierarchy.** Cache levels: GPU HBM, CPU RAM, regional cache, object store. Put frequently used representations near compute. Example: hot embeddings in HBM, warm embeddings in host memory, cold in remote store. This reduces both latency and network cost.

**Hot-key replication.** A small number of items/users can dominate traffic. Replicate their state. Avoid routing all reads to one shard. But update consistency becomes harder. For slowly changing embeddings, easy. For rapidly updated state, use careful versioning.

**Eighteenth lever: co-location.** Place ranker close to: feature shards, embedding shards, ANN partitions. Network transfer may dominate cost. Topology-aware scheduling can improve throughput without model changes. This is especially important for sparse recommendation systems.

**Nineteenth lever: asynchronous non-critical work.** Do not keep expensive operations on synchronous path if response doesn't need them. Examples: analytics logs, explanations, secondary embeddings, training feature materialization. Move async. Reduce critical-path CPU/network. The serving path should contain only decision-critical work.

**Twentieth lever: precompute likely decisions.** For slowly changing/head traffic: precompute candidate lists or scores. Examples: top products per query-region, item-to-item recommendations, popular feed candidates. Online system personalizes/re-ranks cached candidates. Trade storage for computation. At huge repeated-query volume this can be substantial.

**But don't overcache final personalized output.** Final state may depend on: session, inventory, privacy, budget. Cache reusable intermediate work. Then apply fresh constraints online. This preserves correctness.

**Construct a concrete redesign.** Suppose expensive baseline: 5K candidates × 4M FLOPs/candidate heavy model. Compute 20B FLOPs/request. Target ≈10× cheaper: 2B. Redesign: retrieve 5K. cheap distilled pre-ranker: 5K × 50K FLOPs: 0.25B. keep top 300. quantized heavy model: 300 × 3M effective FLOPs: 0.9B. Plus other cost. Total roughly 1.2B instead of 20B. Approximately $16\times$ compute reduction. Even allowing overhead, 10× may be feasible.

**Why quality may remain nearly unchanged.** Because original expensive model was wasting compute on: 4700 candidates that had almost no chance of entering top 20. If pre-ranker preserves: 99.5% of relevant top candidates, heavy model sees almost all consequential decisions. This is the essence of cascaded ranking.

**Model-size scaling example.** Suppose: teacher = 1B parameters. Student = 100M. If student handles 90% of requests and teacher handles 10%: expected activated parameters/request roughly 100M+0.1(1B) = 200M ignoring architectural details. About 5× smaller effective parameter processing than teacher-everywhere. Add quantization/batching and 10× cost reduction becomes plausible.

**But model parameter count is not serving cost.** A 100M model with terrible memory access can be slower than optimized 300M model. Measure: tokens/s, candidate scores/s, GPU-seconds/request. Do not optimize parameter count blindly.

**Quality attribution experiment.** Before redesign, ask: where is the expensive model's gain coming from? Compare teacher versus cheap baseline by slice. Maybe teacher only improves: 5% hardest requests. If so, cascade is obvious. If it improves every request slightly: distillation/quantization may matter more. This is an important diagnostic.

**Per-request regret.** Define:

```math
\Delta U(x) = U_{\mathrm{teacher}}(x)-U_{\mathrm{cheap}}(x)
```

Estimate distribution. If highly concentrated: adaptive routing works well. If uniform: harder to save cost without global model simplification. The shape of regret distribution guides architecture.

**Slice-specific gains.** Teacher may help mainly: long-tail queries, new users, multilingual traffic, high-value transactions. Route those slices to teacher. Use simple model elsewhere. This may be more robust than learned router initially.

**Learned router later.** Train router target: $y= 1$ if expensive model materially improves outcome over cheap model. Features: request complexity, cheap-model entropy, retrieval ambiguity, traffic segment. Predict $P(\Delta U>\delta|x)$. Escalate when expected gain exceeds cost.

**Router feedback loop.** Once router chooses teacher only on hard requests: teacher labels/outcomes become selected. Need exploration or shadow teacher on a small random sample to continue estimating regret. Otherwise router can become blind to regions it stopped escalating. This is exactly the same policy-selection problem as recommendation.

**Shadow teacher sampling.** Run expensive model on: say 1% random traffic without affecting output. Use to estimate: teacher-cheap disagreement, router false negatives. Cost small: $0.01C_{\mathrm{teacher}}$ relative to serving everywhere. This maintains calibration of routing policy.

**Cost-aware objective for router.** Choose model m:

```math
m^* = \arg\max_m \left[ E[U_m|x] - \lambda C_m - \mu L_m \right]
```

This is exactly constrained model routing. If capacity overloaded, add resource shadow price: $`-\nu \mathrm{Demand}_m`$. This links back to OpenAI routing mock.

**Capacity-aware escalation.** Even if teacher would help: teacher pool may be saturated. Router may choose medium model. This gives graceful degradation. Prioritize expensive compute for requests with highest marginal utility. Compute becomes a scarce resource allocated by expected value.

**Distillation dataset design.** Don't distill only on easy teacher outputs. Oversample: teacher-student disagreements, long-tail cases, high-value slices. These are where student needs teacher knowledge. This improves quality per training example.

**Online distillation.** Production teacher shadow scores can continually generate supervision. But be careful: teacher's distribution is policy-selected. Keep exploration and ground-truth labels. The student should not become a stale copy if environment shifts.

**Feature distillation.** Sometimes teacher's gain comes from expensive features rather than architecture. Train student to infer those latent signals from cheap features. Example: teacher uses expensive graph feature. Student learns graph-risk proxy from local account/device features. This can eliminate runtime dependency. Quality may be slightly lower but cost much lower.

**Retrieval distillation.** Teacher cross-encoder identifies strong query-item pairs. Use those as positives/hard negatives to train two-tower retrieval. Then better retrieval reduces need for expensive reranking. This moves teacher intelligence into cheaper upstream stage.

**Offline teacher, online student.** A common architecture: large expensive teacher used only during training. small student serves production. This is often the cheapest long-term solution if student can absorb enough teacher behavior. Serving cost can drop dramatically without sacrificing much product quality.

**Data quality can outperform larger model.** If teacher improvement came partly because of better labels/training setup, transfer: better hard negatives, better temporal correctness, better calibration to smaller model. Do not assume architecture alone caused gain. Often a smaller model trained on better data closes much of the gap.

**Candidate recall before ranker sophistication.** If expensive model compensates for poor candidate quality: fix retrieval. A better retriever can let cheaper ranker perform similarly. System optimization often involves moving intelligence earlier. For example: better embeddings → smaller reranker.

**Feature engineering can replace depth.** In tabular ads/fraud/ETA problems, explicit high-quality features plus GBDT can match expensive neural model. Don't force deep network when task structure favors engineered statistics. Model class should reflect domain. This can yield >10× efficiency.

**Quality-cost evaluation matrix.** For each candidate design measure: offline quality, online latency, GPU-seconds, CPU, feature QPS, memory, incremental product metric. Do not optimize one axis. The best design might use slightly more CPU to save expensive GPU. Total infrastructure cost matters.

**TCO rather than accelerator-only cost.** Quantizing model may cut GPU count but increase CPU preprocessing. Or caching may increase RAM/storage. Evaluate total cost of ownership:

```math
C_{\mathrm{TCO}} = C_{\mathrm{GPU}} + C_{\mathrm{CPU}} + C_{\mathrm{Memory}} + C_{\mathrm{Network}} + C_{\mathrm{Storage}}
```

At scale, network/feature-store costs can be significant.

**Latency and cost can trade differently.** A technique may cut cost but hurt p99. Example: batching longer. Another may improve both: candidate pruning. Prioritize Pareto improvements first: less candidate compute, precomputation, feature packing, cache locality. Then consider explicit cost-latency trade-offs.

**Reliability cost.** More complex cascades introduce: router service, teacher/student versioning, fallback logic. Operational complexity has cost. Don't build seven model tiers to save another 3%. A senior answer balances efficiency with maintainability.

**Release bundle becomes more complex.** Now release may include: retriever, student, teacher, router, quantization config, feature schema. Compatibility/versioning matters. If router trained against teacher v10 but production teacher becomes v12: routing regret estimates may drift. Bundle related components.

**Shadow/canary strategy.** First shadow cheap architecture against current expensive production. Measure: decision agreement, top-K overlap, per-slice disagreement, latency, cost. Then canary. Finally run randomized non-inferiority experiment. Cost savings alone do not justify hidden quality regression.

**Offline agreement is not enough.** Suppose student agrees with teacher 99%. The 1% disagreement may contain: highest-value cases. Weight disagreement by outcome stakes. Measure: teacher-student regret, not just agreement. This is a crucial subtlety.

**Rank agreement metrics.** For rankers: top-K overlap. Kendall/Spearman. NDCG(student ordering using teacher relevance). But online product metric remains decisive. A small ordering difference at positions 1–3 matters more than at 900–1000. Use position-weighted metrics.

**Non-inferiority experiment.** Hypothesis:

```math
H_0: Q_{\mathrm{cheap}}-Q_{\mathrm{teacher}}\le-\delta
```

Want evidence: $Q_{\mathrm{cheap}}-Q_{\mathrm{teacher}}>-\delta$. At same time measure: $`\mathrm{CostReduction}\ge 90\%`$. A successful infrastructure launch may intentionally accept tiny bounded quality loss.

**Long-term metric check.** Cheap model may preserve CTR but reduce: retention, purchase quality, safety. Run enough experiment duration for mature metrics. Cost optimization should not silently optimize away rare high-value behavior.

**Tail slices.** Teacher may disproportionately help: rare languages, new products, complex queries, accessibility use cases. Global metric can hide regressions. Maintain slice guardrails. Potentially route only these slices to teacher permanently. This is an excellent compromise.

**Fairness of adaptive compute.** If expensive model reserved only for high-value commercial users, product/policy implications may matter. Compute allocation criteria should be intentional and permitted. For safety-critical requests, route by risk, not just revenue. System design includes governance.

**Failure: cascade escalation rises from 10% to 80%.** Cost savings disappear. Possible: distribution shift, student calibration drift, router threshold bug. Monitor: escalation rate as an SLO. Also maintain capacity for worst-case but avoid provisioning teacher fleet for 100% if design assumes 10% without degraded policy.

**Failure: teacher pool saturates.** Queue grows. Escalated requests miss latency. Use: capacity-aware router, medium fallback, priority by marginal utility, hard escalation budget. Compute resource should be explicitly budgeted.

**Failure: student is confident but wrong.** Confidence is miscalibrated. Router fails to escalate. Use: shadow teacher sample, disagreement monitoring, OOD detector, slice-specific calibration. Confidence alone is not enough.

**Failure: quantized model passes average metrics but fails rare slice.** Quantization error often concentrated in sensitive layers/input regimes. Evaluate: long-tail, extreme values, multilingual, safety-critical cases. Use mixed precision for sensitive components.

**Failure: pre-ranker drops rare best candidate.** Global recall looks 99.9%, but valuable tail traffic harmed. Slice Recall@K. Increase candidate budget for uncertain/long-tail requests. Adaptive candidate depth solves this.

**Failure: longer batching saves GPUs but p99 violates SLO.** Reduce batch wait time or use separate queues: latency-sensitive, throughput-sensitive. Not all requests need same scheduler. Batching policy should respect deadlines.

**Failure: feature cache saves cost but stale values hurt quality.** Different TTL per feature semantics. Fresh dynamic state cannot share TTL with static candidate metadata. Monitor feature age and quality conditional on age. Caching is a correctness decision, not only performance.

**Failure: student/teacher versions drift.** Router predicts benefit relative to old teacher. Re-estimate regret after teacher change. Version router with model pair. This is analogous to encoder/index compatibility.

**Failure: offline distillation looks strong, online weak.** Potential: training distribution mismatch, teacher outputs from static candidates, student sees different online retrieval support. Distill on production-like candidate sets and policy distributions. Candidate distribution matters as much as teacher scores.

**Failure: savings appear in FLOPs but not cloud bill.** Possible: low GPU utilization, memory footprint still requires same GPU class, fixed replicas dominate. Optimization must cross a deployment threshold. For example, 30% FLOP reduction may not reduce fleet if memory still needs same 80GB GPU and latency requires same replica count. Measure actual goodput per dollar.

**Goodput per dollar.** A key serving metric:

```math
\text{Goodput/USD} = \frac{\text{requests meeting SLO and quality}} {\text{cost}}
```

This is more useful than FLOPs. An optimization that doubles theoretical throughput but increases deadline misses can reduce goodput.

**Model memory can limit batching.** Large teacher occupies nearly all HBM. Batch size: 4. Quantized student uses half HBM. Batch size: 32. Throughput gain can exceed raw FLOP reduction because memory headroom unlocks batching. This is why quantization can have nonlinear benefit.

**KV-cache effect for LLMs.** For long-context inference, weights may not dominate memory. KV cache can. Reducing model weight precision may not give 10× serving capacity if KV dominates. Then use: GQA/MQA, context compression, paged KV, prefix cache, lower context length. Again, optimize actual bottleneck.

**Prompt caching economics.** If 70% of input tokens are repeated across requests: prefix caching may yield greater savings than model compression. Estimate $C_{\mathrm{prefill},\mathrm{new}} = (1-h)C_{\mathrm{prefill}}$ where h is cacheable fraction/hit rate. At high reuse, gains are large.

**Speculative decode economics.** Suppose draft model cost: 0.1 teacher/token and average accepted draft length: 4 tokens. Teacher verifies in parallel. If acceptance high, effective teacher sequential steps reduce substantially. But if acceptance low: draft overhead becomes waste. Measure by traffic slice.

**Agent cost example.** Expensive coding agent: 40 steps × large model. Instead: small model handles navigation/tool selection, large model only plans complex edits, deterministic tests verify. If large model used 8/40 steps: expensive model calls fall: 80%. Often better than quantizing all 40 large calls.

**Fraud cost example.** Expensive graph neural model for every transaction is wasteful. Use: rules + GBDT for 98%. Graph model only ambiguous/high-value 2%. Potential quality stays high because graph reasoning matters primarily in difficult region. This illustrates general cascade principle outside recommendation.

**ETA cost example.** Heavy probabilistic model for every search product is unnecessary. Use: cached coarse ETA for thousands. Heavy route-aware estimator only top products/checkout. Same architecture. The cost-quality pattern is universal.

**Ads cost example.** Run expensive pCTR/pCVR model only after cheap retrieval/pre-rank. Precompute ad/product representations. Use lighter model on low-value auction opportunities. The economic value of compute varies by auction.

**DeepMind/research infrastructure angle.** For offline evaluation/research, serving cost may not be relevant initially. But if model is destined for production, include: inference efficiency during architecture search. Sometimes slightly worse offline architecture scales far better. Evaluate quality-compute Pareto during research, not only after model is finished.

**Hardware-aware training.** Train architecture designed for serving hardware. A theoretically low-FLOP model with many tiny irregular ops may perform poorly. Prefer shapes that map to optimized kernels. Model architecture and hardware co-design matter.

**Operator fusion versus architecture simplification.** Order of effort: first remove unnecessary requests/candidates/features. Then simplify model. Then quantize. Then optimize kernels. This usually maximizes engineering ROI. A 10× target is rarely achieved by low-level optimization alone.

**A strong optimization sequence.** I would think: First, profile and establish cost decomposition. Second, measure where expensive model adds value. Third, introduce candidate/request cascades. Fourth, distill teacher knowledge into cheap stages. Fifth, precompute/cache expensive static work. Sixth, quantize and batch. Seventh, optimize kernels/hardware. This is a good interview prioritization.

**Concrete end-state architecture.**

```text
                     Request
                        |
                        v
                Cheap Context Build
                        |
                        v
              Multi-source Retrieval
                        |
                        v
             Distilled Pre-ranker
                  5K -> 300
                        |
                        v
             Cheap Ranker / Student
                        |
            +-----------+-----------+
            |                       |
       confident                 uncertain /
            |                    high-value
            v                       |
        Final Slate                 v
                              Heavy Teacher
                                  300 -> 50
                                     |
                                     v
                                Final Slate
```

All static candidate representations are precomputed. Feature reads are bulk-packed. Student/teacher are quantized where safe. Dynamic batching serves both. A small shadow sample runs the teacher even when student would not escalate, preserving router evaluation. This is a plausible 10×-reduction architecture.

**Capacity arithmetic for the redesigned system.** Suppose original teacher cost: $C_T=100$ arbitrary units/request. New system: retrieval + features: 10. student: 8. Teacher escalation probability: $p=0.08$. Teacher after candidate pruning costs: 30 rather than 100. Then $E[C] = 10+8+0.08(30) = 20.4$. That's: $4.9\times$ cheaper. Add: 2× quantization/batching efficiency: $\approx9.8\times$. This is exactly the kind of layered arithmetic interviewers want.

**Why not just use the student everywhere?** Maybe possible. But if student loses important tail performance: cascade gives best of both: cheap average cost and: teacher quality on difficult cases. The cascade is especially attractive when teacher benefit is concentrated.

**Why not just reduce candidate count aggressively?** Because retrieval/pre-ranker recall becomes a hard quality ceiling. Candidate pruning must be validated with: top-K recall and slice-specific recall. If one rare valuable item is removed early, teacher cannot recover.

**Why not only quantize?** Because 10× serving-cost gaps often arise from: too many model invocations, too many candidates, expensive features, poor batching. Quantization addresses only representation/kernel cost. Use it as one layer.

**Why not only distill?** Student may not reproduce teacher's full capacity on hard examples. Cascading preserves tail quality. Distillation plus escalation is often better than either alone.

**Why not always route uncertain requests to teacher?** Because uncertainty itself can be miscalibrated and teacher capacity finite. Use: calibrated router, capacity-aware thresholds, shadow evaluation. Compute budget is a constrained resource.

**Why not cache every teacher result?** High personalization/context means low reuse. Cache reusable intermediate state instead. For deterministic repeated prompts/queries, exact-result cache may help, but be careful with: freshness, permissions, inventory, session state.

**Why not increase hardware and accept cost?** Sometimes valid if product value exceeds cost. But the premise says 10× is economically unacceptable. Senior engineers should optimize total business value: $\Delta \mathrm{Value}-\lambda\Delta \mathrm{Cost}$. A model is not successful merely because offline metrics are high.

**Strong 5-minute answer.** A strong answer would sound like: “I would first profile the end-to-end cost because a 10× serving regression can come from candidate multiplicity, remote features, memory bandwidth or model FLOPs, and those require different fixes. I would also measure where the expensive model's incremental quality comes from on a per-request and per-slice basis. If most of its gain is concentrated in hard requests, that immediately suggests adaptive computation.” Then: “My primary redesign would be a cascade. A distilled cheap pre-ranker aggressively reduces candidates while preserving almost all of the expensive model's top-K recall. A smaller student then handles easy requests, and only low-confidence or high-value requests escalate to the teacher. The escalation rule estimates expected marginal utility of expensive computation rather than blindly running the same model everywhere.” Then: “I would move request-independent computation offline, precompute candidate representations, bulk-pack expensive features and cache hot embeddings. After those architectural reductions I would apply quantization, dynamic batching, length/candidate bucketing and optimized kernels. In LLM workloads I would additionally examine prefix caching, context compression, reasoning-budget routing and speculative decoding because token count and KV state may dominate cost more than weights.” Then: “I would keep a small random shadow sample running through the teacher even when the router chooses the student, so I can estimate router false negatives and prevent policy-selection blindness. The student is trained from both real outcomes and teacher distillation, especially on teacher-student disagreement cases.” Finally: “I would launch the redesigned system as a non-inferiority experiment: quality must stay within a predefined tolerance while actual goodput per dollar improves by roughly an order of magnitude. I would evaluate tail slices carefully because the expensive model may be providing most of its value on rare but important traffic. The goal is not to compress one model 10×; it is to spend expensive compute only where it changes the decision.”

**What separates a senior answer.** A medium answer says: “Quantize the model, prune some layers, and use a smaller model.” A senior answer first decomposes cost, identifies where the expensive model produces marginal value, moves from uniform to adaptive computation, uses pre-ranking and distillation to reduce expensive candidate evaluations, understands that feature/network cost may dominate FLOPs, evaluates actual goodput per dollar rather than theoretical parameter count, maintains teacher shadow traffic to prevent router blind spots, allocates expensive compute according to uncertainty and stakes, and validates the final system with a non-inferiority experiment rather than relying on offline agreement.

### Expert check: Mock 3 (10× serving-cost reduction)

**The arithmetic, verified, and its quality condition.** The mock's redesign is right: 5,000 candidates at 4 MFLOPs each cost 20 GFLOPs per request, while a distilled pre-ranker on 5,000 candidates plus a quantized heavy model on 300 costs 1.15 GFLOPs, 17 times less. The escalation design costs 20.4 units against 100, 4.9 times less. These savings hold only if the pruned stages keep what the heavy model would have chosen. Whether 300 candidates suffice depends on the pre-ranker's agreement with the heavy ranker: at a correlation of 0.8 it keeps about 90% of the top 20, at 0.6 about 61% (expert check of Chapter 137's Mock 1). The quality–cost frontier is therefore traced by varying the cut and measuring top-$`K`$ retention, not by offline AUC.

**Rubric: what fails the bar.** A candidate fails who cuts cost by shrinking the model without measuring retention of the heavy model's choices, quantizes without a non-inferiority test by slice, adds caching without invalidation, or reports cost per request without the latency and quality constraints. A candidate passes who decomposes cost by stage, distills and prunes with a measured retention target, routes hard requests to the expensive path, and states the frontier.

### Explain a cost increase after the request mix changes

A service handles 1,000 requests per minute on both days. A short request takes 1 unit of accelerator work and a long one takes 10. The measured work per request within each class is stable. On day one, 100 requests are long. On day two, 400 are long. What increase can the change in traffic explain?

Day one uses $900\cdot1+100\cdot10=1900$ units per minute. Day two uses $600\cdot1+400\cdot10=4600$. That is about $4600/1900=2.42$ times as much work. To test whether the serving system became less efficient within either class, apply day one's mix to day two's measured per-request work. The normalized estimate is still 1,900 units. That points toward a different workload distribution rather than inefficiency within the two measured classes.

Work and billed cost may diverge if the fleet carries idle replicas or the price per accelerator changes. Verify request lengths, actual device work, replica uptime and cost separately. Compare the observed mix with the expected product traffic before blaming either the model or the scheduler.

```python
from fractions import Fraction

def work_per_minute(long_requests):
    return (1000 - long_requests) + 10 * long_requests

assert work_per_minute(100) == 1900
assert work_per_minute(400) == 4600
assert Fraction(work_per_minute(400), work_per_minute(100)) == Fraction(46, 19)
```

## Mock 4 — “Offline Improved, Shadow Passed, A/B Was +3% for Two Days, Then the Lift Vanished and Long-Term Metrics Turned Negative”

> **Interview prompt.** “A model improved substantially in offline evaluation, passed shadow testing, and showed a +3% lift during the first two days of A/B testing. After two weeks, the lift disappeared and several long-term metrics became negative. Diagnose what happened and redesign the system.”

> **What this mock combines.** This mock asks you to reason about novelty effects, delayed labels, policy feedback, training contamination, user adaptation, creator/seller responses, marketplace equilibrium, long-term objectives, experiment validity, and why short-term offline/online wins can reverse after deployment.

Assume the interviewer says: “A new ML model significantly improved offline evaluation, passed shadow testing, and produced +3% lift in the first two days of an online experiment. After two weeks, the lift disappeared and several long-term metrics became negative. Diagnose what happened and redesign the system.” This is a much harder question than a straightforward model-debugging incident because the model may be functioning exactly as designed. The core lesson is:

**A policy changes the environment that generates its future outcomes and training data.**

The first two days tell you the effect of introducing the policy into yesterday’s world. Two weeks later you may be observing a different equilibrium: users adapt, suppliers adapt, inventory changes, social graph changes, training data changes, and perhaps even: the model itself changes. The correct investigation therefore spans causal inference, feedback loops, delayed outcomes, product behavior, and ML infrastructure.

**Do not conclude immediately that the model “overfit”.** That is only one possibility. Potential classes of explanation include: novelty/primacy effects, short-term proxy optimization, delayed negative outcomes, user fatigue, policy-induced distribution shift, training-loop contamination, creator/seller adaptation, marketplace equilibrium effects, shared-resource interference, experiment contamination, seasonality, or simply statistical noise in the initial +3%. The first task is to separate them.

**Start with the treatment-effect curve over time.** Do not look only at: Day 2: +3%. Day 14: 0%. Plot: $\tau(t) = E[Y_t|T=1]-E[Y_t|T=0]$. For example:

| Day | Treatment Effect |
|---|---|
| 1 | +3.4% |
| 2 | +3.0% |
| 3 | +2.2% |
| 5 | +1.1% |
| 7 | +0.4% |
| 10 | -0.5% |
| 14 | -1.2% |

That shape is evidence. A rapid decay from day 1 strongly suggests novelty/fatigue. A flat short-term effect but delayed long-term decline suggests objective misalignment. A sudden step around day 7 may indicate retraining, supply adaptation, or another operational change.

**Reconstruct the exact experiment timeline.** I want to know when: model version changed, training data updated, creator/seller behavior changed, experiment ramp changed, new labels matured, traffic mix changed. Suppose: Day 0: A/B starts. Day 2: +3%. Day 4: continuous-training model updates. Day 6: creator supply starts shifting. Day 8: retention labels mature. Day 10: treatment effect goes negative. That is very different from: no model update and immediate effect decay. Timeline first.

**Verify experiment integrity before product interpretation.** Check: sample-ratio mismatch, arm switching, assignment stability, logging completeness, model-version consistency, metric-definition changes. A treatment effect disappearing can be caused by experiment contamination. If control and treatment are no longer actually distinct: the measured difference naturally approaches zero.

**Check model-version pinning.** Was the experiment truly: $M_C \quad\text{vs}\quad M_T$ for two weeks? Or did continual learning make it: $M_{C,1},M_{C,2},\ldots$ versus: $M_{T,1},M_{T,2},\ldots?$ If both arms train from shared interaction logs: treatment-generated behavior can leak into the control model. Then the experiment gradually stops measuring the original treatment. This is a common hidden failure.

**Training-loop contamination.** Suppose treatment changes exposure: $`\mathrm{Policy}_T \rightarrow \mathrm{Data}_T`$. Tomorrow’s global retraining consumes: $D_C\cup D_T$. Then control model learns patterns induced by treatment. Control begins partially imitating treatment. Measured treatment lift shrinks. This does not mean the treatment stopped helping. It means the control was contaminated. For clean experiments, consider: model pinning or: arm-specific training pipelines.

**Distinguish treatment decay from control catch-up.** This distinction is crucial. Measure absolute trajectories: $Y_T(t)$ and $Y_C(t)$. If treatment stays high while control rises: control contamination/catch-up. If treatment falls while control stable: treatment degradation. If both fall: external environment or seasonality. Do not infer mechanism from treatment difference alone.

**Novelty effect.** A new ranking/UI behavior can attract attention initially. Users may explore more because the experience changed. Then novelty wears off. Signature: strong immediate lift, decay over several days, no major model/data changes. Metrics often show: more initial engagement, but diminishing repeat usage. This is especially plausible for UI/presentation changes, but also ranking diversity changes.

**Primacy or learning effect.** Opposite possibility: users need time to adapt. Treatment initially weak, later improves. Here we have early positive → later negative, so novelty/fatigue is more plausible. Still, user adaptation should be explicitly considered.

**Short-term proxy optimization.** Suppose model was trained to maximize: watch time, CTR, purchase probability, tool-completion rate. But true objective is: long-term satisfaction, retention, return-adjusted purchase, trust. Then early metrics can improve while delayed costs accumulate. Formally: $`\mathrm{Proxy}_t\uparrow`$ while: $U_{\mathrm{long}}\downarrow$. The model may be doing exactly what training asked. The objective is wrong or incomplete.

**Example: recommender over-optimizes watch time.** Treatment ranks more addictive/repetitive content. Days 1–2: watch time +3%. Over two weeks: topic diversity declines, negative feedback rises, retention falls. The issue is not inference quality. It is objective misalignment and feedback amplification.

**Example: commerce ranker over-optimizes conversion.** Treatment promotes highly persuasive products. Immediate purchase rate: +3%. Weeks later: returns +8%, complaints +5%, repeat purchase down. True utility should have included: P(return) and perhaps long-term satisfaction. Short-horizon conversion was an insufficient target.

**Example: ads system.** Treatment increases immediate advertiser/platform revenue. Over time: advertiser ROAS declines, bids/budgets fall, organic conversion suffers. Initial partial-equilibrium gain disappears after advertiser adaptation. This is a marketplace equilibrium effect.

**Delayed labels.** Some negative outcomes simply were not observable in the first two days. Examples: 7-day retention, returns, chargebacks, seller cancellations, long-term agent failures. Early A/B result used immature metrics. The platform should have marked these metrics as: pending/censored. The correct launch decision should not rely solely on immediate labels.

**Label maturity table.** For example: click: seconds. purchase: hours/days. return: weeks. retention: 7–30 days. fraud chargeback: weeks/months. If treatment affects all of these, a 2-day experiment cannot establish full utility. You need decision rules that respect label maturation.

**User fatigue.** The model may exploit a preference too aggressively. Example: user watches football. Treatment floods feed with football. Initially: engagement rises. Later: fatigue. The short-term state update is too strong or diversity too weak. Signature: category/topic concentration rises, within-session engagement may remain high initially, cross-session retention falls. Monitor: entropy, repeat exposure, hide/not-interested.

**Popularity feedback loop.** Treatment boosts already-popular items. They receive more interactions. Future training sees even more positives. Model becomes increasingly concentrated. Loop:

```math
\mathrm{Exposure} \rightarrow \mathrm{Engagement} \rightarrow \mathrm{TrainingData} \rightarrow \mathrm{MoreExposure}
```

Initial quality gains can become long-term ecosystem degradation. Monitor: creator/item concentration, catalog coverage, new-item exposure.

**Supply-side adaptation.** At Meta: creators may change content because treatment rewards certain formats. At Amazon: sellers may change price/inventory/bids. In ads: advertisers adjust budgets/bids. The treatment therefore changes the supply distribution. Two-day test mostly measures fixed supply. Two-week test includes supplier response. This is closer to equilibrium behavior.

**Social-graph feedback.** A people recommendation treatment may create new edges. Those edges then modify future candidate generation for both arms. Treatment effects propagate through the graph. Control users are no longer isolated. Individual randomization assumptions degrade over time. The longer the experiment, the more spillover can accumulate.

**Shared-resource effects.** Treatment may consume a constrained resource. Examples: inventory, ad budget, GPU capacity, fulfillment capacity. At low ramp: little interference. At larger/longer scale: resource becomes scarce. Then treatment quality falls or control gets contaminated. This often produces: early win then degradation as the system saturates.

**Inventory example.** Amazon recommendation treatment promotes fast-selling product. Early: conversion +3%. Days later: stockouts increase. Customers see unavailable substitutes. Delivery degrades. Long-term metrics turn negative. The ranking model did not account for induced demand. This is a closed-loop demand-capacity problem.

**Compute-capacity example.** New model is more expensive. At 5% ramp: latency fine. At 50%: GPU pool saturates. p99 rises. Fallback model triggers. Online quality declines. Offline evaluation remains excellent. This is why ramp-level performance must be measured.

**Treatment effect can be scale-dependent.** Define: $\tau(r)$ where r is rollout fraction. It may be $`\tau(1\%)=+3\%`$ $`\tau(25\%)=+1\%`$ $`\tau(50\%)=0`$ $`\tau(100\%)<0`$.
For marketplace/network systems, assuming constant treatment effect across scale is dangerous.

**Separate temporal decay from ramp-scale decay.** Maybe lift disappeared because time passed. Maybe because rollout increased. Plot effect by: calendar time and: ramp percentage. If degradation correlates with scale rather than duration: capacity/equilibrium interference is more likely than novelty. This is a very useful diagnostic.

**Seasonality.** If treatment started Monday and week two includes holiday/weekend shift: traffic composition changes. Randomization should protect average contemporaneous comparison, but heterogeneous treatment effects can still change aggregate lift as traffic mix changes. Analyze treatment effects by day-of-week and segment. Don't confuse traffic composition with treatment deterioration.

**Heterogeneous treatment effects.** Maybe: new users: +8%. power users: -2%. Early experiment traffic happened to contain more new users. As cohorts mature: aggregate shifts. Or treatment itself changes which users remain active. Slice by pre-treatment characteristics. Avoid slicing on post-treatment outcomes.

**Survivor bias.** Suppose treatment drives dissatisfied users away. Week-two analysis among remaining treatment users can look deceptively healthy. Always preserve intention-to-treat cohort. Do not compare only currently active users. Treatment may change the composition of survivors.

**Conditioning on post-treatment activity is dangerous.** Example: “Among users who opened the app in week two, treatment looks positive.” But treatment itself affects whether users return. This conditions on a post-treatment variable. Use original randomized cohort for causal retention analysis.

**Delayed adverse effects.** A treatment may cause: more returns, more reports, more chargebacks after initial success. Plot cumulative treatment effect: CumulativeUtility(t). Even if daily engagement remains positive, accumulated downstream cost may dominate. This is why long-horizon decision metrics are necessary.

**Shadow testing could never detect this.** Shadow testing answers: Does the new system produce valid outputs at acceptable latency? It does not change user behavior. Therefore it cannot detect: user fatigue, creator response, inventory depletion, training feedback, market equilibrium. A strong answer should explicitly state:

**shadow validates mechanics, not causal long-term product response.**

**Offline evaluation could never fully detect it either.** Offline data was generated by old policy. New model changes exposure. Then new distribution may lie outside logged support. Offline metrics estimate performance under old environment. They do not capture closed-loop equilibrium. This is the classic policy-induced distribution shift.

**Counterfactual support.** If new model strongly changes candidate exposure: historical dataset may contain little evidence for those actions. Offline estimator becomes unreliable. Controlled exploration under old policy helps, but full equilibrium still requires online deployment.

**Model training can induce self-confirmation.** Treatment promotes item i.

i gets more engagement. Nearline model retrains. i's estimated quality rises.

Treatment doubles down. If engagement was driven by exposure rather than intrinsic preference: self-reinforcing bias. Use propensity/exposure normalization and exploration.

**Measure exposure-normalized outcomes.** Instead of raw interaction count: condition on: number of impressions, position, propensity. For popularity feature: raw clicks is dangerous. Use: engagement per exposure, possibly debiased. Otherwise the system confuses: “we showed it more” with: “users like it more.”

**Explore versus exploit balance.** Treatment may reduce exploration because its offline ranking is stronger. Short-term metric rises. Long-term learning suffers because system collects less diverse data. Eventually recommendations stagnate. This is exploration debt. Need to measure: candidate coverage, propensity support, new-item learning.

**Exploration debt.** Let current policy maximize: $U_t$. But exploration generates information improving: $U_{t+1:t+H}$. A purely myopic optimizer can sacrifice future learning. Long-run objective includes value of information. This is especially relevant to dynamic recommendation/ads systems.

**Creator/seller ecosystem concentration.** Treatment may move exposure toward top performers. Short-term: higher CTR/conversion. Long-term: smaller suppliers lose incentives, content/catalog diversity falls. Users eventually see less novelty/selection. Measure: Gini/concentration, new-supplier survival, coverage. This can explain delayed ecosystem harm.

**User-state feedback.** Treatment can alter user profile representation. Suppose it shows more sports. User interacts. User embedding becomes more sports-heavy. Next ranking becomes even more sports-heavy. This is a closed-loop state update. The original model itself may remain unchanged, but dynamic user state drifts. This is a subtle source of time-dependent treatment effect.

**State reset experiment.** A useful diagnostic: take treatment users. Offline replay with their current state versus: counterfactual state from control-like behavior or earlier snapshot. If performance difference comes mainly from accumulated state, the feedback loop is state-mediated. This can guide redesign.

**Training-state feedback.** If treatment model continuously retrains: weights themselves drift. Compare checkpoints: $M_T^{\mathrm{day}1}$ versus: $M_T^{\mathrm{day}14}$. Maybe original candidate was good but continual-learning dynamics destabilized it. This is different from user-state feedback.

**Freeze-model diagnostic.** Replay week-two traffic through day-one treatment model. If quality recovers: continual training caused degradation. If not: environment/user state changed. This controlled comparison is extremely powerful.

**Freeze-environment impossible online, but replay helps.** Use logged week-two requests and states. Compare: day-one model versus: day-fourteen model. Then compare: day-one user-state snapshot where available. You cannot fully reproduce causal environment, but component isolation still helps.

**Control-arm contamination through shared features.** Even if models are pinned, shared features may be influenced by treatment. Example: global popularity feature. Treatment boosts item X. Popularity count increases globally. Control ranker consumes same popularity feature. Now control receives treatment effect. This violates experimental isolation. Very important in recommender systems.

**Treatment-aware feature contamination.** Examples: global trending, creator popularity, inventory, ad budgets, graph edges. These are shared environmental state. Control and treatment cannot remain fully independent. The experiment design must account for this if effect is material.

**Graph experiment interference.** For social systems: $Y_i(T_i,T_{\mathrm{neighbors}})$ rather than $Y_i(T_i)$. As treatment-created connections accumulate: interference increases over time. Therefore two-day user-level A/B can look valid while two-week estimate becomes contaminated. Possible redesign: cluster/ego-cluster randomization.

**Marketplace experiment interference.** For ads: shared campaign budget. For Amazon: shared inventory. For fulfillment: shared FC queue. These shared resources create treatment externalities. Potential redesign: virtual budget split, regional/category clusters, switchbacks, capacity isolation.

**Capacity carryover.** Switchbacks are not automatically sufficient. If treatment overloads queue: control block inherits congestion. Need block length/washout longer than system memory. For inventory, stock depletion may persist for days. Randomization unit must reflect persistence.

**Diagnose novelty versus feedback loop.** Novelty signature: effect decays even with fixed state/model, minimal ecosystem changes, often directly tied to user-facing novelty. Feedback-loop signature: exposure concentration/state divergence grows over time, model/user embeddings drift, supplier behavior changes. These mechanisms imply different redesigns.

**Diagnose objective mismatch.** Look for: short-term primary metric remains positive while: delayed satisfaction/retention negative. Then training objective likely incomplete. If even short-term metric itself decays, novelty or environment adaptation is more likely. This distinction helps prioritize.

**Diagnose capacity/resource effect.** Correlate degradation with: traffic ramp, latency, fallback rate, inventory stockout, budget utilization, FC queue. If product lift falls as resource saturation rises: the model may remain good but system economics changed.

**Diagnose experiment contamination.** Measure: control/treatment model-output distance over time. If $D(M_C,M_T)$ shrinks because control retrains on treatment data: contamination. Also inspect shared feature distributions across arms.

**Diagnose supply adaptation.** Track supplier/creator behavior: posting rate, bid changes, price, inventory, content type. If treatment causes systematic changes: two-week outcome includes second-order response. This may be exactly the true launch effect and must not be “corrected away.”

**Long-term objective redesign.** Suppose current score is $U_{\mathrm{short}}$. Need augment with:

```math
U = U_{\mathrm{short}} + \lambda U_{\mathrm{long}} - \mu \mathrm{Harm}_{\mathrm{delayed}}
```

For recommendation: retention, negative feedback, diversity. For commerce: returns, cancellations. For ads: advertiser ROI. For agent systems: verified long-horizon task success.

**Multi-task model for delayed outcomes.** Predict:

```math
p_{\mathrm{click}}, p_{\mathrm{purchase}}, p_{\mathrm{return}}, p_{\mathrm{retention}}, p_{\mathrm{report}}
```

Then decision policy combines them. Sparse delayed heads benefit from shared representation with abundant immediate labels. This is better than forcing one short-term target to stand in for all outcomes.

**But weighting objectives is not enough.** Suppose feedback loop comes from exposure concentration. Even with long-term labels, training data may still be policy biased. Need: exploration, propensity logging, exposure-normalized features. Objective fix alone doesn't solve causal identifiability.

**Add regularization against policy drift.** For continual updates, constrain new policy relative to prior:

```math
D_{\mathrm{KL}}(\pi_{\mathrm{new}}\|\pi_{\mathrm{old}})\le\delta
```

Or constrain top-K overlap / prediction drift. This slows self-reinforcing runaway. Use when fast adaptation is desired but unstable.

**Exposure constraints.** Could cap: per-item/creator exposure concentration, topic repetition, ad frequency. These are policy-level guardrails. Do not require model to learn every ecosystem constraint implicitly. Explicit constraints can stabilize dynamics.

**Diversity as dynamic-system stabilizer.** Diversity isn't only UX. It also prevents the data-generation process from collapsing onto narrow support. A diverse policy collects broader feedback. This improves future learning. So diversity can serve: product quality and: system identification.

**Exploration floor.** Maintain a small exploration rate: $\epsilon>0$. Even as model improves. This preserves support for: new candidates, alternative interests, counterfactual evaluation. Too little exploration may produce excellent immediate exploitation and bad long-term learning.

**Replay mixture in continual training.** If nearline learner trains only on recent treatment-generated data: feedback bias amplifies. Use:

```math
D_t = \alpha D_{\mathrm{recent}} + (1-\alpha)D_{\mathrm{anchor}}
```

Anchor/historical replay stabilizes. But historical data still reflects old policy. Controlled exploration remains useful.

**Frozen anchor evaluation.** Every incremental model evaluates against fixed historical/representative anchor set. If recent metric improves but anchor performance degrades: possible catastrophic specialization. Also use fresh eval because anchor alone can become stale. Need both: stability and: adaptation.

**Long-term holdouts.** Maintain a small cohort that remains on older policy for extended periods. This can estimate cumulative effect of many updates. But long-lived holdouts can become behaviorally distinct. Still, for ecosystem/retention effects they provide useful evidence.

**Cohort-level analysis.** Instead of only daily aggregate: follow users assigned on day 0 for: 1d, 7d, 14d, 30d. Measure: retention, satisfaction, purchase quality. This separates treatment aging from changing incoming traffic.

**Delayed launch gates.** For changes likely to affect long-term behavior, require: short-term positive metrics and: matured long-term non-inferiority. Do not launch globally after 48h based solely on proxy. Risk tier the release. Low-risk UI tweak may need less. Core recommendation objective change needs more.

**Ramp schedule should allow equilibrium observation.** Instead of: 1% → 50% in 48 hours, perhaps: 1% → 5% → 10% → 25% with enough time to observe: feedback, capacity, supplier response. This is slower but appropriate for systems with endogenous environment. The right schedule depends on reaction timescale.

**Reaction timescale.** Ask: how quickly can the environment respond? Users: hours/days. creators: days/weeks. advertisers: hours/days. inventory: minutes/days. social graph: days/weeks. Training loop: hours. Experiment duration should exceed dominant feedback timescale.

**Release criteria should include equilibrium-sensitive metrics.** Examples: creator concentration, inventory depletion, advertiser ROAS, topic entropy, FC utilization, new-item coverage. These are early indicators of long-run collapse. Do not wait for retention to turn negative before noticing.

**Leading versus lagging metrics.** Lagging: 30-day retention. Leading: negative feedback, exposure concentration, session fatigue, supplier participation. A strong monitoring system uses leading indicators to predict long-term risk. But validates them historically against true lagging outcomes.

**Counterfactual simulation.** For resource/marketplace systems: simulate treatment at higher scale. Examples: inventory demand, ad-budget depletion, FC queueing. This won't capture all human adaptation. But can identify obvious nonlinear capacity issues before large ramp. Use simulation as screen, not proof.

**Agent/model-system analogue.** Imagine an agent model initially solves more tasks. Over time: users rely on it for harder tasks, tool usage grows, environment changes. Success rate falls. This is workload endogeneity. The model changes the distribution of requests it receives. System design should account for user adaptation, not just static benchmark quality.

**OpenAI/Anthropic analogue: reasoning-budget drift.** A new model makes users ask more difficult questions. Initial quality measured on old traffic is high. Two weeks later request difficulty increases. Aggregate success falls. Need normalize by task difficulty or compare controlled cohorts. This is another form of endogenous demand.

**DeepMind/research-system analogue.** A new research platform accelerates experiments. Researchers start running much larger experiments. Median job latency worsens. The platform improvement changed workload distribution. You must distinguish: capacity regression from: success-induced demand growth. Same systems principle.

**Statistical explanation: regression to the mean.** Initial +3% may have been an overestimate from noise. Even with proper randomized test, early estimate has high variance. If team peeked and became excited at day 2: selection bias. Repeated checking and stopping on positive early signal inflates expected observed lift. Use sequentially valid inference.

**Winner's curse in experimentation.** If hundreds of experiments run and you promote those showing early +3%: those selected effects are upward biased. Longer-run estimates shrink. This can look like “models decay” when it is statistical selection. Require: proper power, predeclared duration, confirmation.

**Confidence interval trajectory.** Maybe day 2 estimate $`+3\%\pm4\%`$. Not strong evidence. Day 14: $`-0.5\%\pm0.3\%`$. Then there was never robust evidence of gain. Always look at uncertainty, not just point estimate.

**Sequential testing.** If continuously monitoring, use: confidence sequences, alpha spending, group sequential methods. Otherwise early stopping on positive spikes creates false wins. This belongs in the diagnosis.

**Diagnose metric definition changes.** Could long-term metric pipeline have matured/corrected and changed denominator. Verify: same metric version, same attribution windows. Especially for purchases/returns/ads. A metric-pipeline change can look like model decay.

**Cross-arm logging asymmetry.** Treatment may log more events initially but later instrumentation behavior differs. Check A/A-like invariant metrics. Sample ratio. Request counts. Causal analysis depends on measurement integrity.

**Redesign experiment architecture: pin what you're testing.** If testing model $M_T$: pin it. Do not let hidden online retraining mutate treatment unless continual learning is itself the experimental unit. Similarly pin: index, feature definitions, slate policy as appropriate. Define release bundle precisely.

**If continual learning is part of treatment.** Then treatment should be:

```math
\mathrm{Policy}_T=\lbrace \text{initial model + update algorithm}\rbrace
```

Control has its own update algorithm. Do not compare one static model to a moving system without acknowledging it. The update rule is part of treatment.

**Arm-specific training.** For a pure continual-learning experiment: train treatment on treatment data. Control on control data. This preserves causal separation better. But doubles training cost and data fragmentation. Use for important experiments.

**Shared-environment interference remains.** Even arm-specific models cannot isolate: inventory, social graph, creator supply, budgets. For those, randomization unit must change. This is why experimentation and system architecture are coupled.

**Cluster experiments.** For social graph: graph clusters. For fulfillment: FC/region. For marketplace: region/category/seller cluster. These reduce spillovers. Trade-off: far fewer independent units, lower statistical power. Use only when interference materially biases user-level tests.

**Switchbacks.** Appropriate for time-varying shared systems: auction policy, routing, fulfillment. Randomize policy by time block. Need carryover handling. Not ideal for persistent user-state changes or graph edges. Choose method based on mechanism.

**Rebuild the objective around causal long-term value.** Instead of $\mathrm{score}=\mathrm{pCTR}$, consider: $\mathrm{score}= E[\mathrm{LongTermUtility}|x,a]$. This is difficult because long-term labels sparse/delayed. Use: multi-task learning, causal experiments, surrogate validation. Do not pretend a perfect long-term label exists.

**Validate short-term proxies.** For proxy P and long-term outcome L: measure historically/experimentally: Corr(P,L) and ideally: causal relationship under interventions. A proxy can become invalid as the policy changes. This is Goodhart's law in system form.

**Proxy drift.** Suppose watch time historically correlated with satisfaction. New model discovers exploit: repetitive cliffhanger content. Watch time rises but satisfaction falls. The proxy's relationship to true utility has changed. This is not merely data drift. It is optimization-induced proxy breakdown.

**Constrained optimization.** Instead of maximizing proxy alone: $\max E[\mathrm{WatchTime}]$ subject to $\mathrm{ReportRate}\le c_1$, $\mathrm{TopicConcentration}\le c_2$, $\mathrm{Retention}\ge c_3$. Constraints can protect against known failure modes. This is often safer than one weighted scalar when some harms should not be traded freely.

**Reward regularization.** For learned policy: add penalties for: excess repetition, negative feedback, policy divergence. But penalties must correspond to real product goals. Do not add arbitrary regularizers merely to stabilize.

**Rate-limit adaptation.** Fast model/user-state updates can overreact. Use: bounded state deltas, decay, hysteresis. For example:

```math
z_{t+1} = (1-\alpha)z_t+\alpha \Delta_t
```

with small $\alpha$. This reduces oscillation.

**Periodic rebase.** For continual learners: nearline updates continuously. Periodically retrain on: larger, clean, mature dataset. Then restart nearline updates. This prevents cumulative feedback/optimizer drift. The same pattern discussed earlier becomes important here.

**Freeze high-blast-radius components.** Let: session state update fast. global ranker slower. This localizes adaptation. If rapid global retraining caused feedback collapse, shift freshness into per-user/item state rather than global weights. Again:

**fast-changing information belongs in state before it belongs in global parameters.**

**Exploration with safety floor.** Keep small randomized traffic to estimate: alternative candidate quality, policy bias, incrementality. This helps detect when current model's positive feedback is artificial. Without exploration, the system cannot tell what it stopped showing.

**Off-policy evaluation.** Use IPS/SNIPS/DR for screening when propensities available. But if treatment changes marketplace equilibrium or user state over weeks: one-step OPE is insufficient. Offline estimators cannot fully model endogenous long-term environment changes. Use them as support, not replacement for long experiments.

**Monitor policy divergence.** Track: top-K overlap, KL of exposure distribution, item/creator concentration. If treatment drifts farther from control over time: that supports a feedback-loop hypothesis. If exposure distribution stable but outcome decays: novelty/user adaptation more likely.

**Monitor state divergence.** For same pre-treatment user cohorts compare: user embedding norm/distribution, interest entropy, session state. If treatment causes progressively more polarized representations: state feedback is likely. This is an advanced but useful diagnostic.

**Monitor supplier response.** At Meta: creator posting volume/content mix. At Amazon: seller price/inventory. At ads: bids/budgets. If those begin changing around day 5: treatment entered second-order equilibrium. The system needs marketplace-aware evaluation.

**Monitor capacity response.** Track: GPU saturation, feature-store QPS, inventory depletion, FC queue. If degradation aligns with resource pressure: architecture/capacity issue, not necessarily ML objective. This may require resource-aware routing or capacity planning.

**Example full diagnosis — recommendation.** Suppose: offline NDCG +6%. Day 1 watch time +3%. By day 14 retention -1.5%. Investigation finds: treatment increases recommendation concentration. Users watch more initially. Session embeddings become progressively narrower. Nearline training consumes treatment-biased interactions. Exploration falls because model confidence rises. Topic entropy declines 35%. Negative feedback rises by day 5. This is a self-reinforcing short-term-objective failure. Redesign: long-term/negative-feedback heads, diversity/exposure constraints, exploration floor, slower global updates, replay, longer experiment gates.

**Example full diagnosis — Amazon.** New recommendation model increases purchase rate +3%. By week two: return rate +6%, stockout rate +8%, delivery promise worsens. Treatment aggressively promotes high-converting products. Demand depletes local inventory. Fulfillment routes shift farther. Delivery slows. Users return more substitute products. Here the model's local conversion objective ignored inventory/fulfillment externalities. Redesign: return-adjusted utility, inventory/delivery features, capacity-aware ranking, marketplace-sensitive experimentation.

**Example full diagnosis — ads.** New auction model raises revenue +3%. After two weeks: advertiser ROAS falls, budgets shrink, overall revenue negative. Initial allocation extracted more spend from existing bids. Advertisers adapted by reducing bids/budgets. Short-term test captured partial equilibrium only. Redesign: advertiser long-term value metric, longer marketplace experiment, budget/auction simulations, equilibrium-aware rollout.

**Example full diagnosis — OpenAI routing.** New router improves task success +3% and routes more traffic to large model. After two weeks: queueing rises, latency worsens, fallbacks increase, user task mix becomes harder. Observed success declines. The router ignored capacity externality. Redesign score:

```math
E[\mathrm{Success}] - \lambda \mathrm{Cost} - \mu \mathrm{Latency} - \nu \mathrm{ResourceDemand}
```

Use shadow prices/capacity-aware routing.

**Example full diagnosis — agent system.** New agent plans more aggressively. Early task completion +3%. Over longer horizon: more irreversible tool errors, higher user correction rate. Offline benchmark did not model real environment mutation. Redesign: state verification, prepare-authorize-commit, long-horizon task metrics, environment-grounded evaluation. This shows why short-horizon eval can miss trajectory risk.

**What should have prevented premature rollout?** Before experiment: offline temporal/counterfactual checks. During experiment: predeclared minimum duration, mature delayed metrics, sequentially valid statistics. At rollout: progressive ramps, leading ecosystem/resource guardrails. After deployment: long-term holdouts and continual monitoring. The defense is layered.

**Strong debugging sequence.** A senior response would investigate in roughly this order: First, validate experiment and metric integrity. Second, plot absolute and relative outcomes over time and ramp size. Third, identify any model/training/config changes. Fourth, inspect user-state and exposure distributions. Fifth, inspect shared-resource/supplier changes. Sixth, inspect delayed outcomes and long-term objective alignment. Seventh, redesign objective/training/experiment based on identified mechanism. This avoids jumping directly to “retrain with more data.”

**Why “train on the latest two weeks” can make it worse.** If treatment generated biased data: training more heavily on it reinforces policy feedback. You are fitting the consequences of your own policy. Need: exposure-aware learning, exploration, historical anchors. Recent does not automatically mean better.

**Why rollback may temporarily help.** Returning to old policy can restore broader exposure or lower resource load. But accumulated state may persist: user embeddings, inventory depletion, social edges. Rollback is not always instantaneous reversal. Need rollback plan for stateful effects. This is a subtle operational point.

**Stateful rollback.** If treatment altered user-state schema or representations: restoring old model may consume treatment-mutated state. Could require: state versioning, reconstruction, decay/reset. Similarly ads budgets and inventory cannot be “rolled back.” Some externalities are irreversible. This should influence launch conservatism.

**Reversibility as release-risk dimension.** A UI change: easy rollback. A model that creates social edges or drains inventory: less reversible. An agent that sends payments: potentially irreversible. Riskier, irreversible policies need stronger pre-launch validation and slower ramps. This principle generalizes across companies.

**Strong 5-minute answer.** A strong answer would sound like: “I would not assume the model itself degraded. The pattern—strong early lift followed by decay and negative long-term metrics—suggests either an initially noisy/novelty-driven effect, delayed objective mismatch, or a policy-induced feedback/equilibrium change. I would first validate experiment integrity and plot treatment and control outcomes separately over both time and ramp percentage.” Then: “I would verify whether the experimental release remained fixed. If control and treatment models were continually retrained on shared logs, treatment-generated data may have contaminated control and caused apparent lift decay. Even with pinned models, shared features such as popularity, inventory, ad budgets or graph edges can create cross-arm interference, so I would inspect exposure distributions and shared-state evolution.” Then: “Next I would distinguish short-term proxy failure from environmental adaptation. If click/watch/purchase remains positive but retention, returns or reports turn negative as labels mature, the training objective is incomplete. If exposure concentration, user-state polarization, creator/seller behavior, inventory or compute utilization change over time, then the policy is moving the system toward a new equilibrium.” Then: “The redesign would separate fast state from slower global updates, add mature long-term and negative-outcome heads, preserve an exploration floor, use replay/anchor data, constrain rapid policy drift and include explicit ecosystem or capacity guardrails. For systems with material interference I would also redesign the experiment unit—graph clusters, budget splits, regional clusters or switchbacks—rather than relying blindly on user-level A/B.” Finally: “I would require longer progressive ramps and non-inferiority on mature long-term metrics before full launch. Offline and shadow evaluation prove that the model can score requests correctly in yesterday's environment; they do not prove that the closed-loop system remains good after users, suppliers, budgets, inventory, model state and traffic adapt to the policy.”

That is the conceptual core. 

**What separates a senior answer.** A medium answer says: “The model overfit or users got bored; retrain with newer data.” A senior answer separates statistical early-win bias from genuine temporal treatment decay; checks whether the control was contaminated by shared training data; recognizes that shared features, budgets, graph edges, inventory and capacity can violate A/B independence; distinguishes proxy misalignment from user/supplier adaptation; treats the policy as a dynamical system that changes its own future data; understands that rollback may not undo accumulated state; and redesigns both the learning objective and the experiment architecture rather than merely retraining on recent logs.

### Expert check: Mock 4 (lift that vanishes, then turns negative)

**Extrapolate the decay, and remember that launches are selected.** The mock's daily effects fit a decaying novelty term plus a constant: $\tau(t)\approx6.65e^{-t/7.8}-2.34$ (percent). The constant, the long-run effect implied by the curve, is about $`-2.3\%`$. This is an extrapolation from two weeks and needs a long-term holdout to confirm, but it shows why a two-day read of +3% was misleading. A second bias acts on every launched experiment. If true effects are spread around zero with a standard deviation of 0.5% and each test has a standard error of 0.5%, the 8% of experiments that clear $z>1.96$ report an average effect of 1.30% whose true value is 0.65%: selection doubles the reported gain. The sum of launched effects therefore overstates the realized total, which is the mock's question in another form (Chapter 96, Q1 and Q7, "Long-term effects and surrogates").

**Rubric: what fails the bar.** A candidate fails who reads the day-2 effect as the launch effect, ignores retraining on mixed treatment and control data, compares launched estimates with realized growth without correcting for selection, or stops the test as soon as it is significant. A candidate passes who plots the effect over time, separates novelty from contamination and control catch-up, keeps long-term holdouts, and shrinks launched estimates before adding them up.

## Mock 5 — “A 200B Model Trains Correctly on 64 GPUs, but 1,024 GPUs Gives Only 2.5× Throughput Instead of 16×. Diagnose and Redesign It.”

> **Interview prompt.** “You have a 200B-parameter model that trains correctly on 64 GPUs, but scaling to 1,024 GPUs gives only 2.5× throughput instead of 16× . Diagnose and redesign the distributed training stack.”

> **What this mock combines.** This mock requires explicit reasoning about data/tensor/pipeline/expert/context parallelism, communication overlap, gradient buckets, stragglers, topology, activation checkpointing, optimizer/state sharding, input pipelines, collective contention, pipeline bubbles, checkpointing, and how to distinguish compute-bound from communication-bound scaling failures.

Assume the interviewer says: “We have a 200-billion-parameter Transformer. Training works correctly on 64 GPUs. We scale to 1,024 GPUs, but throughput improves only 2.5× rather than roughly 16×. GPU utilization is inconsistent across ranks. Diagnose the problem and redesign the distributed training stack.” This is not primarily a PyTorch question. The core issue is:

**adding accelerators only helps if additional communication, synchronization, bubbles, I/O, and imbalance remain small relative to useful compute.**

Going from $64\rightarrow1024$ is a: $16\times$ increase in GPU count. Observed throughput: $2.5\times$. Therefore parallel scaling efficiency is only $`\eta = \frac{2.5}{16} \approx15.6\%`$. That is catastrophically poor.

**First clarify strong versus weak scaling.** This is the first thing I would establish in the interview. Strong scaling: same total workload/global batch, more GPUs. Weak scaling: increase workload with GPU count, ideally keeping work/GPU approximately constant. If global batch is fixed: $B_{\mathrm{global}}=\mathrm{constant}$, then per-GPU microbatch eventually becomes tiny and communication dominates. If global batch scales with GPUs: $B_{\mathrm{global}}\propto N_{\mathrm{GPU}}$, throughput should scale much better, but optimization semantics change. So I would say: “Before diagnosing the 2.5× number, I need to know whether we are strong-scaling a fixed global batch or weak-scaling the workload. For a 16× cluster expansion, a fixed batch can naturally expose insufficient compute per rank, whereas poor weak scaling indicates a deeper systems problem.” Then continue under both possibilities.

**Write the step-time decomposition.** Training step time is roughly:

```math
T_{\mathrm{step}} = T_{\mathrm{compute}} + T_{\mathrm{comm}, \mathrm{exposed}} + T_{\mathrm{pipelineBubble}} + T_{\mathrm{input}} + T_{\mathrm{sync}} + T_{\mathrm{checkpoint}/\mathrm{amortized}} + T_{\mathrm{straggler}}
```

Some communication overlaps compute. So more precisely:

```math
T_{\mathrm{step}} \approx T_{\mathrm{compute}} + T_{\mathrm{comm}}-T_{\mathrm{overlap}} + T_{\mathrm{bubble}} + T_{\mathrm{input}} + T_{\mathrm{straggler}}
```

The diagnosis is to determine which terms grew when going from 64 to 1,024 GPUs.

**Do not start by changing the parallelism configuration randomly.** First profile. For both 64-GPU and 1,024-GPU runs collect: GPU kernel timeline, collective timeline, per-rank step time, SM utilization, HBM bandwidth, network bandwidth, data-loader wait, pipeline-stage idle time, all-reduce/all-gather/reduce-scatter durations. Then compare normalized traces. The question is:

**Where did the additional wall-clock time appear?**

**Measure MFU, but don't stop there.** Model FLOP utilization:

```math
\mathrm{MFU} = \frac{\text{achieved model FLOPs/s}} {\text{peak accelerator FLOPs/s}}
```

Suppose: 64 GPUs: $`\mathrm{MFU}=45\%`$. Then 1,024 GPUs at 2.5 times the throughput give $`\mathrm{MFU}=45\%\times2.5/16\approx7\%`$. *(Corrected in this edition: the handbook wrote 8%, which does not follow from its own 2.5× speedup.)* That confirms scaling collapse. But MFU does not tell you why. Need phase breakdown.

**The four main scaling suspects.** For this problem, I would initially rank:

1. communication growth;
2. insufficient per-rank compute / pipeline bubbles;
3. topology mismatch or stragglers;
4. input/checkpoint/storage bottlenecks.

Then investigate parallelism-specific problems.

**Start from the parallelism decomposition.** For a dense Transformer: $N = \mathrm{DP} \times \mathrm{TP} \times \mathrm{PP} \times \mathrm{CP}$. Where: DP = data parallelism, TP = tensor parallelism, PP = pipeline parallelism, CP = context/sequence parallelism. For MoE we may additionally have EP expert parallelism. For a 200B dense model, pure DDP is unlikely to be optimal.

**Why pure data parallelism is bad here.** Each replica has all parameters. 200B BF16 weights alone: $200B\times2B = 400\mathrm{GB}$. That does not fit on one 80GB GPU. Optimizer state adds far more. So some combination of: tensor/pipeline sharding and/or: FSDP/ZeRO is mandatory.

**Persistent-state memory arithmetic.** Very rough Adam-style training memory can easily be on the order of 16-18 bytes/parameter depending representation and implementation. For $P=200B$, persistent state may be approximately 3.2-3.6TB. Before activations, temporary buffers, communication buckets, CUDA context, fragmentation. This explains why state partitioning matters.

**Possible 64-GPU layout.** Illustrative: $\mathrm{TP}=8, \quad \mathrm{PP}=8, \quad \mathrm{DP}=1$. Then $8\times8=64$. This may fit and perform reasonably because most communication occurs inside a relatively compact topology. Now someone scales to 1,024 by setting: $\mathrm{DP}=16$. Configuration: $\mathrm{TP}8\times \mathrm{PP}8\times \mathrm{DP}16$. This looks mathematically natural. But now every optimizer step requires synchronization across 16 replicas for every model shard. If mapped poorly across racks, communication can explode.

**Data-parallel communication.** Standard DDP all-reduces gradients. Total gradient volume is approximately proportional to model parameter size represented on each DP rank. Even when tensor/pipeline partitioned, each corresponding shard across DP replicas must synchronize. For shard size S, ring all-reduce communication per rank is approximately $2\frac{D-1}{D}S$. As $D\rightarrow\infty$, per-rank byte volume approaches: 2S. So bandwidth cost does not vanish with more GPUs. Meanwhile compute per GPU may shrink. Therefore communication/computation ratio worsens.

**Why 16× more DP can fail.** If per-GPU work stays fixed, communication may be tolerable. But if you're strong-scaling fixed global batch: microbatch per rank falls. Compute $T_{\mathrm{compute}}\downarrow$ while communication volume per step remains substantial. Then:

```math
\frac{T_{\mathrm{comm}}}{T_{\mathrm{compute}}} \uparrow
```

Eventually network dominates. This is one of the most likely explanations.

**Gradient accumulation can restore compute-to-communication ratio.** Instead of synchronizing every microbatch, accumulate: K microbatches locally. Only synchronize on final backward. Effective global batch:

```math
B_{\mathrm{global}} = B_{\mu} \times K \times \mathrm{DP}
```

For intermediate accumulation steps, use: no_sync()-like semantics. This reduces communication frequency. But global batch changes unless microbatch adjusted. Optimization implications must be considered.

**The batch-size limit matters.** You cannot increase global batch indefinitely. Optimization quality may degrade beyond critical batch size. So there is an algorithmic ceiling on useful data-parallel scaling. This is crucial:

**distributed scaling is ultimately limited by how much statistically useful parallel work exists.**

If you're beyond the model's useful global batch, adding DP is not free. Then use more model/context parallelism rather than blindly increasing DP.

**Gradient buckets.** DDP does not wait for all gradients before communicating. Parameters are grouped into buckets. When gradients for a bucket are ready: all-reduce can start. Meanwhile backward continues for earlier layers. Timeline:

```text
Backward Layer L
      |
Grad bucket ready
      |
      +---- AllReduce bucket ---->
      |
Backward Layer L-1
      |
Next bucket ready
      +---- AllReduce ----------->
```

This is communication-computation overlap.

**Bucket size trade-off.** Too small: many collectives, high launch/latency overhead. Too large: bucket becomes ready late, less overlap. Need tune bucket size empirically. For large models, tens to hundreds of MB can be plausible depending framework/topology. Do not memorize a universal value.

**Diagnose overlap directly.** Trace: backward compute and: NCCL collectives. If collectives occur mostly after backward ends: overlap is poor. Potential causes: bad bucket ordering, huge buckets, unused parameters/dynamic graph behavior, framework synchronization. A 1,024-GPU job can become communication-bound even when raw network bandwidth looks adequate because overlap disappeared.

**Tensor parallelism.** For large linear layer: $Y=\mathrm{XW}$. Partition W across GPUs. Each GPU computes a slice. But TP requires frequent communication inside layers: all-reduce, all-gather, reduce-scatter. TP therefore needs extremely fast interconnect. Typically keep TP group within: NVLink/NVSwitch domain when possible. Never casually stretch high-frequency TP collectives across slow cross-rack fabric.

**Topology mapping can destroy performance.** Logical parallel groups must map to physical topology. Preferred principle: highest-frequency communication stays on fastest links. Usually: TP: within node/NVSwitch island. EP: often high-bandwidth local/fabric grouping. PP: neighboring high-bandwidth nodes. DP: can tolerate broader fabric somewhat better because communication less frequent and more overlap-friendly. A bad placement such as TP8 across eight racks can devastate scaling.

**Ask where the groups are physically placed.** This is a strong interview move. For each: TP group, PP group, DP group, ask: same GPU island? same node? same rack? cross-rack? Then compare communication frequency and message size. Parallelism is not only algebra: $\mathrm{TP}\times \mathrm{PP}\times \mathrm{DP}$. It is a topology-placement problem.

**Pipeline parallelism.** Split transformer layers among stages. For P stages and m microbatches, simple pipeline efficiency is approximately:

```math
\eta_{\mathrm{pipe}} \approx \frac{m}{m+P-1}
```

Example $P=16, m=16$ gives $`\frac{16}{31} \approx51.6\%`$. Almost half the pipeline capacity is lost to bubbles.

**Pipeline scaling mistake.** Suppose someone scaled: PP: 8 → 32 without increasing microbatches. Pipeline bubbles can explode. For $P=32, m=16:$ $`\eta = \frac{16}{47} \approx34\%`$.
Terrible. So inspect: pipeline stage count, microbatch count, schedule.

**Increase microbatches to reduce bubble.** If $P=16,m=128:$

```math
\eta = \frac{128}{143} \approx89.5\text{ percent}
```

Better. But more microbatches may affect: memory, kernel efficiency, optimizer semantics. Use schedules such as: 1F1B or interleaved pipeline to reduce idle time.

**Pipeline stage imbalance.** Even with enough microbatches: one slow stage determines pipeline throughput. Suppose stage times: $[20,20,20,35,20,...]\mathrm{ms}$. Throughput follows roughly 35ms bottleneck. Other stages idle. Causes: unequal layer assignment, embedding/output layers, MoE blocks, activation size differences. Partition by measured compute/memory, not merely equal number of layers.

**Virtual pipeline stages.** Interleaving multiple chunks per physical stage can reduce bubbles. Instead of one contiguous block per GPU stage, assign multiple model chunks. This improves pipeline utilization but increases schedule complexity and communication. Use if profiling shows bubble-dominated PP.

**Context parallelism.** For long sequences, partition sequence dimension. Useful because activation memory scales strongly with sequence length. Attention communication then occurs across CP group. If context length is modest, CP may add unnecessary communication. Only use CP when long-context memory/compute justify it. Again: parallelism dimensions should solve actual constraints.

**Sequence parallelism inside TP.** Some frameworks shard activation computations such as LayerNorm/dropout dimensions across TP ranks. This reduces activation memory and sometimes communication. But implementation/version compatibility matters. It is not the same as context parallelism across attention sequence. Know the distinction.

**FSDP/ZeRO.** ZeRO stages conceptually partition: optimizer state, then gradients, then parameters. ZeRO-3/FSDP full sharding can dramatically reduce memory. But they introduce: parameter all-gather before computation, reduce-scatter after gradients. At large scale this can become network-heavy. Memory savings are not free.

**FSDP scaling failure.** Suppose 64-GPU job had enough memory with TP/PP. At 1,024 GPUs someone enables aggressive full sharding to “scale better.” Now each layer triggers all-gather across too-large group. Communication dominates. Rule:

**use sharding group size deliberately; don't necessarily shard across all 1,024 GPUs.**

Hybrid sharding can be much better.

**Hybrid sharding.** For example: shard model state within groups of: 8 or 16 GPUs. Replicate across larger DP groups. This trades: some memory replication for: less cross-rack communication. If memory permits, hybrid sharding often scales better than global FSDP.

**Reduce-scatter + all-gather versus all-reduce.** FSDP-like training often uses: reduce-scatter gradients, all-gather parameters. These can have better memory semantics than full all-reduce. But communication timing becomes layer-sensitive. Prefetching and overlap are critical. Trace whether all-gathers block forward compute.

**Prefetch next layer parameters.** During computation of layer l: all-gather layer l+1 parameters. Similarly backward prefetch. Ideal: $T_{\mathrm{comm}}$ mostly hidden under $T_{\mathrm{compute}}$. If parameter gathers serialize before every layer: performance collapses.

**Activation checkpointing.** Activation checkpointing saves memory by not storing some activations. Backward recomputes them. Memory ↓ compute ↑. For a memory-bound 64-GPU run, checkpointing may be necessary. At 1,024 GPUs, memory pressure per GPU may decrease enough that overly aggressive checkpointing becomes unnecessary. If you keep recomputing everything, you may waste compute. Retune checkpoint granularity after changing parallelism.

**Don't assume more GPUs means less memory automatically.** TP/PP/DP choices determine per-rank state. If you increase DP only: model shard per rank stays same. Activation memory may also stay similar. So 16× more GPUs does not necessarily reduce per-GPU memory. This is why blindly expecting to disable checkpointing may be wrong. Measure.

**Input pipeline.** At 64 GPUs: dataset loader may supply enough batches. At 1,024: aggregate required throughput is 16× higher under weak scaling. If storage delivers only 3× more data: GPUs starve. Classic signature: low utilization, gaps before forward pass, data-loader queues empty.

**Input arithmetic.** Suppose each GPU consumes: 5 GB/s of prepared training data equivalent. At 64 320GB/s. At 1,024 5.12TB/s. Centralized object-store access may not sustain that. Need: local caching, dataset sharding, large sequential reads, prefetch.

**Data locality.** Use: object store → node-local NVMe cache → workers. Avoid repeated remote reads. Dataset shards should be assigned so ranks do not all request same objects simultaneously. Random access at global scale can create metadata and network bottlenecks.

**Tokenization and preprocessing.** If tokenization occurs online on CPUs, 1,024 GPUs may outrun CPU preprocessing. Prefer: pretokenized datasets for large-scale pretraining. If dynamic augmentation necessary: parallel CPU pipeline, pinned memory, deep prefetch queues. Again, accelerator starvation can masquerade as distributed-training inefficiency.

**Data-loader imbalance.** One rank receives unusually expensive examples. All ranks synchronize at collective. Fast ranks wait for slow rank. Step time follows maximum: $T_{\mathrm{step}} \approx \max_i T_i$. At 1,024 ranks, probability of at least one straggler grows. Tail behavior matters.

**Straggler amplification.** Suppose each rank independently has 0.1% chance of severe delay in a step. With 64 ranks: rough chance any straggler: $`1-(0.999)^{64} \approx6.2\%`$. With 1,024 $`1-(0.999)^{1024} \approx64\%`$. This illustrates why rare host problems become common at scale. Not a perfect independence model, but the principle is critical.

**Per-rank timing histogram.** Do not look only at average step time. Plot: compute time by rank, collective wait time, data wait. If a few ranks are systematically slow: hardware/locality issue. If all ranks spend similar time in collectives: global communication bottleneck. This distinction matters.

**Slow GPU / thermal throttling.** One GPU with reduced clocks can slow a synchronized group. Inspect: clock, power, temperature, ECC, Xid errors. At 1,024 GPUs, hardware heterogeneity is no longer rare. Automated health detection and quarantine matter.

**Bad NIC or link.** A rank with degraded network can stall collective. NCCL timeout later may be symptom, not root cause. Inspect: per-link throughput, retries, corrected errors, topology. A single degraded link can poison a group.

**NCCL timeout is often the victim.** If rank 317 is delayed because of data loader stall: other ranks enter collective and wait. Eventually NCCL times out. The log shows NCCL. But root cause is rank 317 never arrived. Strong debugging question:

**Did ranks arrive late to the collective, or did the collective transfer itself run slowly?**

These are different failures.

**Measure arrival skew.** For each collective: record timestamp each rank enters. If $\max t_{\mathrm{enter}}-\min t_{\mathrm{enter}}$ is large: compute/input imbalance. If arrival nearly synchronized but collective duration huge: network/collective bottleneck. This is one of the cleanest distributed-debugging techniques.

**Collective algorithm choice.** All-reduce implementations may use: ring, tree, hierarchical algorithms. Optimal choice depends on: message size, topology, rank count. At 1,024 GPUs, hierarchical collectives often matter: intra-node aggregation then: inter-node then: broadcast/reduce. Flattening the entire topology into one logical ring can be inefficient.

**Hierarchical communication.** Example: 8 GPUs/node. First reduce within node using NVLink/NVSwitch. Then communicate one aggregated shard across nodes with InfiniBand/EFA-like fabric. Then redistribute locally. This reduces expensive cross-node traffic. Framework/NCCL often handles pieces automatically, but topology configuration matters.

**Network oversubscription.** A 1,024-GPU cluster may have good GPU-to-NIC bandwidth per node but oversubscribed spine links. At small scale traffic stays within one pod. At 1,024 it crosses multiple network domains. Observed bandwidth falls sharply. This is a classic “works at 64, breaks at 1,024” symptom.

**Topology-aware group placement.** An illustrative strategy: within NVSwitch node/island: $\mathrm{TP}=8$. Across adjacent nodes in same high-bandwidth pod: $\mathrm{PP}=8$. Across pods: DP. Then DP collectives use hierarchical reduction across pod boundaries. Exact layout depends hardware. Principle: map communication frequency to link hierarchy.

**Alternative 1,024-GPU layout.** Illustrative dense 200B layout: $\mathrm{TP}=8, \quad \mathrm{PP}=8, \quad \mathrm{DP}=16$. Total $8\times8\times16=1024$. This can work if: TP8 stays local, PP neighbors are well placed, DP all-reduce is overlapped/hierarchical, microbatch count large enough. But it is not automatically optimal.

**Another possible layout.** Maybe $\mathrm{TP}=8, \mathrm{PP}=16, \mathrm{DP}=8$. Still: 1024. This reduces DP group size but increases pipeline stages. Whether better depends on: microbatches, layer count, topology, memory. You choose through profiling/model-parallel planner, not aesthetics.

**Compare DP versus PP trade-off.** Increasing DP: less bubble, more gradient synchronization, larger global batch. Increasing PP: less model memory/rank, more bubbles and activation transfer. Increasing TP: less per-rank weight/compute, more high-frequency intra-layer collectives. There is no universally best decomposition. Optimization problem: $\min T_{\mathrm{step}}(\mathrm{TP},\mathrm{PP},\mathrm{DP},\mathrm{CP})$ subject to: memory and: optimization batch constraints.

**Analytical communication model.** Useful interview approximation:

```math
T_{\mathrm{comm}} = \alpha \cdot n_{\mathrm{messages}} + \beta \cdot \mathrm{bytes}
```

Where:

$\alpha$ = latency cost/message,

$\beta$ = inverse bandwidth. Small buckets suffer $\alpha$. Huge gradients suffer $\beta$. At large scale both matter. This explains why bucket size and message aggregation matter.

**Arithmetic intensity.** If local GEMMs are large: compute dominates. As sharding grows: matrix dimensions per rank shrink. GEMMs become less efficient. So even ignoring communication, smaller local matrix operations may achieve lower Tensor Core utilization. This is another strong-scaling limit.

**Tensor-parallel granularity limit.** If hidden dimension: $d=16384$ and TP=8: each shard sees: 2048 columns.

At TP=64: only 256 wide slice. Kernel efficiency may deteriorate badly, and collectives grow. Therefore do not scale TP arbitrarily.

**Batch dimension granularity.** Similarly, per-GPU microbatch: 8 may produce efficient GEMMs. Microbatch: 1 may underutilize GPU. Strong scaling can reduce local batch so much that kernels become tiny. This can explain part of poor efficiency even if communication is optimized.

**Sequence length helps compute granularity.** Longer sequences create larger matrix operations and attention compute. For fixed tokens/GPU, long sequences can alter efficiency. But cannot arbitrarily increase sequence length just for hardware utilization; it changes training data/task. Again, algorithmic semantics constrain systems scaling.

**Gradient accumulation and pipeline microbatches are related but distinct.** Pipeline microbatching: splits one optimizer batch to fill pipeline. Gradient accumulation: performs multiple forward/backwards before optimizer step. They often interact. Effective batch:

```math
B_{\mathrm{global}} = B_{\mathrm{micro}} \times N_{\mathrm{micro}/\mathrm{pipeline}} \times \mathrm{DP}
```

depending framework semantics. In interview, be explicit about definitions because terminology varies.

**Optimizer step synchronization.** If Adam update runs redundantly on every rank, cost may become noticeable with tiny compute per rank. Sharded optimizer reduces memory and computation. But optimizer itself is usually not dominant for huge Transformers compared with forward/backward unless scaling is extreme. Profile rather than assume.

**Communication contention between parallelism dimensions.** TP, DP, PP may communicate simultaneously. If they share same NIC/fabric: traffic contention. Example: DP gradient reduce overlaps with pipeline activation send. Theoretical overlap becomes harmful because both saturate network. Schedule or map groups so high-volume collectives don't collide excessively.

**Overlap is not always free.** Suppose GEMM needs HBM bandwidth. NCCL also uses memory/NVLink resources. Running simultaneously can slow both. Measure end-to-end. The goal is not maximum overlap percentage; it is minimum step time.

**Activation communication.** Pipeline stage boundaries send activation tensors. Volume roughly $B_\mu \times S \times d \times \mathrm{bytes}$ per microbatch. Long sequence and large hidden dimension can make PP communication substantial. Place adjacent stages on high-bandwidth links.

**Attention memory and context parallelism.** Attention activations scale strongly with $B\times S\times d$. Long-context training may require CP. But CP introduces all-gather/reduce-scatter-like communication around attention. Use fused attention kernels and sequence/context sharding designed together.

**FlashAttention.** Memory-efficient attention reduces activation traffic and HBM pressure. It can significantly improve local compute efficiency. But it does not solve: DP all-reduce, pipeline bubbles, network oversubscription. Don't present a kernel optimization as distributed-scaling fix unless trace shows attention kernel bottleneck.

**Checkpointing at 1,024 GPUs.** Suppose checkpoint: several TB. If every rank simultaneously writes to object store: checkpoint storm. Even if checkpoint every 30 minutes, stalls can materially reduce throughput. Measure: fraction of wall time in checkpoint. Use: sharded checkpoint, GPU→CPU/NVMe staging, asynchronous upload, jitter.

**Checkpoint frequency trade-off.** Expected lost work from failure increases with interval. Checkpoint overhead decreases with interval. At 1,024 GPUs, failure probability is higher. Optimal interval may need recalculation. This is classical checkpoint optimization. More scale means: more frequent failures but: more expensive checkpoints.

**Failure-normal training.** At 1,024 accelerators, hardware/network failures are expected. Design job so routine failure triggers: automatic restart, restore latest atomic checkpoint, reconstruct dataloader position. A system requiring human intervention on every failed node will have poor effective throughput even if steady-state scaling is good.

**Effective throughput includes recovery.** Useful metric:

```math
\mathrm{Throughput}_{\mathrm{effective}} = \frac{\text{training tokens completed}} {\text{wall-clock time including failures/restarts}}
```

Benchmarking only healthy 20-minute windows can mislead. For long frontier jobs, resilience is part of performance.

**Elasticity versus fixed gang.** Many tightly coupled model-parallel jobs cannot trivially continue with fewer GPUs. Gang scheduling is common. If one rank dies: restart group. More advanced elasticity is possible for some DP dimensions, but complexity is significant. Do not promise seamless elasticity across arbitrary TP/PP topology casually.

**Scheduler placement.** A 1,024-GPU job should not receive a fragmented set of nodes across topology if avoidable. Gang scheduler should understand: fabric domain, rack/pod, NVSwitch groups. Placement quality directly affects communication. Scheduler is part of ML performance.

**Concurrent jobs and noisy neighbors.** Another job may saturate shared: network, storage, CPU. 64-GPU benchmark perhaps ran alone. 1,024-GPU production run may share fabric. Check cluster-level contention. QoS/reservations may be necessary for frontier jobs.

**Measure bytes per token.** A useful normalized metric: network bytes/token. If it rises sharply when scaling: parallelism configuration is communication-inefficient. Likewise: checkpoint bytes/token, storage bytes/token. Normalize infrastructure cost by useful work.

**Measure tokens/GPU/s.** Compare:

```math
\mathrm{TPS}_{\mathrm{gpu}} = \frac{\mathrm{globalTokens}/s}{N_{\mathrm{gpu}}}
```

If 64-GPU job achieves: 1000 tokens/GPU/s and 1,024 achieves: 156 tokens/GPU/s, that directly expresses the 15.6% efficiency. Then decompose the lost: 844 tokens/GPU/s.

**Scaling curve, not two points.** Benchmark: 64, 128, 256, 512, 1024. Plot: throughput, MFU, collective time. The knee reveals when bottleneck appears. If efficiency collapses between 256 and 512: likely topology boundary such as new rack/pod. That is a very strong clue.

**Topology boundary signature.** Suppose: 64–256 GPUs scale well. At 512: communication jumps 3×. Likely crossed: network island, spine, placement class. This suggests network/topology issue rather than model algorithm. Always look for discontinuities.

**Pipeline boundary signature.** If degradation smoothly worsens as PP grows: bubble or stage imbalance. If sudden at DP group >8: collective topology. Different scaling shapes imply different causes.

**Input bottleneck signature.** Forward-start gaps grow with GPU count. Collective times remain normal. Data-loader queue empty. Storage throughput saturates. Then scale data plane. Do not touch NCCL.

**Communication bottleneck signature.** GPU timeline shows: large NCCL regions, compute kernels normal, data queue full. Network utilization near maximum. Then modify sharding/topology/overlap.

**Pipeline bubble signature.** GPU stages periodically idle. Different ranks active at different times in repeating pattern. Network and data pipeline otherwise healthy. Increase microbatch count or rebalance stages.

**Straggler signature.** Most ranks finish compute quickly. A few are late. Collective wait appears on all other ranks. Per-rank time variance high. Find slow nodes/inputs. Do not optimize average collective algorithm first.

**Compute inefficiency signature.** Collectives small. Data ready. All ranks active. But kernels achieve poor Tensor Core occupancy due tiny local matrix/batch shapes. Reduce excessive model/data sharding or increase local work. This is strong-scaling granularity limit.

**A systematic diagnosis sequence.** I would perform:

1. confirm strong/weak scaling and batch semantics;
2. build 64/128/256/512/1024 scaling curve;
3. decompose step time;
4. inspect per-rank arrival skew;
5. inspect topology and parallel groups;
6. inspect microbatch/pipeline efficiency;
7. inspect input/checkpoint/storage;
8. profile local kernel efficiency;
9. redesign parallelism based on measured bottleneck.

This is much better than random tuning.

**Possible root cause scenario.** Suppose current 1,024 config: $\mathrm{TP}=16, \mathrm{PP}=16, \mathrm{DP}=4$. Problems: TP16 spans nodes. PP16 with only 16 microbatches gives severe bubble. Activation checkpointing still maximal. Input pipeline central. Then poor scaling is unsurprising. Redesign could be $\mathrm{TP}=8, \mathrm{PP}=8, \mathrm{DP}=16$ with: TP local to NVSwitch, PP within pod, hierarchical DP, 128 pipeline microbatches, local data cache, better gradient overlap. Exact numbers need benchmarking.

**Another scenario: global FSDP.** Configuration: all 1,024 ranks in one FSDP group. Every layer all-gathers parameters globally. This creates enormous cross-rack communication. Redesign: hybrid FSDP group size 8–16, plus outer DP replication, or TP/PP + smaller sharding groups. Trade memory for bandwidth.

**Another scenario: too much DP.** Global batch fixed at: 2048 sequences. At: 64 GPUs: 32 sequences/GPU. At: 1024: 2 sequences/GPU. Local GEMMs less efficient. Communication dominates. Fix: increase gradient accumulation/global batch if optimization permits, or use more model/context parallelism rather than DP. This is an algorithm-system co-design issue.

**Another scenario: pipeline bubble.** 64 GPUs: PP8, 64 microbatches. Efficiency: $`64/(64+7) \approx90.1\%`$. 1024 GPUs: PP32, 64 microbatches. Efficiency: $`64/(64+31) \approx67.4\%`$. Then add stage imbalance and activation communication: much worse. Increase microbatches or reduce PP.

**Another scenario: network boundary.** 64 GPUs fit in one high-bandwidth pod. 1024 spans 16 pods. DP all-reduce crosses oversubscribed spine. Per-rank cross-pod bandwidth drops 5×. Fix: hierarchical collectives, topology-aware placement, reduce cross-pod DP traffic, possibly increase PP/TP within pods. This is common in real large clusters.

**Another scenario: dataloader.** Each GPU needs: 250 MB/s. 64 GPUs: 16 GB/s. 1024: 256 GB/s. Object storage frontend tops at 50 GB/s. GPUs spend most time waiting. Solution: prestage dataset to local NVMe, distributed caching, sequential shard assignment, prefetch. This can completely recover utilization without touching model parallelism.

**Choosing the redesigned topology.** I would use measured communication matrix. Estimate for each candidate layout: memory/GPU, compute/GPU, TP bytes, PP bytes, DP bytes, pipeline efficiency. Then select minimum predicted step time. In serious systems this becomes an automatic parallelism planner. The human provides constraints; planner benchmarks/calibrates cost model.

**Parallelism planner.** Inputs: model graph, tensor dimensions, sequence length, microbatch, hardware topology, memory capacity, network bandwidth. Outputs candidate: TP, PP, DP, CP, checkpoint policy. Estimate $T_{\mathrm{step}}$. Then benchmark top few plans. This is far better than hand-tuning for every model.

**Training configuration is hardware-specific.** A configuration optimal on: H100 NVSwitch may be bad on another accelerator/network. Do not treat: TP8 PP8 DP16 as universal truth. What you should transfer across interviews is the reasoning process.

**Scaling target.** I would not necessarily demand 16× from 16× GPUs. Some communication overhead is inevitable. But 2.5× is clearly unacceptable. Maybe realistic target: 10–14× depending workload/topology. The exact expected efficiency needs benchmark. The interview should focus on recovering major lost factors.

**Performance versus time-to-train.** Even if 1,024-GPU run has only 70% scaling efficiency: it may still materially reduce wall-clock time. Economic metric: CostPerToken and TimeToTrain. Sometimes faster, less efficient run is worth it. But 15.6% efficiency likely increases cost dramatically.

**Cost scaling.** 64 GPUs for time T: cost: 64T. 1,024 GPUs at only 2.5× speed: time: T/2.5. GPU-hours: 1024(T/2.5) = 409.6T. Relative to baseline: $409.6/64 = 6.4\times$ more GPU-hours. So you're paying about $6.4\times$ more compute cost to finish only: 2.5× faster. This makes poor efficiency economically severe.

**Strong interviewer follow-up: “GPU memory is nearly full. Can I just increase gradient accumulation?”.** Gradient accumulation primarily changes effective batch/communication frequency. It does not significantly reduce parameter/optimizer memory. Activation memory for one microbatch remains. If microbatch size is fixed, accumulation does not solve persistent-state memory. To reduce memory use: FSDP/ZeRO, TP/PP, activation checkpointing, smaller microbatch. This distinction is frequently tested.

**“Where are accumulated gradients stored?”.** Each rank maintains gradient buffers for its local/sharded parameters. Accumulation adds gradients into those buffers across microbatches. It does not store a full new gradient copy per accumulation step. Therefore accumulating 100 microbatches does not require 100× gradient memory. It increases time before optimizer step, not linearly gradient storage.

**“Why can gradient accumulation still help scaling?”.** Because using no_sync()-style accumulation means: local backward for several microbatches then one DP synchronization. Communication per token decreases. But optimizer update cadence/global batch changes. It is a bandwidth-amortization technique, not a memory miracle.

**“What exactly is a parameter bucket?”.** A contiguous grouping of parameter gradients for collective communication. Instead of thousands of tiny all-reduces: aggregate gradients until bucket size B. When bucket gradients ready: launch collective. Goals: reduce collective launch overhead, enable overlap. Bucket composition/order affects readiness timing.

**“Why not use one giant bucket?”.** Because it becomes ready only near end of backward. Then communication cannot overlap much. You serialize: backward then: one enormous all-reduce. So bigger is not always better.

**“Why not tiny buckets?”.** Too many small collectives. Latency term: $\alpha n_{\mathrm{messages}}$ dominates. Network efficiency declines. Optimal bucket size balances: early readiness and: message efficiency.

**“Why does DDP scale well at moderate size?”.** Because gradient hooks launch communication as soon as buckets become ready. Later backward computation overlaps all-reduce. If $T_{\mathrm{comm}}\le T_{\mathrm{remainingBackward}}$, communication is almost hidden. At very large DP or weak compute per rank, it becomes exposed.

**“What does non_blocking=True have to do with this?”.** For host→device copies, non_blocking=True allows asynchronous transfer when conditions such as pinned host memory and CUDA stream semantics permit. This can overlap: data transfer with: GPU compute. It does not make arbitrary Python execution asynchronous and does not synchronize ranks. Useful for input-pipeline overlap, not distributed gradient synchronization.

**“Does set_to_none=True improve distributed scaling?”.** Calling `zero_grad` with `set_to_none=True` sets gradient references to None rather than writing zeros into every gradient buffer. Can reduce memory writes and sometimes improve performance. It is a local optimizer/memory optimization. It does not solve network scaling. Mention only as a low-level efficiency detail.

**“How do I distinguish NCCL problem from slow rank?”.** Measure collective arrival times. If ranks enter together and transfer takes long: NCCL/network. If some ranks arrive late: upstream compute/data imbalance. This one answer is worth memorizing.

**“Why can GPU utilization be high but scaling still poor?”.** Each GPU may be busy doing: redundant recomputation, inefficient small GEMMs, communication kernels. Utilization doesn't necessarily mean useful model FLOPs. MFU and tokens/GPU/s are better. A GPU at 95% activity can still be inefficient.

**“Why can GPU utilization be low?”.** Potential: data starvation, pipeline bubbles, collective wait, CPU preprocessing, parameter all-gather wait. So low utilization needs timeline decomposition. Same lesson as serving incident mock.

**“Should we increase tensor parallelism?”.** Only if: memory requires it and: local high-bandwidth topology supports it. TP increases high-frequency communication. Beyond optimal group size, scaling worsens. Keep TP primarily within fastest communication domain.

**“Should we increase pipeline parallelism?”.** If model doesn't fit or reducing DP is valuable. But ensure enough microbatches and balanced stages. PP trades memory for bubbles/activation communication.

**“Should we increase data parallelism?”.** If global batch can scale and gradient synchronization is efficiently overlapped. DP is conceptually easiest, but useful scaling is limited by: critical batch size and: network.

**“Should we use ZeRO-3?”.** If memory requires full parameter/gradient/optimizer sharding. But communication cost may make ZeRO-3 across enormous groups unattractive. Hybrid sharding may perform better. Memory optimization choice should be co-designed with topology.

**“Why not replicate optimizer states?”.** If memory allows, replication can reduce some communication complexity. At 200B it may not. Again, there is a continuum: more replication → more memory, less communication. Distributed training is fundamentally a memory-bandwidth trade.

**“What if this is MoE rather than dense?”.** Then introduce: expert parallelism. Tokens are routed to experts via all-to-all. Critical problems: expert load imbalance, all-to-all bandwidth, capacity factor, token dropping. A few hot experts create stragglers. For MoE, network all-to-all can dominate. The same profiling method applies, but EP becomes central.

**MoE load balancing.** If expert loads: $[100,105,98,700,\dots]$, one expert dominates step time. Use: auxiliary load-balancing loss, capacity limits, expert replication/routing adjustments. Measure token count per expert. GPU average utilization can hide severe per-expert skew.

**Strong 5-minute answer.** A strong answer would sound like: “First I would establish whether this is strong or weak scaling and whether the global batch changed. Going from 64 to 1,024 GPUs is 16× more hardware but only 2.5× throughput, so scaling efficiency is about 15.6%. I would decompose step time into local compute, exposed collectives, pipeline bubbles, input stalls and straggler time rather than immediately changing the model configuration.” Then: “I would collect traces at 64, 128, 256, 512 and 1,024 GPUs and inspect per-rank timelines. For every collective I would distinguish arrival skew from transfer time: if ranks arrive at different times, the issue is compute/data imbalance; if they arrive together and the collective itself is slow, it is network/topology. I would also measure pipeline-stage idle time, data-loader queue depth and local GEMM efficiency.” Then: “For a 200B dense Transformer I would choose TP, PP and DP according to topology. I would keep high-frequency tensor-parallel communication inside the fastest NVLink/NVSwitch domain, pipeline neighboring stages over high-bandwidth links, and use broader hierarchical data parallelism across pods. I would avoid full-sharding groups spanning the entire 1,024-GPU cluster unless memory forces it; hybrid FSDP can trade some replicated state for much lower cross-rack communication.” Then: “I would make sure pipeline microbatch count is large enough that m/(m+P-1) is high, rebalance stages by measured runtime rather than layer count, tune gradient bucket sizes so data-parallel synchronization overlaps backward, and use accumulation without synchronization on intermediate microbatches when global-batch semantics permit. I would also retune activation checkpointing because the optimal memory/compute trade changes with the parallelism layout.”

Finally: “Outside the model I would verify that the input and checkpoint pipelines actually scale to 1,024 GPUs, using node-local caching, prefetching and asynchronous sharded checkpoints. The final metric is tokens per GPU-second and effective throughput including failures, not GPU utilization alone. A 1,024-GPU job that is only 2.5× faster than a 64-GPU run consumes about 6.4× more GPU-hours for the same training work, so I would not accept that configuration.” What separates a senior answer A medium answer says: “Use more data parallelism, increase batch size, and optimize NCCL.” A senior answer first distinguishes strong from weak scaling; quantifies the 15.6% efficiency and 6.4× cost penalty; separates collective transfer time from late-rank arrival; maps TP/PP/DP/CP communication to physical topology; understands the pipeline-efficiency term m/(m+P-1); treats FSDP/ZeRO as memory–communication trade-offs rather than universally beneficial; checks whether local GEMMs became too small; diagnoses input and checkpoint bandwidth alongside GPU communication; and includes hardware failures and stragglers in effective throughput.

### Expert check: Mock 5 (64 → 1,024 GPUs gives only 2.5×)

**A step-time model locates the loss.** The mock lists causes; an expert writes the step time as compute plus pipeline bubble plus exposed communication and puts numbers on each. Take a 200B dense model, a global batch fixed at 1,024 sequences of 4,096 tokens, 400 TFLOP/s per GPU, NVLink at 450 GB/s and inter-node links at 50 GB/s. On 64 GPUs (TP8 inside a node, PP8, all 1,024 sequences as microbatches) a step takes 219 s, almost all compute. On 1,024 GPUs with the mock's bad layout (TP16 across nodes, PP16, 16 microbatches), compute falls to 12.3 s but the bubble adds 11.5 s and cross-node tensor parallelism 24.9 s: 48.7 s, a 4.5× speedup (28% efficiency). With TP8 on NVLink, PP8 and 64 microbatches, the step is 15.0 s, a 14.6× speedup (91%). The model accounts for most of the loss through two configuration choices. Stragglers, data stalls and exposed data-parallel traffic explain the rest of the observed 2.5×. MFU follows directly: 45% at 64 GPUs and 2.5× the throughput on 16× the GPUs is 7%, as the corrected text now states (ML Chapters 41 and 42; ML Chapter 43, "Strong scaling and useful training progress").

**Rubric: what fails the bar.** A candidate fails who blames "the network" without measuring, scales pipeline depth without microbatches, lets tensor parallelism cross nodes, or ignores that a fixed global batch shrinks per-GPU work. A candidate passes who writes the step-time model, measures each term, maps parallel dimensions to the fabric, and states the GPU-hour cost of poor scaling (6.4× in the mock).

### How many shards can use the whole latency budget?

Suppose a request finishes its parallel retrieval phase only when all 100 shards report back. If each shard independently misses the deadline with probability $p$, the request misses with probability $1-(1-p)^{100}$. To allow a one-percent request miss probability, solve $(1-p)^{100}\ge0.99$, so $p\le1-0.99^{1/100}\approx0.0001005$. The full request also needs time for serial work before and after the fan-out. A shard budget should use the time actually available to the retrieval phase.

If shard outcomes are dependent, the product formula no longer applies. The union bound still controls the chance of any miss by the sum of the shard probabilities. For example, 100 shards each with miss probability at most $0.0001$ give an upper bound of one percent regardless of their dependence. That can be conservative. Use traces of slow requests to see whether poor performance comes from isolated shards, a common dependency, or a tight budget inherited from an earlier stage.

## Laboratory: the numbers in the expert checks

The laboratory recomputes the numbers of the five expert checks: index memory under product quantization and the per-shard tail budget, the fraction of requests ranked with default features as a dependency slows, the redesign's compute, a fitted novelty decay and the selection bias of launched effects, and a step-time model for the scaling incident. It runs on a CPU in under a second.

```python
# Laboratory: the numbers behind the expert checks of cross-company mocks 1-5 (Chapters 69, 82, 96; ML Chapters 41, 42).
import math, numpy as np
from scipy import stats, optimize
m139_rng = np.random.default_rng(13901)
# Mock 1. Index memory with product quantization, and the per-shard tail budget of a 100-shard fan-out.
for code in (256 * 2, 64, 32):
    print(f"Mock 1: 5B vectors at {code} bytes each: {5e9 * code / 1e12:.2f} TB")
print(f"Mock 1: 100-shard fan-out within a 1% end-to-end tail: each shard may exceed its budget with probability {1 - 0.99 ** (1 / 100):.5f}")
# Mock 2. A dependency that doubles its latency turns timeouts into silently defaulted features.
for med in (5, 7, 10):
    print(f"Mock 2: feature-store median {med} ms (lognormal sigma 0.6), 20 ms timeout: "
          f"{stats.lognorm.sf(20, 0.6, scale=med):.1%} of requests ranked with default features")
# Mock 3. The redesign's compute and the mock's layered cost arithmetic.
print(f"Mock 3: 5,000 x 4M FLOPs = {5000 * 4e6 / 1e9:.0f}B; 5,000 x 50K + 300 x 3M = {(5000 * 5e4 + 300 * 3e6) / 1e9:.2f}B "
      f"({20e9 / (5000 * 5e4 + 300 * 3e6):.1f}x); E[C] = 10 + 8 + 0.08 x 30 = {10 + 8 + 0.08 * 30:.1f} ({100 / 20.4:.1f}x)")
# Mock 4. Fit a decaying novelty effect to the mock's daily treatment effects; and the winner's curse on launched effects.
day = np.array([1, 2, 3, 5, 7, 10, 14]); eff = np.array([3.4, 3.0, 2.2, 1.1, 0.4, -0.5, -1.2])
(a, tau, b), _ = optimize.curve_fit(lambda t, a, tau, b: a * np.exp(-t / tau) + b, day, eff, p0=(4, 4, -1))
print(f"Mock 4: fit tau(t) = {a:.2f} exp(-t/{tau:.1f}) + ({b:.2f}): long-run effect {b:+.2f}%")
true = m139_rng.normal(0, 0.5, 200_000); est = true + m139_rng.normal(0, 0.5, true.size)   # % effects, SE 0.5%
launch = est / 0.5 > 1.96
print(f"Mock 4: of experiments with true effects ~ N(0, 0.5%) and SE 0.5%, {launch.mean():.1%} launch; "
      f"mean estimated effect of launched {est[launch].mean():.2f}% vs true {true[launch].mean():.2f}%")
# Mock 5. A step-time model of a 200B dense model, global batch fixed at 1,024 sequences of 4,096 tokens.
P, Lyr, S, seqs, F = 200e9, 96, 4096, 1024, 4e14
d = math.sqrt(P / (12 * Lyr))
def m139_step(N, tp, pp, mb, tp_bw, dp_bw=50e9, exposed=0.3):
    dp = N // (tp * pp)
    t_comp = 6 * P * seqs * S / (N * F)
    bubble = t_comp * (pp - 1) / mb
    act = S * d * 2                                          # one sequence's activation, BF16
    t_tp = (seqs / dp) * (Lyr / pp) * 4 * 2 * (tp - 1) / tp * act / tp_bw
    t_dp = exposed * 2 * (dp - 1) / dp * (2 * P / (tp * pp)) / dp_bw if dp > 1 else 0.0
    return t_comp + bubble + t_tp + t_dp, (t_comp, bubble, t_tp, t_dp)
base, _ = m139_step(64, 8, 8, 1024, 450e9)
for name, args in (("64 GPUs: TP8 (NVLink), PP8, 1,024 microbatches", (64, 8, 8, 1024, 450e9)),
                   ("1,024 GPUs: TP16 across nodes, PP16, 16 microbatches", (1024, 16, 16, 16, 50e9)),
                   ("1,024 GPUs: TP8 (NVLink), PP8, DP16, 64 microbatches", (1024, 8, 8, 64, 450e9))):
    t, parts = m139_step(*args)
    print(f"Mock 5: {name}: step {t:6.1f} s (compute {parts[0]:.1f}, bubble {parts[1]:.1f}, TP {parts[2]:.1f}, DP {parts[3]:.1f}); "
          f"speedup over 64 GPUs {base / t:.1f}x, efficiency {base / t / 16 if args[0] == 1024 else 1:.2f}")
print(f"Mock 5: MFU 45% at 64 GPUs and 2.5x on 16x the GPUs -> {45 * 2.5 / 16:.1f}%")
```

**Measured output.** Five billion vectors need 2.56 TB at 512 bytes, 0.32 TB at 64 and 0.16 TB at 32; each of 100 shards may exceed its budget with probability 0.00010. With a 20 ms timeout, 1.0%, 4.0% and 12.4% of requests are ranked with default features at store medians of 5, 7 and 10 ms. The redesign costs 1.15 GFLOPs against 20 (17.4×), and the escalation design 20.4 units (4.9×). The fitted decay is $6.65e^{-t/7.8}-2.34$, a long-run effect of $`-2.34\%`$; 8.2% of experiments launch, with an average estimated effect of 1.30% against a true 0.65%. The step-time model gives 218.6 s on 64 GPUs; on 1,024 GPUs 48.7 s for the bad layout (compute 12.3, bubble 11.5, tensor-parallel 24.9; speedup 4.5×, efficiency 0.28) and 15.0 s for the good one (speedup 14.6×, efficiency 0.91). The corrected MFU is 7.0%.

## Fundamentals and follow-up

### Scale incidents and critical paths

**Fundamentals.** An endpoint spends 30 ms preprocessing and 60 ms doing inference in sequence. What is the combined service time before queueing?

**Follow-up.** Preprocessing time remains flat but request latency rises after traffic increases. Which observations would support a queueing diagnosis?

### Worked solutions

**Fundamentals.** It is $30+60=90$ ms because the stages execute serially for the request.

**Follow-up.** Show that time from arrival to start grows while per-stage service distributions remain stable, and that queue depth rises as offered load approaches sustained throughput. Replay a controlled load sweep and compare the same request-length mix. Inspect rejections and timeouts, since missing completed requests can bias latency estimates.
