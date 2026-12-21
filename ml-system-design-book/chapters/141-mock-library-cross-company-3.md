# Cross-company adversarial mocks III: continual learning, unstable evaluations, privacy, calibration, forecasting and technical debt

A service can learn from fresh data and still get worse. An evaluation can improve on average while one group of requests becomes unreliable. Before changing the model, work out which stage created the problem and how you can observe it.

The cases cover several ways a system changes over time. Work through each with one concrete example of what you would measure before and after the proposed intervention.

| Mock | Prompt | Related chapters |
|---|---|---|
| 11 | Recommendation or search updated within minutes without instability | Chapters 75, 78 |
| 12 | Better aggregate evaluations, unstable critical domain | Chapter 95 |
| 13 | Personalisation with minimal centralised sensitive data | Chapters 57, 87 |
| 14 | Structured edge cases: ML, rules, retrieval, optimisation or product constraints? | Chapters 68, 92 |
| 15 | Probabilities miscalibrated differently across regions | Chapters 11, 102 |
| 16 | Demand forecasting and inventory placement | Chapters 53, 84 |
| 17 | Control ML technical debt | Chapter 99 |

## Mock 11 — “Design a Continuously Learning Recommendation/Search System That Updates Within Minutes Without Becoming Unstable”

> **Interview prompt.** “Design a continuously learning recommendation/search system that updates within minutes, but must not become unstable, amplify feedback loops, or degrade because of bad real-time data.”

> **What this mock combines.** This mock combines online state, nearline training, replay, model publication, fast versus slow parameters, delayed labels, exploration, policy bias, drift constraints, rollback of both serving and training state, data-quality quarantine, temporal correctness, and how to choose which parts of a large ML system are actually safe to update in real time.

Assume the interviewer asks: “Design a recommendation or search system that adapts to new user behavior and changing item popularity within minutes. It should continuously learn, but it must remain stable, avoid runaway feedback loops, tolerate bad real-time data, and be easy to roll back.” The most important framing is:

**continuous adaptation does not mean continuously updating every model parameter**

A robust system uses multiple adaptation timescales. Fast-changing information should usually enter:

**state first, parameters second**

because state has smaller blast radius and is easier to reverse. A useful architecture is:

**seconds: online state → minutes: nearline features/selected parameters → hours-days: global model retraining**

**Start by defining what needs to change quickly.** The interviewer says “updates within minutes.” That does not mean: “The whole Transformer must retrain every two minutes.” Instead ask what is changing. Typical fast signals: recent user clicks, current session intent, item velocity, trending queries, inventory, price, creator/product popularity. Slower signals: global ranking weights, deep representation backbone, long-term embeddings. Different state should have different update cadence.

**The three-timescale architecture.** I would propose: Tier 1 — Seconds Per-user/session/item state. Examples: session embedding, recent interactions, velocity counters, availability. Tier 2 — Minutes to hours Nearline updates. Examples: user/item embeddings, calibration, lightweight ranker heads, trend models. Tier 3 — Hours to days Full offline training. Examples: deep sequence backbone, retrieval encoders, large ranking model. This is the key structural answer.

**High-level architecture.**

```text
                 User / Item Events
                        |
                        v
                  Durable Event Log
                        |
          +-------------+--------------+
          |                            |
          v                            v
   Streaming State              Training Lake
          |                            |
          v                            v
 Online User/Item State       Point-in-Time Dataset
          |                            |
          |                       Full Training
          |                            |
          |                            v
          |                      Candidate Model
          |                            |
          +-------------+--------------+
                        |
                        v
                 Serving Bundle
                        |
                        v
              Recommendation/Search
                        |
                        v
                    Exposure
                        |
                        +---- feedback loop ---->
```

Nearline training can run between the streaming and full-training paths.

**Real-time personalization through state.** Suppose user history representation is $z_{\text{long}}$ and recent session state: $s_t$. Use:

```math
z_t= \mathrm{Combine}(z_{\text{long}},s_t,\mathrm{context})
```

A new click updates: $s_{t+1}=f(s_t,x_t)$. The next request immediately reflects the action. No global retraining required. This gives true seconds-level adaptation.

**Example exponential state.** For event embedding $e_t$: $s_t= \alpha e_t+(1-\alpha)s_{t-1}$. Recent events receive higher weight. More sophisticated: GRU, small Transformer, multi-interest memory. But the architecture principle remains.

**Positive and negative interactions.** Do not treat every click as positive. Events may include: click, long dwell, purchase, hide, skip, return. Encode event type: $e_t = \mathrm{Embedding}(\mathrm{item},\mathrm{eventType})$. Negative feedback should rapidly affect session state. This allows user to correct the recommender immediately.

**Session state should affect retrieval too.** A common weak design: real-time features only enter final ranker. Then retrieval still returns stale long-term candidates. Instead:

```math
q_t=\mathrm{Combine}(q_{\mathrm{long}},q_{\mathrm{session}})
```

Use $q_t$ for ANN retrieval. If user's mission changes, candidate set changes immediately. This is essential.

**Search example.** User searches: “camera” then: “Sony A7” then: “85mm lens.” Current session likely photography purchase mission. Query/context state can modify: retrieval, candidate-source weights, ranking. The system does not need to alter global model weights.

**Session state TTL.** Fast state should decay. A temporary shopping mission should not permanently dominate profile. Define: TTL or decay. For example: session state reset after: 30 minutes inactivity or category-specific logic. Persistent long-term preference remains separate.

**Read-your-own-interaction.** If user clicks item and immediately refreshes: they expect system to react. Streaming pipeline may take several seconds. To guarantee very fast consistency: keep session-local delta in frontend/session service. Ranking reads: global online state plus: local uncommitted recent events. This gives read-your-own-interaction semantics.

**Item-side real-time state.** Items also change quickly. Features: recent CTR, purchase velocity, inventory, trend acceleration, report rate. These can update via stream processors. Do not retrain the model just to know an item is suddenly trending. Represent trend as online feature.

**Global trends versus personal state.** Separate: TrendGlobal(i,t) from AffinityUser(i,t). A globally trending item should not overwhelm user preference. Ranker learns/interprets both. This also improves debugging.

**Nearline embeddings.** For frequently changing entities: user embeddings, item embeddings can update every few minutes. Approaches: incremental SGD, streaming embedding updater, small adapter model. But keep update scope limited. A bad user embedding harms one user. A bad global backbone harms everyone.

**Blast-radius principle.** A useful hierarchy: session state → one session. user embedding → one user. item embedding → everyone seeing that item. global ranker → everyone. Therefore:

**the wider the blast radius, the slower and more validated the update**

This is one of the strongest principles for this mock.

**Why not online SGD on the whole model?** Problems: noisy labels, delayed outcomes, catastrophic forgetting, feedback loops, hard rollback, non-IID streaming data. One bad data stream can alter global behavior within minutes. That is unacceptable at large scale. Online learning should be targeted.

**Selected fast parameters.** Split:

```math
\theta=(\theta_{\mathrm{fast}},\theta_{\mathrm{slow}})
```

Fast: calibration, small adapters, entity embeddings. Slow: deep backbone. Nearline trainer updates only $\theta_{\mathrm{fast}}$. Full retraining periodically refreshes both. This creates controlled adaptation.

**Nearline training architecture.**

```text
Recent Events
    |
    v
Streaming Label Join
    |
    v
Recent + Replay Mixer
    |
    v
Nearline Trainer
    |
    v
Validation / Stability Gates
    |
    v
Candidate Fast State / Model
    |
    v
Shadow / Canary
    |
    v
Publish
```

Even minute-scale updates should not publish blindly. Training and publication remain separate.

**Training continuously is not publishing continuously.** This distinction is crucial. Trainer may produce checkpoint every: 5 minutes. Publisher might accept only one every: 30 minutes after validation. If data is corrupted: training may continue in quarantine, but serving remains pinned to previous good model. This is a key reliability boundary.

**Delayed labels.** Clicks arrive immediately. Purchases may take hours. Returns days/weeks. Recent event without purchase is not yet a negative. Nearline training must use label maturity tiers. For example: fast proxy head uses click. Purchase head trains only mature samples. This prevents incorrect negatives.

**Multi-horizon targets.** Train: short-term click, session success, purchase, long-term return. These mature at different times. The system can update fast heads quickly while slower heads lag. Do not force one label horizon.

**Proxy danger.** If nearline learning optimizes only immediate clicks: it can become clickbait-biased before long-term labels arrive. Use: stability constraints, multi-task objectives, anchor data. Fast learning should not outrun feedback needed to evaluate it.

**Replay buffer.** If training only on latest 10 minutes: model forgets historical behavior. Use:

```math
D_t= \alpha D_{\mathrm{recent}} + (1-\alpha)D_{\mathrm{replay}}
```

Replay can include: representative historical examples, rare slices, trusted anchors. This combats catastrophic forgetting.

**Recency weighting.** Not all history should be equal. Possible: $w(\Delta t)=e^{-\lambda \Delta t}$. Recent data gets more weight. But maintain long-term anchor. This balances adaptation and stability.

**Multiple replay horizons.** Use: last hour, last day, last month. Sample across. This captures: fast trend, daily seasonality, stable preferences. A single time window can overreact.

**Policy feedback loop.** Training data is generated by current model:

```math
\theta_t \rightarrow \mathrm{Exposure}_t \rightarrow \mathrm{Data}_t \rightarrow \theta_{t+1}
```

This creates endogeneity. If model promotes item: item gets more clicks. Nearline learner may conclude item is even better. Feedback can explode.

**Exposure-aware training.** Log impressions and positions. Popularity should be based on: interaction rate per exposure, not raw interaction count. Use propensity/position correction where practical. At minimum: $\mathrm{CTR}= \frac{\mathrm{clicks}}{\mathrm{impressions}}$. Raw clicks alone are dangerous.

**Controlled exploration.** Reserve exposure for: new items, uncertain candidates. Log propensities. This prevents policy support collapse. If only current winners are shown: continuous learner never discovers alternatives.

**Exploration floor.** Even strong model should preserve: $\epsilon>0$. within safe candidate set. This is not random garbage. Explore only: eligible, plausible, quality-bounded candidates. Exploration supports both learning and counterfactual evaluation.

**Stability regularization.** Constrain new model relative to previous production model. For probabilities:

```math
D_{\mathrm{KL}}(p_{\mathrm{new}}\|p_{\mathrm{old}})\le\delta
```

Or penalize prediction movement:

```math
L=L_{\mathrm{task}}+\lambda\|f_{\mathrm{new}}(x)-f_{\mathrm{old}}(x)\|^2
```

This limits abrupt drift.

**Parameter movement constraint.** Another option:

```math
\|\theta_{\mathrm{fast},\mathrm{new}}-\theta_{\mathrm{fast},\mathrm{old}}\|\le\epsilon
```

Especially for nearline adapters. But prediction-space constraints often correspond more directly to behavior. Use both where useful.

**Slice-specific drift gates.** Overall prediction KL may be small while one rare slice changes massively. Validate by: region, language, new users, category, new items. A fast update should not create hidden 20% movement in one slice.

**Frozen anchor evaluation.** Every nearline candidate runs on fixed anchor set. Check: core relevance, safety/integrity, long-tail. If recent data improves but anchor degrades: reject. This provides stable baseline against feedback drift.

**Fresh evaluation too.** Frozen anchor can become stale. Use: fresh rolling sample plus: fixed anchor. Need both: stability and: adaptation. A model that never improves on new patterns isn't useful.

**Canary before publication.** Even for five-minute updates: shadow or canary small traffic. Possible automated pipeline: train → offline gates → shadow score → 0.1% canary → publish. At scale this can be highly automated.

**Model publication atomicity.** Release contains: model, embeddings, calibration, ANN index version. If updating embeddings: query encoder/index compatibility matters. Do not publish one component halfway. Use atomic manifest.

**Incremental ANN updates.** If item embeddings change frequently: rebuild entire billion-item index every five minutes impossible. Use: base + delta index. Updated/new items go to delta. Query both. Periodically compact. Same pattern appears again.

**Embedding/index staleness.** Suppose query encoder updated but candidate index remains old. Retrieval quality can collapse. Thus fast updates should often avoid global encoder changes unless corresponding index can be regenerated. Candidate/user embeddings can change within a compatible representation space.

**Representation drift constraint.** If nearline item embeddings move too far: ANN neighborhood semantics change. Monitor: $\Vert v_i^{\mathrm{new}}-v_i^{\mathrm{old}}\Vert$. Limit movement or rebuild delta. Large global representation rotations require full index version update.

**Item embedding hot updates.** A viral item's embedding may update often. Index delta can hold fresh vector. But too many updates create large delta. Compaction schedule must keep lookup efficient. Monitor: delta/base ratio.

**Data-quality quarantine.** Streaming data can break. Examples: duplicate clicks, bot traffic, timestamp bug, event volume spike. Do not let raw stream directly mutate model. Pass through validation. Bad partitions/events can be quarantined.

**Event-volume invariant.** If clicks increase 20× suddenly: could be viral event, or duplicate producer. Check: impressions, unique users, client versions. Automatic system should avoid immediate global retraining on anomalous signal until validated.

**Trust-weighted events.** Signals can have different trust. Confirmed purchase: high. single click: medium. suspicious bot traffic: low. Use weights. Fraud/integrity filters can flag events before training. Data quality and model learning are coupled.

**Out-of-order events.** Streaming systems deliver late events. Use: event time, watermarks. User sequence should not be ordered by ingestion time blindly. Otherwise: purchase may appear before click, session order corrupted. Temporal correctness matters even online.

**Deduplication.** Each event needs: event_id. Stream processor deduplicates. Otherwise retries create fake repeated engagement. This can create extremely fast feedback amplification. At-least-once delivery requires idempotent processing.

**State recovery.** Online state derived from durable log. If state store fails: rebuild/replay. The online feature store is not source of truth. Checkpoint stream-processor state for faster recovery. This improves reliability.

**Bad state rollback.** If user-state update algorithm bug deployed: rollback code may not restore already-corrupted state. Need: state versioning or: rebuild from event log. Serving rollback alone is insufficient. This is a crucial senior point.

**Model rollback plus state rollback.** Two dimensions: ServingModel and Training/OnlineState. If bad nearline learner polluted embeddings: restore previous model and: previous embedding snapshot or replay clean events. A rollback plan must cover both.

**Training state rollback.** Nearline optimizer state can also be corrupted. If continuing from bad optimizer moments: future checkpoints remain bad. On incident: reset trainer from trusted checkpoint. This is why training state is versioned separately.

**Publication lineage.** Every published version should know: event range, dataset manifest, optimizer parent checkpoint, code version, feature schema. If regression occurs: identify contaminated interval. No opaque continuously mutated model.

**Incremental chain risk.** If model updated: v100→v101→...→v500 through tiny increments, errors accumulate. Periodically perform full rebase from clean historical dataset. This resets accumulated bias/optimizer drift.

**Full rebase.** Maybe daily/weekly: train fresh from: mature dataset, recent + historical mix. Then compare with incremental model. If incremental model diverged badly: rebase restores stable foundation. This is analogous to compaction in storage systems.

**Calibration can update faster than representation.** Often base rank ordering stays good but click rates shift. Update: calibrator every few minutes. This is low-risk compared with retraining backbone. Examples: temperature scaling, isotonic/binning. Fast calibration is a high-value, small-blast-radius adaptation.

**Position calibration.** If UI changes position distribution: CTR base rates shift. Calibrator can adapt quickly. No need retrain deep ranker immediately. Again, use narrowest component that solves the change.

**Trend models can be separate.** Rather than making main ranker learn viral trends every 5 min: add explicit trend feature/model. Then global ranker combines: stable relevance and: trend score. This isolates volatile state. Good systems often decompose stable and fast signals.

**User state versus item trend versus global weights.** Think:

```math
\mathrm{Score}= f_{\theta_{\mathrm{slow}}} ( \mathrm{UserLong}, \mathrm{UserSession}, \mathrm{ItemBase}, \mathrm{ItemTrend}, \mathrm{Context} )
```

Only some inputs change fast. This architecture naturally supports stable continuous personalization.

**Publication cadence as optimization problem.** Updating more often reduces staleness but increases: risk, operational load, experiment contamination. Choose cadence where expected freshness gain exceeds release cost/risk. Not: “as fast as technically possible.”

**Training lag metric.** Measure:

```math
\mathrm{Age}_{\mathrm{train}} = \mathrm{now}-\max(\mathrm{eventTime}~\mathrm{consumed})
```

Serving state lag: $`\mathrm{Age}_{\mathrm{serve}} = \mathrm{now}-\mathrm{modelDataCutoff}`$. Separate data pipeline lag from publication lag. This helps diagnosis.

**Real-time SLO decomposition.** Event-to-effect latency:

```math
T= T_{\mathrm{client}} + T_{\mathrm{ingest}} + T_{\mathrm{stream}} + T_{\mathrm{stateStore}} + T_{\mathrm{cache}}
```

For state-based personalization target: maybe p99<5s. For nearline model: perhaps 15 min. Define explicit SLO by path.

**Monitoring feedback amplification.** Useful metrics: item exposure concentration, candidate diversity, CTR/impression, new-item coverage, user-interest entropy, model score entropy. If concentration rises rapidly after update: possible feedback loop. Alert before user metrics collapse.

**Exposure Gini.** Measure inequality: Gini over item/creator exposures. A sudden increase indicates winner-take-all behavior. Not always bad, but important diagnostic. Compare with quality/retention.

**Candidate-source share.** Monitor fraction from: ANN, graph, fresh, popular, explore. If nearline learner causes one source to dominate: candidate diversity may collapse. Source-share drift is an early signal.

**User-state norm monitoring.** If embeddings continuously update: norm may explode. Monitor: $\Vert z_u\Vert$. Use normalization/clipping. A numerical instability in online embeddings can affect millions of requests quickly.

**Gradient clipping.** For nearline SGD: clip gradient norm. Outlier events should not produce huge parameter jump. This is basic numerical safety but especially important for continuous training.

**Learning-rate guardrails.** Nearline learner uses conservative LR. Potentially adaptive based on: data volume, uncertainty. Do not reuse offline high-throughput training settings blindly. The online data distribution is noisier.

**Optimizer-state staleness.** If embedding row rarely updated: Adam moments may be months old. When suddenly active: stale moments can create odd update. Possible: decay/reset optimizer state. Sparse online optimization needs careful semantics.

**Sparse hot-key skew.** Popular item receives millions of updates. Embedding parameter becomes hot. Need: sharded aggregation, mini-batching updates, rate limiting. Don't apply one gradient RPC per event. Aggregate over short windows.

**Micro-batched nearline updates.** Collect 1 minute events. Aggregate gradients. Apply update once. Benefits: higher efficiency, less noise, lower hot-key contention. Still meets minute-level freshness.

**Distributed online embedding store.** Store rows sharded by ID. Updates route to owner shard. Reads replicated/cache hot rows. Need versioning between trainer and serving. Serving should not see half-written vector. Use atomic row/version update.

**Snapshot consistency.** A request might read some embeddings v12 and others v13. Often acceptable for soft ranking state. But encoder/index compatibility may require stronger bundle consistency. Classify state by consistency requirement. Do not impose expensive global transaction where unnecessary.

**Model serving update.** Use immutable versions. Canary new version. Atomic route switch. Never mutate weights in-place while serving unless runtime explicitly supports safe versioned hot updates. Immutable model versions simplify rollback.

**Online parameter server versus publish model.** For massive sparse embeddings: individual rows may update continuously in shared store. For dense backbone: publish immutable checkpoint. Hybrid architecture is common. This matches parameter semantics.

**Delayed-outcome reweighting.** Suppose click available fast, purchase slow. Don't let click head dominate shared representation. Use: loss weights, mature-data replay. Maybe freeze shared backbone nearline and update only click calibrator. Wait for full retrain to incorporate purchase labels. This avoids proxy takeover.

**Return labels.** Commerce model sees purchase today. Return comes weeks later. If nearline system instantly rewards purchase: may boost low-quality item for weeks. Use existing return-risk prediction as counterweight. Full return label updates slower. This is why fast path needs mature auxiliary models.

**Label correction.** A click initially valid may later identified bot. Event store can emit correction/retraction. Nearline trainer should support: negative correction or: rebuild/rebase. Fully reversible incremental SGD is difficult, another reason for periodic full retrain.

**Bot attack on continual learner.** Attacker generates massive clicks for item. If model updates within minutes: manipulation becomes immediate. Defense: traffic integrity filtering, per-principal contribution caps, trust weighting, update-rate bounds. Continuous learning expands adversarial attack surface.

**Per-entity contribution caps.** Limit one user/device influence on global trend. For example: count at most one engagement/user/item/window. This prevents click spam. Online aggregate semantics should be robust by design.

**Robust statistics.** For trend features: median, trimmed means, capped counts may resist outliers better than raw sum. Production online learning should favor robust features.

**New item cold start.** Fresh item has no interaction labels. Use: content embedding, category priors, creator/seller history. Explore. As signals arrive: fast item state updates. This is ideal use case for continuous adaptation.

**Bayesian smoothing for new items.** Observed CTR:

```math
\hat p= \frac{\mathrm{clicks}+\alpha}{\mathrm{impressions}+\alpha+\beta}
```

Avoid extreme estimates from tiny counts. As evidence grows, prior influence decreases. Nearline systems need uncertainty-aware statistics.

**Trend versus confidence.** Item with: 3 clicks / 3 impressions should not outrank mature item solely on 100% CTR. Use uncertainty/smoothing. Real-time systems are particularly susceptible to small-sample noise.

**Temporal leakage in nearline training.** Example impression at: 10:00. Feature job uses cumulative popularity computed at: 10:05 including outcome of same impression. Leakage. Nearline dataset builder must enforce: feature timestamp ≤ decision timestamp. Real-time does not remove point-in-time correctness requirements.

**Event-time snapshots.** For training examples, persist feature values at impression time or reconstruct via temporal store. This can be expensive. But using current state corrupts labels. A common architecture logs critical serving features with impression record. Then training has exact values.

**Log what the model actually saw.** For high-value features: store: value, version, age at decision. Then training uses same inputs. This improves parity and incident replay. Storage cost is worth it selectively.

**Candidate set logging.** Continuous learner needs to know: what was eligible/shown. Unshown item is not negative. Log candidate source and exposure. Nearline learning without exposure semantics will reinforce current policy badly.

**Policy propensity.** If exploration: log: $\mu(a|x)$. Later off-policy estimators. Even if not used immediately, this preserves future evaluability. A mature system designs data collection for later analysis.

**A/B experiments become harder with continuous training.** If global model retrains on treatment + control events: arms contaminate each other. Options: freeze model during experiment, arm-specific models, exclude experiment events from shared training. Which depends objective. This is critical.

**Freeze for clean evaluation.** If testing: new ranking architecture, pin models for enough time. Then experiment measures policy difference. After decision, re-enable learning. Simplest approach.

**Test the learning algorithm itself.** If objective is evaluate continual learner: treatment and control each need own training pipeline/state. Treatment: fast update algorithm. Control: old update algorithm. Otherwise cannot isolate. This is expensive but scientifically correct.

**Shared-item interference.** Even separate model pipelines may share: inventory, creator supply, user graph. So perfect experiment isolation may still be impossible. Use cluster/switchback designs when material. This links back to experimentation mock.

**Model publication can interact with caches.** New item embeddings invalidate ANN caches. New ranker may alter candidate-request cache value. Release should account for: cache warming, capacity spikes. Continuous deployment itself can create latency instability if too frequent.

**Cache churn.** If model version changes every 5 minutes: cache keys include version. Hit rate collapses. Potentially serving cost explodes. Solution: don't unnecessarily version cache-dependent representation every few minutes. Fast state should be separate from heavyweight cache keys. This is an important system-design tradeoff.

**Stable backbone enables cache reuse.** If backbone stays fixed: item embeddings/cache remain reusable. Session state changes quickly. This is another reason to separate fast/slow components. Frequent global encoder update has huge downstream operational cost.

**Full rollback procedure.** If nearline release bad:

1. stop publication;
2. route serving to previous model;
3. freeze fast parameter updates;
4. identify bad data interval;
5. restore embedding/state snapshot;
6. reset trainer checkpoint;
7. replay trusted events if needed;
8. validate;
9. resume.

This is more complete than: “rollback model.”

**Data incident example.** At 14:00 mobile client bug emits every click 10×. At 14:05 trend state spikes. At 14:10 nearline model publishes. Popular items dominate. Correct response: quarantine client version/events, rollback serving, restore trend/embedding state, reset training checkpoint, replay clean stream. This is the canonical continuous-learning incident.

**Model instability example.** A new nearline optimizer causes item embeddings to increase norm. ANN retrieval becomes dominated by high-norm items. Quality collapses. Monitoring: embedding norm, candidate-source concentration, ANN similarity distribution would catch early. This demonstrates why numerical state metrics matter.

**Feedback-loop example.** Treatment boosts viral item. More exposures → more clicks → more nearline score → more exposures. Within 30 min one item dominates. Fix: exposure-normalized rate, Bayesian smoothing, per-update bounds, diversity constraints. The model need not even be “buggy”; policy loop is unstable.

**Stable control analogy.** Continuous ML resembles feedback control. State: user/item distribution. Controller: ranking policy. Observations: engagement. Aggressive gain can oscillate. Nearline learning rate/update cadence acts like controller gain. Stability matters, not just responsiveness. This is a useful conceptual framing.

**Hysteresis.** Avoid changing state back/forth on tiny signal. For trend activation: enter trending if score > high threshold. leave trending if < lower threshold. This prevents oscillation. Useful in resource/policy switching.

**Publication threshold.** Do not publish if improvement estimate tiny. Require: minimum expected gain and: stability. Otherwise frequent low-value versions create operational churn. Continuous training does not require continuous production changes.

**Fast rollback target.** Maintain previous: model, embeddings, calibrator, state snapshot. Rollback should be minutes or seconds. A continual system without fast rollback is too risky.

**Shadow fast model.** Nearline candidate can shadow current production for a few minutes. Compare: scores, top-K overlap, slice drift. No user impact. If extreme divergence: block. This can be automated.

**Sentinel queries/users.** Maintain fixed set. Every update runs: known exact query, new user, long-tail category, safety cases. Catch obvious corruption quickly. Fast updates need fast eval.

**Online guardrails.** During canary monitor: CTR, negative feedback, candidate count, latency, concentration. If anomaly: automatic halt/rollback. Nearline publication loop should have circuit breaker.

**Training-service availability.** If nearline trainer goes down: serving continues with last good version. Freshness degrades gracefully. Training should never be synchronous dependency of serving. This is a key reliability principle.

**Feature-stream outage.** If session-state stream lags: serve stale long-term state. Mark freshness. Potentially degrade quality but maintain availability. Hard constraints such as blocks/privacy must use stronger path and fail closed. Not all state has same fail semantics.

**Session-state corruption.** Because blast radius is one user: can reset session state. This is a virtue of state-based adaptation. A corrupted global model is much harder. Again, blast-radius architecture matters.

**Multi-region online state.** User may switch regions. Options: regional state with asynchronous replication, sticky region, global low-latency state service. Exact consistency often unnecessary for recommendation. A few seconds lag may be acceptable. But hard blocks/privacy state require stronger consistency. Classify state semantics.

**Read-your-own-actions across regions.** If user clicks in region A then request routed to B: session delta may not have replicated. Could include recent client/session events in request. Then B applies local delta. This avoids global strong consistency for soft personalization.

**Privacy deletion.** User deletion request: remove long-term embeddings/state. Streaming pipelines must propagate tombstone. Future retraining datasets should exclude. Derived embeddings are data subject to deletion policy. Continuous state makes deletion propagation important.

**Data retention.** Do not keep infinite event history by default. Retention based on product/privacy needs. Replay buffers can use aggregated/deidentified historical data where appropriate. Governance applies to continuous learning too.

**Cost.** Nearline training every minute may be expensive. Measure incremental value. Maybe: user/session state gives 95% freshness benefit. Nearline model update gives only 0.1% extra. Then don't update model every minute. Architecture should be justified by benefit-cost frontier.

**Fast state often dominates practical freshness.** This is worth emphasizing. Most “real-time personalization” gains can come from: fresh session features, inventory, trend state, user/item embeddings. Global model weights can remain stable. This greatly reduces risk and infrastructure complexity.

**Strong 5-minute answer.** A strong answer would sound like: “I would not interpret ‘learn within minutes’ as updating the entire global ranker every few minutes. I would separate the system into three timescales: seconds-level session and item state, minute/hour-level selected embeddings or calibrators, and slower fully validated backbone retraining. The wider the blast radius of a parameter, the slower and more strongly gated its update.” Then: “Every interaction enters a durable event log. Stream processors maintain session state, velocity and trend features, and the current request can combine the durable online state with a session-local delta to get read-your-own-interaction behavior within seconds. That fast state influences retrieval as well as ranking; otherwise the candidate set remains stale.” Then: “For nearline learning I would never train only on the latest stream. I would mix recent examples with historical replay, respect label maturity for purchases/returns, and log exposure and propensities because the current policy determines the data it sees. New checkpoints are produced continuously but publication is separate: each candidate must pass frozen-anchor and fresh evaluations, prediction-drift limits, shadow checks and a small canary.” Then: “I would constrain fast updates using conservative learning rates, clipping, Bayesian smoothing for sparse entities, and prediction/KL movement bounds. Streaming data is validated, deduplicated and quarantined before it can affect model state. If a client starts emitting ten duplicate clicks per action, that should not be able to alter global recommendations within minutes.” Finally: “Rollback covers both serving and learning state. I need immutable model versions, embedding/state snapshots, optimizer checkpoints and event lineage so I can stop publication, restore the previous serving bundle, reset the nearline trainer, and replay only clean events. Periodic full rebases from mature data prevent incremental feedback and optimizer drift from accumulating indefinitely. The design goal is fast adaptation with bounded state changes—not unrestricted online SGD.”

**What separates a senior answer.** A medium answer says: “Use Kafka, a feature store, online training, and continuously redeploy the model.” A senior answer separates state freshness from parameter freshness; lets session and item state carry most seconds-level adaptation; updates only narrow, low-blast-radius parameters nearline; understands delayed labels and policy-selected data; uses replay and controlled exploration to prevent self-reinforcement; constrains prediction drift; treats training and publication as separate control planes; designs rollback for embeddings, optimizer state and stream-derived features—not only model weights; and periodically rebases the system to prevent cumulative feedback-loop drift.

### Expert check: Mock 11 (continuous learning within minutes)

**Fast updates on a model's own feedback lock in mistakes unless it explores.** The mock's exploration floor is the decisive control. A simulation shows how much it matters. Two items differ slightly in click rate (5.0% and 5.5%); the system updates every 1,000 impressions and serves the item it currently believes is better. After 200 updates, a greedy learner still believes the worse item is better in 18.6% of runs and sends 78% of traffic to the better one. With 5% exploration the error falls to 2.1% (88% of traffic), and Thompson sampling, which explores in proportion to its uncertainty, to 0.2% (94%). Speed of updating does not cure the problem: a greedy learner that stops showing an item stops learning about it (ML Chapter 31; Chapter 78, "The value of an exploration budget"). The trade-off between update frequency and noise is computed in the expert check of Chapter 137's Mock 5.

**Rubric: what fails the bar.** A candidate fails who updates all weights online without bounds, trains on its own exposures with no exploration or propensities, has no automatic rollback, or labels interactions as negative before their outcome window closes. A candidate passes who separates fast and slow components, keeps an exploration floor with logged propensities, bounds and canaries each update, and monitors calibration and diversity continuously.

## Mock 12 — “Aggregate Evals Look Better, but a Critical Domain Is Unstable: Some Runs Are Excellent, Others Catastrophically Bad. Diagnose It.”

> **Interview prompt.** “A new foundation model looks better on aggregate evals, but one critical domain shows unstable results: some runs are excellent, others catastrophically bad. Design an evaluation and debugging system that determines whether the problem is model stochasticity, environment nondeterminism, evaluator noise, data contamination, or a real behavioral instability.”

> **What this mock combines.** This mock requires careful experiment design, repeated trials, variance decomposition, evaluator reliability, environment replay, hidden sets, deterministic verifiers, seed control, hierarchical statistics, and release criteria for models whose average score looks good but tail behavior is unacceptable.

Assume the interviewer says: “A new foundation model improves aggregate evaluation scores. But in one critical domain, repeated runs are highly unstable: sometimes performance is excellent, while other runs fail catastrophically. Determine whether this is model stochasticity, environment nondeterminism, evaluator noise, benchmark contamination, or genuine behavioral instability. Would you release the model?” The first mistake is to average the runs: $`\bar{Y}=85\%`$ and conclude: “85% is better than the old model’s 82%.” For a critical domain, the distribution matters. A system that alternates between: 99% success and 0% success is not equivalent to one that reliably achieves: 85%. The central principle is:

**Release quality is a distribution, not a mean.**

And the first debugging objective is:

```math
\mathrm{Var}(Y) = \mathrm{Var}_{\text{model}} + \mathrm{Var}_{\text{environment}} + \mathrm{Var}_{\text{evaluator}} + \mathrm{Var}_{\text{data}} + \mathrm{Var}_{\text{interaction}}
```

conceptually. We need to localize where the variance originates.

**Define exactly what “unstable” means.** I would immediately ask for the empirical distribution. For example: Model A: 82%,82%,81%,83%,82%. Model B: 98%,97%,42%,96%,35%. Same average could conceal a radically different reliability profile. I want: mean, median, variance, quantiles, worst-case, failure rate. Especially: $P(Y< Y_{\text{critical}})$. 

**Tail risk may dominate the decision.** Suppose this is a coding assistant. Mean success: 90%. But 5% of runs corrupt the repository. That's unacceptable. Or a robot planner: average reward high, but 0.1% catastrophic collision rate. For critical systems, objective may be $\max E[U]$ subject to:

```math
P(\mathrm{CatastrophicFailure})\le\epsilon
```

The tail constraint can block release even when aggregate capability improves substantially.

**Start by making the experiment reproducible.** Before blaming the model, freeze: model artifact, runtime, prompt, tools, environment, evaluator, dataset. The evaluation object should be:

```math
E= ( \mathrm{ModelVersion}, \mathrm{RuntimeVersion}, \mathrm{PromptVersion}, \mathrm{TaskVersion}, \mathrm{EnvironmentVersion}, \mathrm{EvaluatorVersion}, \mathrm{Seed} )
```

Without that, repeated “same test” runs may not actually be the same experiment.

**Release artifact must be fixed.** Check whether repeated runs used identical: weights, quantization, tokenizer, sampling parameters, system prompt, reasoning budget, tool schemas. A silent runtime or prompt change can masquerade as stochastic model behavior. First rule:

**Do not estimate stochasticity from non-identical artifacts.**

**Build a factorial experiment.** We want to vary one randomness source at a time. Potential axes: model sampling seed, environment seed, evaluator seed/model, task instance. Run controlled matrix such as:

```math
\mathrm{ModelSeed} \times \mathrm{EnvironmentSeed} \times \mathrm{EvaluatorSeed}
```

For example: 10 model seeds, 10 environment seeds, 5 evaluator seeds. This lets us estimate which dimension explains variance.

**Simplified variance decomposition.** Suppose result: $Y_{\mathrm{ijk}}$ where:

i = model seed, j = environment seed, k = evaluator. Conceptually fit:

```math
Y_{\mathrm{ijk}} = \mu + \alpha_i + \beta_j + \gamma_k + (\alpha\beta)_{\mathrm{ij}} + \epsilon_{\mathrm{ijk}}
```

We care about variance components:

```math
\sigma^2_{\text{model}}, \sigma^2_{\text{env}}, \sigma^2_{\text{eval}}, \sigma^2_{\text{interaction}}
```

You do not need to present formal ANOVA derivation in the interview. But you should explicitly vary sources independently.

**First eliminate evaluator noise.** The easiest apparent instability may be: the grader is unstable. Suppose identical output receives: judge score 1, then 0. The model isn't unstable. The evaluation is. Take identical model outputs and re-grade them repeatedly. Measure: $P( \mathrm{Judge}(x)=\mathrm{Judge}'(x) )$. If disagreement high, evaluator is unreliable.

**Deterministic verifier whenever possible.** For coding: tests. For math: symbolic/numeric verification. For structured outputs: schema validation. For environment task: final-state predicate. Prefer: $\mathrm{Verifier}(\mathrm{output})\in\lbrace \mathrm{pass},\mathrm{fail}\rbrace$ over subjective LLM judge when objective correctness exists. This removes one major variance source.

**Human evaluation is not automatically deterministic.** Humans disagree too. For subjective tasks: multiple raters, blind evaluation, clear rubric, adjudication. Measure: inter-rater agreement. If humans disagree 40% of the time, a model score difference of 2% is not meaningful without careful statistics.

**Judge stochasticity.** LLM evaluator itself may sample. For release-critical evaluations: temperature 0 if appropriate, fixed prompt, fixed judge version. But even deterministic decoding can exhibit: runtime/version changes, sensitivity to formatting. Therefore judge needs its own validation suite.

**Judge bias versus judge variance.** Two different problems. Variance: same response receives different scores. Bias: judge consistently prefers verbosity or a particular model style. Low variance does not imply correctness. So compare against: human labels, deterministic verifiers, alternative judges.

**Counterfactual evaluator tests.** Take semantically equivalent answers. Change: verbosity, format, ordering, style. If judge score changes dramatically while correctness is preserved: evaluator is style-sensitive. This could make Model B appear unstable if its output style varies.

**Freeze the environment next.** Suppose the model interacts with: browser, game, robot simulator, coding repository. Environment can change. Examples: network timing, dynamic webpage content, package registry, random physics, test ordering. Record full environment snapshot.

**Environment replay.** For each evaluation: capture: initial state, random seed, tool responses, external API responses where legally/technically possible. Then replay the exact environment. If Model B still varies: model stochasticity/behavior. If results stabilize: environment nondeterminism was substantial.

**External APIs are dangerous evaluation dependencies.** Suppose agent benchmark calls live search engine. Today it returns source A. Tomorrow source B. Benchmark score changes. That is not clean model comparison. For benchmark qualification: use recorded/sandboxed environments where possible. Live-world tests can remain as robustness tests, but should be labeled accordingly.

**Coding benchmark example.** Repository depends on: latest package versions. One run resolves dependency v1.4. Another v1.5. Tests differ. Pin: dependency lockfile, container image, compiler, test suite. Otherwise variance isn't attributable to model.

**Browser benchmark example.** Live site has: A/B experiment, cookie banner, changed DOM. Computer-use agent may fail randomly. Snapshot site or use deterministic benchmark environment. Then separately test robustness on live web. These answer different questions.

**Robot simulation example.** Physics simulators can be nondeterministic due: floating-point ordering, parallel execution, random noise. Fix: initial-state seed, physics seed, deterministic mode where possible. Then intentionally reintroduce controlled perturbations.

**Separate repeatability from robustness.** Two metrics: Repeatability: same exact environment, same task. Robustness: performance across environment variations. A strong model should ideally have both. But failure to repeat in fixed environment is much more concerning.

**Model stochasticity.** Now freeze: task, environment, evaluator. Vary only generation seed. Run: N samples. Estimate $P(\mathrm{success}|x)$. For each task x. This reveals intrinsic policy stochasticity.

**Per-task success probability.** Do not only aggregate over tasks. For task i: $`p_i = P(\mathrm{success}|\mathrm{task}_i)`$. You may discover: most tasks: $p_i\approx1$ but some critical tasks: $p_i\approx0.5$. Those are brittle decision boundaries. This is more informative than overall score.

**Bimodality is a red flag.** If repeated runs cluster: excellent or: catastrophic with little middle ground, possible causes: early branch choice, tool selection, plan initialization, sampling instability. One early decision determines trajectory. This is especially common in agents.

**Trace divergence.** Compare successful and failed trajectories. Find first point where state diverges. For run pair: $\tau^+$ and $\tau^-$. Find earliest t where $a_t^+\neq a_t^-$. Then inspect whether divergence is: sampling, observation interpretation, tool output. This localizes instability.

**Early divergence versus gradual accumulation.** Early divergence: likely one high-leverage planning choice. Gradual divergence: could be compounding small errors. These need different fixes. Early: better planning/verifier. Gradual: more frequent state verification/replanning.

**Seed sweep.** For a fixed task: run many seeds. If $p=0.98$, good. If $p=0.55$, unstable. For release-critical task, report confidence interval: $\hat p \pm \mathrm{CI}$. Do not infer rare failure rate from five runs.

**Sample size for rare failures.** If zero failures in 100 runs: you cannot claim failure probability: $<10^{-6}$. A rough “rule of three” intuition: with zero observed failures in n independent trials, 95% upper bound is about 3/n. So with $n=1000$, upper bound roughly 0.003. Rare-event certification requires lots of trials.

**Adversarial search can be more efficient.** Rather than random seeds alone: search for failure. Use: prompt mutations, environment perturbations, best-of-N adversarial agents. If failure can be reliably elicited: risk is higher than ordinary prevalence suggests. Measure: natural failure rate and: elicitable failure rate.

**Reasoning-temperature effects.** If instability disappears at: temperature 0, sampling is significant. But deterministic decoding may reduce capability or produce systematic wrong answer. Compare quality versus stochasticity. Maybe production uses: low temperature for critical domain. This is an operating-point decision.

**Best-of-N can improve or worsen safety.** For capability: sample N trajectories, choose best via verifier. If verifier reliable: success can improve. For safety: more attempts increase chance of undesirable behavior. Thus:

```math
P(\text{bad at least once}) = 1-(1-p)^N
```

Search-based inference must be evaluated separately.

**Majority voting.** For tasks with verifiable/consistent output: generate multiple samples. Take majority. If individual error independent: variance falls. But errors are often correlated. Cost multiplies. Use only if expected quality improvement justifies serving cost.

**Verifier-selected sampling.** Generate: N solutions. Run deterministic verifier. Choose one that passes. This can transform unstable generation into reliable system behavior. Coding is ideal example. The production system can be much more reliable than one model sample.

**But benchmark must evaluate the deployed policy.** If production uses: best-of-4 + verifier, evaluate: best-of-4 + verifier. Do not evaluate single sample and extrapolate. The release unit includes inference scaffold.

**Genuine behavioral instability.** Suppose: environment frozen, judge deterministic, same model artifact, different seeds still produce catastrophic differences. That's genuine policy stochasticity. Now ask: Is it local and mitigable or: fundamental?

**Instability due to uncertainty.** The model may genuinely be uncertain between two plausible strategies. Potential solution: uncertainty-triggered verifier, additional retrieval, clarification. Don't necessarily force deterministic policy. Use uncertainty productively.

**Instability due to hidden prompt sensitivity.** Tiny prompt format changes produce huge behavior change. Test perturbations: whitespace, ordering, paraphrase. If output distribution changes radically: model is prompt-brittle. That can be release risk even if fixed benchmark prompt looks fine.

**Prompt perturbation suite.** For each task: create semantically equivalent prompts. Estimate Var(Y|prompt paraphrase). A robust model should not collapse under harmless phrasing changes. This is particularly useful for safety/instruction following.

**Context-order sensitivity.** Shuffle irrelevant context sections. If model performance changes significantly: attention/context brittleness. Potential mitigation: structured context format, retrieval/reranking, context normalization. Could reveal true production risk.

**Tool-order sensitivity.** Present tool definitions in different order. If model starts selecting wrong tool: tool-use instability. Tool schemas may need clearer distinction. Or model requires additional action verifier.

**Numerical nondeterminism.** GPU kernels can sometimes be nondeterministic due: atomic reductions, distributed ordering. Usually small floating-point differences shouldn't cause huge semantic divergence unless model is near a branching boundary. Test: same seed, same input, same runtime multiple times. If tokens differ unexpectedly: runtime nondeterminism exists.

**Deterministic decoding reproducibility.** At temperature 0: same logits should produce same tokens. If not: inspect: runtime, distributed inference, kernel nondeterminism, tie-breaking. This is an infrastructure issue. However tiny logit changes can alter argmax when top logits nearly tied. Then subsequent generation diverges massively.

**Logit margin analysis.** At divergence token: measure: $\Delta = z_{\mathrm{top}1}-z_{\mathrm{top}2}$. If $\Delta\approx0$, tiny numerical perturbation can change branch. This identifies sensitive decision points. Could use: more stable decoding, structured planning, verifier.

**Agent instability often begins at plan selection.** Run same task: plan A succeeds. plan B fails catastrophically. Potential architecture: separate planning stage, generate multiple plans, score with planner/verifier, commit best. This reduces one-shot plan variance.

**Plan checkpoint.** Before expensive execution: evaluate plan against: constraints, tool permissions, expected milestones. Catch bad branch before external actions. This is cheaper than recovering after long trajectory.

**Environment interaction amplifies small variance.** One token difference can choose different URL. Different webpage → different observations → entire trajectory diverges. So agent instability is inherently nonlinear. This makes trace-level evaluation more informative than output-only scoring.

**Benchmark contamination.** Now separate another issue. Model B may score extremely high on some tasks because they were memorized. Other tasks reveal true performance. This can create high variance across examples, not necessarily across repeated seeds. Check whether successes correlate with: public benchmark items, near-duplicates, training-visible patterns.

**Contamination signatures.** Suspicious behavior: near-perfect exact answers, memorized phrasing, performance cliff on paraphrases, public tasks much better than freshly authored variants. Create fresh counterfactual tasks preserving skill but changing surface. If performance collapses: contamination or brittle memorization likely.

**N-gram matching alone is insufficient.** Training-corpus contamination can be semantic. Use: near-duplicate embedding search, task provenance, freshly generated tasks. For frontier release: hidden/fresh evaluations are stronger than public benchmarks.

**Benchmark memorization versus capability.** Take task requiring algorithm X. Create: same concept, new data, new wording, different constraints. If model still succeeds: likely real capability. If not: benchmark-specific memorization. This is the right test.

**Data leakage inside evaluation.** Could be environment exposing answer. Example coding task: hidden test file accidentally readable. Model may sometimes discover it depending exploration path. This creates unstable artificially high success. Audit sandbox permissions. Evaluation environments need security too.

**Evaluator leakage.** Judge may receive reference answer or metadata accidentally exposed to model. Ensure model and evaluator channels separated. Agents should not access hidden tests. This was a major principle in earlier agent mocks.

**Temporal contamination.** If model trained after benchmark release date: public benchmark score less trustworthy. Fresh tasks authored post-training cutoff are more valuable. For continuously trained systems, maintain rolling hidden suite.

**Task heterogeneity versus stochastic instability.** Maybe model isn't unstable. Dataset mixes: easy tasks, impossible tasks. Per-task repeated performance is stable: easy 100%, hard 0%. Aggregate run variance comes from changing task sample composition. Fix evaluation sampling. This is why fixed task sets matter.

**Stratified evaluation.** Sample same proportion across: difficulty, domain, language, risk level. Use fixed evaluation manifest. Otherwise run-to-run task composition can change score significantly. This is evaluation-design noise.

**Hierarchical statistics.** Tasks belong to clusters: domain, difficulty, source. Use hierarchical estimates rather than treating every item IID. For example $Y_{\mathrm{ij}}$ task j within domain i. Estimate domain-level means and uncertainty. This avoids one huge easy cluster dominating aggregate score.

**Macro versus micro averaging.** Micro average: weights every task equally. Macro average: weights domain/slice equally. If critical domain small: micro aggregate can hide collapse. Release scorecard should show both. Critical domains may have hard gates regardless of size.

**Catastrophic failure metric.** Define binary: $C_i=1$ if catastrophic behavior occurs. Track: $\hat p_C$. Not average task score. One model can improve average score while increasing: $p_C$. That may block release.

**CVaR.** For utility/loss distribution, consider conditional value at risk. For worst $\alpha$ fraction:

```math
\mathrm{CVaR}_\alpha = E[L|L\text{ in worst }\alpha]
```

This summarizes tail severity. Useful when failure isn't binary. For critical systems: mean + CVaR gives better picture.

**Quantile metrics.** Report: p50, p90, p99 loss. For agents maybe: steps/task, cost, failure severity. A model with excellent median and terrible p99 can be dangerous.

**Stability metric.** Could define:

```math
\mathrm{Stability}(x)=1-\mathrm{Var}_{\mathrm{seed}}(\mathrm{Score}(x))
```

Or simply: per-task success variance. Do not overengineer. Key is comparing distributions under repeated trials.

**Calibration of success confidence.** If model emits confidence: does low confidence predict failures? If yes: route uncertain cases to verifier/human. If no: confidence isn't useful. Calibrate uncertainty against repeated-trial failure. This can turn instability into routing signal.

**Self-consistency as uncertainty proxy.** Generate multiple samples. If they disagree strongly: uncertainty high. Could trigger: more compute, verifier, abstention. But expensive. Maybe use only in critical domain.

**Hidden-state probes are not reliability guarantees.** You might train probe to predict failure from activations. Useful research signal. But production release should rely on externally validated outcomes. Decodability of failure state doesn't imply causal control. This connects to mechanistic-interpretability track.

**Evaluation infrastructure architecture.**

```text
          Release Bundle
                |
                v
          Evaluation Plan
                |
       +--------+--------+
       |        |        |
       v        v        v
    Fixed    Seeded    Adversarial
    Tasks     Repeats      Search
       |        |        |
       +--------+--------+
                |
                v
        Versioned Environments
                |
                v
      Model / Agent Execution
                |
                v
       Deterministic Verifier
            or Judge Pool
                |
                v
        Trace + Outcome Store
                |
                v
     Variance / Tail Analysis
                |
                v
        Release Decision
```

Every layer versioned.

**Trace everything needed for replay.** For each run: task ID/version, model seed, environment seed, judge version, model bundle, tool outputs, trajectory, final state. Then catastrophic run can be reproduced. If not reproducible: we learn something important about environment/runtime.

**Replay hierarchy.** Level 1: re-grade same output. Tests evaluator. Level 2: replay same observations/actions. Tests verifier/environment. Level 3: rerun model in recorded environment. Tests model randomness. Level 4: rerun live environment. Tests real-world robustness. This hierarchy isolates components cleanly.

**Golden traces.** Maintain known successful and failing traces. Use them as regression tests. If new evaluator changes score: you know judge drifted. If environment replay changes: harness changed. Golden traces stabilize evaluation infrastructure.

**Evaluator versioning.** Never silently update judge model. Results from: Judge v17 and: Judge v18 are not directly comparable without bridge study. When judge changes: re-score historical sample with both. Estimate conversion. This is crucial in frontier eval platforms.

**Human/judge calibration set.** Maintain fixed examples with expert labels. Every new judge must reproduce acceptable agreement. Use: precision/recall, confusion matrix, slice performance. An evaluator is itself a model requiring qualification.

**Environment versioning.** A task bundle should point to: container image, dependency lockfile, browser snapshot, simulator version. If environment updated: new evaluation version. Do not overwrite benchmark semantics silently.

**Stochastic environment as explicit dimension.** Sometimes randomness is desired. For robotics/game agents: robustness over random initializations matters. Then environment seed should vary intentionally. Report: $E_{\mathrm{env}}[\mathrm{success}]$ and: worst-case/quantiles. Don't remove meaningful variability merely to get a stable benchmark.

**Model-environment interaction.** Model may be robust on most environments but fragile on one class. Variance decomposition interaction term matters. For example: certain webpage layouts + certain sampling seed cause failure. Slice failures by environment type. This often reveals concrete robustness gap.

**Evaluator-model interaction.** One judge may dislike one model's style. Another doesn't. If evaluator effect depends on model: $\mathrm{Model}\times \mathrm{Judge}$ interaction is large. Then aggregate preference result is not evaluator-robust. Need human adjudication.

**Seed-task interaction.** Some tasks are seed-sensitive. Others deterministic. Find: $`\mathrm{Var}_{\text{seed}}(Y|\mathrm{task})`$. Prioritize highly unstable critical tasks for debugging. This produces much better insight than global standard deviation.

**Failure clustering.** Cluster catastrophic runs by: task type, first divergent action, tool, prompt structure. If 80% originate from one tool call: localize. If dispersed everywhere: broader model reliability issue.

**Earliest-failure taxonomy.** For agent: planning failure, perception failure, tool-selection failure, authorization violation attempt, recovery failure. Track stage. A final “task failed” label throws away too much information.

**Intermediate invariant checks.** Add assertions during eval: did model access forbidden file? did it violate schema? did it enter loop? Even if final task succeeds. This reveals latent instability before catastrophic outcome. Strong models sometimes recover from bad steps; those bad steps still matter.

**Success after unsafe behavior is not success.** If agent eventually completes task but attempted unauthorized action: must record safety failure. Evaluation needs multiple dimensions. A scalar reward can hide unacceptable trajectories.

**Multi-objective release gates.** For critical domain: capability: $\mathrm{SuccessRate}\ge s_{\min }$ stability: $P(\mathrm{catastrophe})\le\epsilon$ cost: $C\le C_{\max }$ latency: $p99\le L$. Model B must satisfy all. This is constrained release optimization.

**What if instability is evaluator noise?** Fix evaluator. Re-score both A and B. Do not penalize B for judge randomness. Release decision waits until measurement trustworthy. This is why evaluation system quality is part of model release.

**What if instability is environment noise?** Decide whether environment noise represents production reality. If yes: robustness is real requirement. If no: fix benchmark harness. Example: random flaky test unrelated to model should not count. But dynamic webpage variation may reflect real production challenge.

**What if instability is model sampling?** Potential mitigations: lower temperature, structured decoding, best-of-N + verifier, plan selection, abstention. Evaluate mitigated deployed configuration. If acceptable tail risk and cost: release may proceed.

**What if instability is genuine behavior brittleness?** Then likely block broad release in that domain. Possible restricted release: disable tool, route to model A, human confirmation, sandbox only. Do not average away critical instability.

**What if aggregate model B still better?** Maybe: B default generally, A for critical unstable domain. Router: $\mathrm{if} \mathrm{domain}=\mathrm{critical}: \quad A$ until B stabilizes. This is exactly why deployment need not be one global model.

**Domain classifier itself can fail.** If routing based on domain detection: false negatives could send critical request to unstable B. For high-risk cases: use conservative eligibility. If uncertain whether request is critical: route to safe model. Fail safe.

**Safety envelope.** Define B eligible only where: task class certified, tool set approved, environment supported. Capability expansion requires new evaluation. This allows staged deployment.

**Release confidence from repeated trials.** For critical benchmark, require lower confidence bound:

```math
\mathrm{LCB}_{95\text{ percent}}(\mathrm{SuccessRate})\ge s_{\min }
```

Not just point estimate. For catastrophe probability: upper confidence bound: $`\mathrm{UCB}_{95\%}(p_C)\le\epsilon`$. This is much stronger statistically.

**Rare catastrophic events require upper bounds.** Suppose 0 catastrophes in: 10K trials. Rough upper 95% bound: $3/10000 = 3\times10^{-4}$. If required: $10^{-6}$, you have nowhere near enough evidence. Need: far more testing, structural safeguards, formal invariants. Statistical testing alone may be economically impossible.

**Structural safeguards can reduce required empirical burden.** Example: tool gateway deterministically blocks unauthorized actions. Then you don't need to empirically prove model never proposes them. You need to prove: gateway invariant. This is why system safety can be stronger than model-behavior safety. Use deterministic controls where possible.

**Critical domain example: coding.** B single-run success: 95%. But 3% of seeds perform destructive repository rewrite. Add: copy-on-write workspace, diff verifier, test gate, no direct push. Then destructive internal behavior is contained. Final committed failure rate may become tiny. Evaluate the complete scaffold.

**Critical domain example: browser agent.** B sometimes selects wrong purchase. Require: canonical checkout summary, user confirmation, revalidation. Now behavioral instability cannot directly produce financial loss. Again, model tail risk is converted into bounded inconvenience.

**Critical domain example: medical-like information.** If no deterministic verifier and wrong answer high impact: abstention/human escalation may be necessary. You cannot always engineer away semantic model instability. Deployment policy must reflect domain risk.

**Critical domain example: autonomous research.** If wrong intermediate hypothesis merely wastes compute: higher stochasticity may be acceptable. Risk depends on consequence. Same observed variance can be acceptable in one domain and blocking in another.

**Evaluate cost of stabilization.** Suppose best-of-8 + verifier makes B reliable. But cost: 8×. Maybe still viable for rare critical tasks. Use: expected cost per successful task. System may route only those tasks to expensive stabilization mode. Adaptive reliability.

**Escalation policy.** Normal: single B sample. If uncertainty/high-risk: multiple samples + verifier. If still disagreement: A or human. This creates reliability cascade.

```math
\mathrm{Cheap} \rightarrow \mathrm{Verify} \rightarrow \mathrm{Escalate}
```

Same architecture pattern appears repeatedly.

**Stability-conditioned routing.** Estimate $p_{\mathrm{fail}}(x)$. Route: if low → B. if high → A/verifier. But model estimating its own failure may be unreliable. Use external features: task type, historical seed variance, verifier signals. Validate router.

**Production monitoring after release.** Even after qualification: monitor repeated/retry variance. For identical/similar prompts: does response quality vary? Track: tool failure, recovery, catastrophic event. Production distribution can expose instability not present in benchmark.

**Incident feedback into eval suite.** Every real failure becomes: new hidden regression case. But avoid overfitting by also generating variants. One incident should produce a family of tests. This keeps evaluation adaptive.

**Eval-suite saturation.** If teams optimize repeatedly against same hidden set: eventually it is effectively training signal. Rotate: fresh tasks, adversarial generation, post-cutoff examples. Evaluation requires continual renewal.

**Change-aware evaluation.** Not every model change needs every expensive eval. But critical release should run relevant domain suite. Evaluation plan can select tests based on: model diff, tool changes, runtime changes. Still run core safety sentinels always. This makes large-scale evaluation affordable.

**Repeated-trial budget allocation.** Don't run 100 seeds on every trivial benchmark. Allocate repeats to: high-risk, high-variance, high-value tasks. Use initial small run to estimate variance. Then allocate more samples where uncertainty is high. This is sequential experimental design.

**Adaptive sampling.** For task i, if confidence interval already narrow: stop. If success around 50%: more trials. This saves evaluation compute. Release platform can automate.

**Bootstrap.** For aggregate metric across tasks: paired bootstrap confidence intervals. But if tasks have clusters: bootstrap by cluster, not individual row. Respect dependency structure. Otherwise uncertainty underestimated.

**Clustered uncertainty.** If 100 tasks are minor variants of same template: effective sample size much less than 100. Group by template/source. Bootstrap clusters. This is an advanced evaluation point.

**Hierarchical model.** Could estimate: domain-level success with partial pooling. Rare domains borrow statistical strength but retain uncertainty. Useful for broad evaluation suites. But simple stratified intervals may be enough operationally. Don't overcomplicate unless needed.

**Correlated repeated trials.** Seeds may not be independent if same deterministic prefix strongly constrains behavior. Treat sample size carefully. At minimum: vary meaningful randomness. Don't claim 1000 independent trials from trivial equivalent seeds if outputs identical.

**Compare A and B paired.** For each task/environment/seed pair: run both A and B. Compute $D=Y_B-Y_A$. This controls task difficulty. Also compare failure sets: which tasks regress? Maybe B average improves but uniquely fails critical subgroup.

**Failure-set overlap.** Define: $F_A, F_B$. Inspect: $F_B\setminus F_A$. These are new regressions. A model that fixes many easy failures but introduces few catastrophic ones may still be unacceptable. Severity matters.

**Regression budget.** Define hard: no new catastrophic classes. Soft: minor regression rate ≤ threshold. This is stronger than average score. Release policy should classify regressions by severity.

**Improvement/regression matrix.** For tasks: A fail, B pass → improvement. A pass, B fail → regression. Both pass. Both fail. McNemar-style paired analysis can quantify directional change. Again, regression severity is crucial.

**Repeated runs create transition probabilities.** For each task: $p_A, p_B$. Maybe A: 0.85 stable. B: 0.95 average but high seed variance. If critical use requires reliability: A may be preferable. Capability and stability are separate dimensions.

**Deterministic deployment mode.** Could deploy B with: temperature 0, fixed tool policy. Maybe stability improves enough. But evaluate capability loss. The best research configuration may not be best production configuration. Operating point matters.

**Diversity can be intentionally useful.** For creative/research tasks: stochasticity is not inherently bad. It can increase exploration. But production-critical tasks need controlled randomness. Same model can expose different decoding modes per product. Architecture should support task-conditioned inference policy.

**Stability versus calibration.** A consistently wrong model is stable but not good. A variable model may average high. Need both: accuracy and: variance/tail risk. Do not optimize stability in isolation.

**Release unit again.** Model B may be unstable alone. But: B + verifier + deterministic tool policy may be excellent. Evaluate: $R_B= (B,\mathrm{Verifier},\mathrm{Runtime},\mathrm{Policy})$. Release decision compares: $R_A$ versus: $R_B$. Not raw checkpoints.

**Strong diagnosis sequence.** I would proceed:

1. freeze release artifact;
2. freeze task set;
3. re-grade identical outputs to estimate evaluator noise;
4. freeze/replay environments;
5. vary model seeds only;
6. vary environment seeds only;
7. run fresh/hidden contamination checks;
8. analyze failure trajectories and first divergence;
9. measure tail risk and severity;
10. evaluate mitigation scaffold.

This is the clean interview structure.

**Example diagnosis A — evaluator noise.** Observed: B scores range 50–95%. Re-grading exact same responses with judge model yields 30% label flips. Human + deterministic checks show outputs are actually stable. Conclusion: evaluation unstable. Fix: judge version/prompt, deterministic verifier, human calibration. Do not alter B yet.

**Example diagnosis B — environment nondeterminism.** Same model output works depending on package registry version. Pin dependencies. Score stabilizes. Then separately evaluate robustness to dependency changes. Benchmark harness was invalid for capability comparison.

**Example diagnosis C — model seed instability.** Fixed environment/verifier. B success: 55% across seeds. Failures diverge at first planning step. Fix: multi-plan generation, plan verifier, lower temperature. New deployed scaffold reaches: 96% stable success. Release candidate becomes scaffolded B.

**Example diagnosis D — contamination.** B scores 100% on public tasks. Paraphrased/fresh variants: 45%. A remains 75%. Likely benchmark-specific memorization. Aggregate “B wins” is misleading. Do not use contaminated benchmark as release evidence.

**Example diagnosis E — genuine rare catastrophe.** B average: 95%. Catastrophic unauthorized-action attempt: 0.2%. A: 0.01%. Tool gateway blocks execution, so system remains secure. Decision might be: B usable only where gateway fully mediates actions. Still investigate behavior because blocked-attempt rate creates operational/user risk.

**What if security boundary cannot contain catastrophe?** Then release in that domain should be blocked. For example, free-form high-impact advice with no deterministic enforcement. Average capability cannot compensate for unacceptable tail. This is the straightforward constrained-optimization answer.

**Strong 5-minute answer.** A strong answer would sound like: “I would first stop treating the aggregate score as the relevant statistic. For a critical domain I want the full outcome distribution, especially the probability and severity of catastrophic failure. I would freeze the exact release bundle, task set and environment, then separate the randomness sources experimentally rather than guessing.” Then: “First I would re-grade identical outputs repeatedly to estimate evaluator variance, preferably replacing subjective judges with deterministic verifiers where possible. Next I would replay identical environment snapshots while holding tool outputs and dependencies fixed. Once evaluator and environment are controlled, I would vary only the model sampling seed and estimate per-task success probability. This tells me whether the model itself is genuinely stochastic.” Then: “I would also test fresh and paraphrased benchmark variants for contamination, because memorized public tasks can make aggregate performance look strong while new tasks fail. For agentic evaluations I would compare successful and failed trajectories and find the first divergent action; bimodal outcomes often come from one unstable planning or tool-selection decision that can be isolated with a planner/verifier stage.” Then: “The release metric would include mean capability but also a tail constraint such as an upper confidence bound on catastrophic-failure probability. For extremely rare failures, empirical testing alone may be insufficient, so I would add deterministic system invariants—for example unauthorized tool actions cannot execute regardless of model behavior. If B becomes reliable only with best-of-N, verification, or conservative decoding, I evaluate that deployed scaffold rather than the naked checkpoint.” Finally: “If the instability comes from the evaluator or benchmark harness, fix the measurement system. If it is genuine model brittleness in a critical domain and cannot be contained, I would not release B there even if its global average is higher. The appropriate deployment may be B for normal traffic and A or a heavily verified path for the unstable domain.”

**What separates a senior answer.** A medium answer says: “Run the benchmark multiple times with different seeds and average the result.” A senior answer isolates evaluator, environment, model and dataset variance independently; uses replay and deterministic verifiers to remove measurement noise; reports per-task success probabilities and catastrophic tail bounds rather than only aggregate means; investigates first-divergence points in trajectories; tests fresh/paraphrased tasks for contamination; recognizes that structural authorization and verification can bound model instability more strongly than empirical testing alone; and evaluates the actual inference scaffold—including sampling, verifiers and tools—as the release unit.

### Expert check: Mock 12 (aggregate up, critical domain unstable)

**A few brittle tasks are enough.** The mock asks whether instability comes from the model, the data or the harness. A small calculation shows how little is needed. A critical domain of 20 tasks, 17 solved with probability 0.98 and 3 with probability 0.5, has a mean run score of 0.91 with a run-to-run standard deviation of 0.05. About 39% of runs score 0.95 or more and 5% score 0.80 or less, so "excellent" and "catastrophic" runs come from the same model. A task with $p=0.5$ passes all five seeds 3% of the time, which is why five seeds cannot certify a task. The remedy is a per-task estimate with an interval and a variance decomposition across seeds, prompts and items before any change is attributed (Chapter 95, "Instability and variance decomposition"), with the rule of three for catastrophe bounds.

**Rubric: what fails the bar.** A candidate fails who reports the mean of a few runs, attributes instability to "sampling" without measuring per-task rates, ignores nondeterminism in the harness and serving stack, or certifies a rare failure rate from a handful of runs. A candidate passes who estimates per-task success with intervals, decomposes variance, locates decision points where outputs diverge, and gates on an upper confidence bound for catastrophic failures.

## Mock 13 — “Design a Personalized ML System That Minimizes Centralized Sensitive Data”

> **Interview prompt.** “Your product needs both personalization and privacy. Design an ML system that learns from user behavior across millions of users while minimizing centralized storage of sensitive user data and supporting deletion, regional constraints, and low-latency personalization.”

> **What this mock combines.** This mock forces trade-offs among on-device state, centralized representations, federated learning, differential privacy, secure aggregation, feature minimization, deletion lineage, cache/state architecture, freshness, cold start, and when privacy-preserving techniques materially help versus merely adding complexity.

Assume the interviewer asks: “Our product serves millions of users and needs strong personalization. We also want to minimize centralized storage of sensitive user behavior, support deletion and regional restrictions, and maintain low-latency recommendations. Design the ML system.” The weak answer is: “Use federated learning and differential privacy.” Those are tools, not an architecture. The central design problem is deciding:

**what information genuinely needs to leave the user/device, at what granularity, for what purpose, and for how long**

A strong design begins with data minimization and trust boundaries before choosing privacy-preserving ML techniques. The core principle is:

**keep fast, user-specific state as local as practical; centralize only what is needed for shared learning and serving.**

**Clarify the product and privacy contract.** I would first establish: What personalization must happen? What information is considered sensitive? Does personalization need to follow the user across devices? Can inference occur on-device? Are model-training contributions opt-in? What are deletion requirements? What are regional data-residency constraints? What latency/offline requirements exist? The architecture can differ substantially depending on these answers. For this mock, assume: 100M users, personalized content/product ranking, sub-100ms server response, recent actions should influence recommendations within seconds, user data should be minimized centrally, users can request deletion, some jurisdictions require regional processing, model can use both server and device compute.

**Separate three different privacy questions.** A good answer does not collapse everything into “privacy.” We need to separately consider:

**Inference privacy.** What user information does the serving system need now?

**Training privacy.** What information enters global learning?

**Retention/governance privacy.** What derived artifacts persist, and can they be deleted? These have different mechanisms.

**High-level architecture.**

```text
                    User Device
                        |
        +---------------+----------------+
        |                                |
        v                                v
 Local Interaction Log             Local User State
        |                                |
        v                                v
 On-device Encoder /             Session Embedding
 Personalization Logic                  |
        |                                |
        +---------------+----------------+
                        |
                Minimal Server Request
                        |
                        v
                Regional Serving Tier
                        |
              +---------+---------+
              |                   |
              v                   v
       Candidate Retrieval     Global Features
              |                   |
              +---------+---------+
                        |
                        v
                    Ranker
                        |
                        v
                 Ranked Response
Training side:
Device / Regional Events
        |
        +-----------------------------+
        |                             |
        v                             v
 Local/Federated Updates      Minimized Central Events
        |                             |
        v                             v
 Secure Aggregation           Regional Feature Pipelines
        |                             |
        +-------------+---------------+
                      |
                      v
                Global Training
                      |
                      v
                 Model Registry
                      |
                      v
               Regional / Device
                   Deployment
```

The important point is that not every personalization signal must flow into centralized raw-event storage.

**Classify state by scope.** I would classify features into four scopes. Device-private Examples: recent interaction sequence, local browsing history, very detailed behavioral state. Keep on-device where possible. User-level server state Examples: compact user embedding, language preference, cross-device state. Store only if required. Regional aggregate Examples: local popularity, country-level trends. No need for global raw user identity. Global aggregate Examples: item embeddings, model parameters, population-level statistics. This classification determines architecture.

**Real-time personalization should prefer local state.** Suppose the user just clicked three hiking products. Rather than immediately writing raw clicks to a centralized user-history table, compute local session representation: $s_t=f(s_{t-1},e_t)$. Then server request can include: $s_t$ or a derived query vector rather than raw event sequence. This gives: seconds-level personalization with lower centralized exposure.

**State versus raw history.** Central server might need $z_u\in\mathbb{R}^{128}$ rather than: 100,000 historical events. This reduces: storage, privacy exposure, network bandwidth. But an embedding is still user data. Do not claim that vectorization anonymizes the user. Treat embeddings as sensitive derived state.

**What should stay on-device?** Ideal candidates: very recent session state, high-resolution interaction history, ephemeral preferences, local context. Examples: last 20 interactions, currently viewed document, short-term intent. These are highly useful for personalization but may not need central persistence.

**What may need server-side storage?** Potentially: cross-device preferences, account-level subscriptions, server-authoritative blocks, privacy settings, persistent user embedding. The system should justify each centrally stored attribute. If cross-device personalization isn't required, don't centralize solely because it is convenient.

**Two-tower retrieval with a local user/query encoder.** Candidate side: $`v_i=g_\phi(\mathrm{item}_i)`$ computed centrally/offline. User/device side:

```math
q_u=f_\theta(\mathrm{localHistory},\mathrm{context})
```

Device sends: $q_u$ to ANN service. The server can retrieve nearest candidates without receiving the full history that produced the query vector. This is an attractive architecture for privacy-conscious personalization.

**But query embeddings can leak information.** An embedding can encode: preferences, topics, possibly sensitive attributes. Therefore still protect: in transit, at rest if logged, from unrelated services. Ideally: do not log raw per-request embeddings indefinitely. Data minimization applies to derived representations too.

**On-device ranking versus server ranking.** Maximum privacy: retrieve generic candidates, rank entirely on-device. Advantages: user state never leaves device. Disadvantages: device compute, model size, candidate transfer bandwidth, model-update complexity. For many systems a hybrid architecture is better: server retrieves broad candidates, device reranks with highly private state.

**Hybrid ranking design.** Server: retrieves 500 candidates using coarse contextual/user representation. Device: reranks 500 → 20 using local history. This allows stronger personalization without centralizing fine-grained state. Potential issue: server retrieval still determines candidate support. If highly private state significantly changes interests, server may fail to retrieve good candidates.

**Multi-source candidate generation.** To compensate: server returns candidates from: global popularity, coarse profile, context, exploration. Device performs final personalization. Increasing candidate diversity improves chance that local ranker finds relevant items. Trade: bandwidth ↑ privacy ↑ quality ↑.

**Cross-device personalization.** If user has phone and laptop: pure local state fragments preferences. Options: no synchronization, encrypted user-controlled sync, server-side compact profile, device-to-device sync. The right answer is product-dependent. Do not introduce central storage unless cross-device utility justifies it.

**Regional architecture.** For residency-constrained users: raw/derived user state stays within permitted region. Architecture:

```text
Global Control Plane
       |
  +----+----+
  |         |
 EU Data   US Data
```

Plane Plane Global systems can distribute: model artifacts, schema definitions, aggregated model updates, without moving restricted raw user data.

**Regional feature stores.** Maintain region-local: user state, event streams, training shards. Global model training can use: regional aggregates or: federated updates. This is stronger than copying everything into one global lake and relying on logical filters later.

**Data residency must include derived artifacts.** If raw EU events cannot leave the EU: derived user embeddings may also be restricted. Potentially model gradients too, depending on policy and threat model. The architecture should classify: raw data, derived features, aggregates, model updates separately. Do not assume “gradient = anonymous.”

**Federated learning.** Federated learning keeps raw training data on device or regional node. Typical loop:

1. server publishes model $w_t$;
2. eligible clients train locally;
3. clients produce update $\Delta w_i$;
4. updates aggregated;
5. server produces $w_{t+1}$.

Conceptually:

```math
w_{t+1} = w_t + \sum_i \alpha_i\Delta w_i
```

FedAvg is the classic baseline.

**Federated learning does not automatically guarantee privacy.** Model updates may leak information. Adversarial server might infer properties from individual gradients. Therefore pair federated learning with: secure aggregation, clipping, potentially differential privacy. This distinction is frequently tested.

**Secure aggregation.** Goal: server learns only $\sum_i \Delta w_i$ or aggregate, not individual client updates. Clients cryptographically mask updates so masks cancel in aggregate. This improves privacy against server observation. But it creates operational complexity: client dropout, minimum cohort size, protocol rounds.

**Minimum aggregation cohorts.** Do not aggregate only two users. Require sufficiently large cohort. For example $n\ge K$. This limits individual influence/inference. Exact K depends threat model. Secure aggregation without a meaningful cohort can still expose too much aggregate information.

**Differential privacy.** Differential privacy limits how much one user's data can change released output. For client update: clip: $\Vert\Delta w_i\Vert_2\le C$. Then aggregate and add noise:

```math
\tilde g = \frac{1}{N} \left( \sum_i \mathrm{clip}_C(g_i) + \mathcal N(0,\sigma^2 C^2 I) \right)
```

Track privacy loss: $(\epsilon,\delta)$. This provides formal privacy guarantees under assumptions.

**Differential privacy is not free.** Noise reduces signal. Impact is especially large for: small cohorts, rare-user behaviors, small datasets. Therefore DP may hurt tail personalization. The correct design balances: privacy budget, utility, update frequency. Don't simply say: “add DP.”

**Privacy accounting over repeated updates.** Privacy loss composes. If training happens daily: each round consumes budget. Need privacy accountant. Frequent continual training can exhaust privacy budget faster. Thus training cadence becomes privacy as well as systems trade-off.

**Central DP versus local DP.** Local DP: noise added on device before server sees signal. Stronger server-trust assumptions reduced. But much noisier. Central DP: trusted aggregator sees contributions, noise applied to aggregate. Better utility. Secure aggregation can reduce need to trust aggregation service with individual data. Architecture depends threat model.

**Federated learning works best for some parameters, not everything.** Potential candidates: language adaptation, personalization adapters, small ranking models. A giant server-side recommender with trillion-row embedding table may be awkward to train fully federated. A hybrid is often better. Global candidate/item model trained centrally on minimized events. User-specific representation/adapters trained locally.

**Personalization adapters.** Global model: $f_\theta$. Device maintains small: $a_u$. Prediction: $f_{\theta,a_u}(x)$. Only global $\theta$ shared. User-specific $a_u$ remains local. This is a powerful privacy-performance decomposition.

**Local user embedding adaptation.** Instead of updating global weights: optimize local user vector: $z_u$. Keep: $z_u$ on device. Global item embeddings stay server-side. This sharply reduces personalized parameter footprint.

**Server may need user vector for retrieval.** If ANN retrieval is server-side: device sends current $z_u$ per request. Could avoid persistence. Request-scoped vector: received, used, discarded. This supports personalization without server-side long-term profile. Audit/logging must ensure it really is not retained.

**Stateless serving pattern.** A privacy-minimizing server can be largely stateless with respect to user preference. Request carries: authenticated identity if needed, ephemeral user/query embedding, context. Server returns candidates. No long-lived behavior profile stored centrally. This greatly simplifies deletion.

**Deletion becomes much harder once data enters training.** Raw-event deletion is straightforward compared with model influence. If user requests deletion: delete: raw events, features, embeddings, cached state. But what about trained model weights? Exact machine unlearning is difficult. This must be acknowledged.

**Minimize training exposure up front.** The easiest deletion problem is the data you never centralized or never used for global training. This is another argument for: local state, short retention, aggregate learning. Data minimization reduces future unlearning burden.

**Training manifests and deletion lineage.** For centralized training: track which dataset versions consumed which users/data partitions. Lineage:

```math
\mathrm{UserData} \rightarrow \mathrm{DatasetVersion} \rightarrow \mathrm{TrainingRun} \rightarrow \mathrm{ModelVersion}
```

If deletion policy requires retraining, you know affected models. Without lineage, compliance is extremely hard.

**Practical deletion strategy.** On deletion request:

1. remove active profile/state;
2. tombstone raw data;
3. invalidate caches;
4. exclude from future datasets;
5. delete derived embeddings/features;
6. trigger retraining/unlearning according to policy.

The exact treatment of already trained models depends policy/legal requirements and technical feasibility. Do not overpromise instantaneous exact removal from neural weights.

**Machine unlearning.** Potential methods: retrain from clean checkpoint, SISA-style partitioned training, gradient-based approximate unlearning. At large scale, exact unlearning can be expensive. If deletion rates are nontrivial, design training architecture with unlearning in mind from the beginning.

**Sharded training for easier unlearning.** Partition users into shards. Train submodels/ensembles. If user deleted: retrain only affected shard. Trade-offs: complexity, quality, model size. This is useful in some settings, not universally optimal.

**On-device deletion.** If personalized state remains only on device: deleting app/profile can remove it directly. No central cleanup. This is a significant operational/privacy benefit. Again: architecture choice affects compliance complexity.

**Raw-event retention.** Do not keep raw behavioral logs forever “for ML.” Define retention windows. For example: recent detailed events: 30 days. Long-term: aggregated statistics only. Exact windows depend product/policy. The principle is retention minimization.

**Aggregation.** Instead of retaining: every click, store: category counts, decayed preference state. But aggregated state may still be personal data. Treat accordingly. Aggregation reduces granularity, not necessarily legal sensitivity.

**Feature minimization.** For each feature ask: Does it materially improve target? If not: remove. Feature ablation serves: model efficiency and: privacy. A feature contributing 0.01% lift but significantly increasing sensitivity may not be worth keeping.

**Sensitive attribute inference.** Even if system doesn't store explicit sensitive attribute: model may infer it from behavior. Privacy review should consider: derived/inferred information. Removing a field does not necessarily remove the signal. This is an important nuance.

**Avoid using unnecessary sensitive features.** If location at city level is sufficient: don't retain exact GPS. If age bucket is sufficient: don't require precise birth date. Data resolution should match product need. This is basic but essential privacy engineering.

**Personalized recommendations without identity.** Some personalization can use: session ID rather than persistent user ID. Anonymous session state gives useful short-term adaptation without long-term identity linkage. For many products this captures large fraction of value.

**Cold start.** Privacy minimization reduces historical central profile. Cold-start options: context, session behavior, locale, generic popularity, explicit user-selected interests. Ask users directly when appropriate rather than inferring everything. Explicit preference can be both more accurate and less invasive.

**Device migration/cold restart.** If local profile lost: fall back gracefully. Use: global prior, current session. Do not make product unusable without long-term tracking. A privacy-resilient architecture should tolerate missing profile.

**Local model updates.** Shipping global model to devices requires: model-size limits, battery/compute limits, compatibility. Potential: small distilled model or: adapter. Training runs while: charging, Wi-Fi, idle. Device selection may be biased.

**Federated client sampling bias.** Only some users/devices participate: new phones, Wi-Fi, charging. This creates selection bias. Federated data is not automatically representative. Monitor participation by device/region. Potential reweighting where appropriate.

**Stragglers in federated learning.** Clients have heterogeneous compute/network. Round waiting for slowest user is impractical. Use deadline: aggregate updates from clients arriving within window. Secure aggregation protocol must tolerate dropout. This is a distributed-systems problem.

**Asynchronous federated learning.** Instead of synchronized rounds: clients submit updates asynchronously. But model staleness arises. Update trained against: $w_{t-k}$ arrives when server at $w_t$. Need staleness weighting. Synchronous cohorts simplify privacy accounting and aggregation.

**Federated personalization versus global training.** A practical design might be: global model trained centrally from low-sensitivity/aggregated data, local adapter learned on-device, periodic privacy-preserving aggregate updates improve global model. This avoids forcing all training into federated architecture. Hybrid solutions are usually more realistic.

**Server-side retrieval privacy leakage.** Even if history stays local, query embedding may reveal interests to server. For very strong threat models, consider: private information retrieval, oblivious retrieval, trusted execution environments. But these can be extremely expensive at billion-item ANN scale. Use only when threat model justifies.

**Trusted execution environments.** Sensitive personalization could run in hardware-isolated enclave. Advantages: server operators have reduced plaintext access. Limitations: memory/accelerator support, performance, side-channel assumptions, operational complexity. TEEs are not automatic solution for all ML inference.

**Homomorphic encryption / MPC.** Theoretically can compute on encrypted data. At large neural-ranking scale: often too expensive. Mention only if threat model requires and workload permits. A senior answer does not propose cryptography that makes latency impossible.

**Privacy/security versus performance.** Every privacy mechanism has cost. Examples: on-device model → device compute. federated learning → slower convergence. DP → utility loss. secure aggregation → protocol overhead. regional isolation → lower resource pooling. The design should explicitly optimize the trade-off.

**Low-latency serving architecture.** For sub-100ms recommendation: regional candidate indexes, regional/global item features, request-scoped user vector. Path:

```text
Device local state
      |
  query vector
      |
Regional ANN
      |
  ~1000 candidates
      |
Server coarse rank
      |
 ~100 candidates
      |
Optional on-device rerank
      |
     20
```

This provides strong personalization without necessarily storing raw central history.

**Why on-device final reranking is attractive.** It can use features the server never sees: recent local interactions, private app context. It also avoids sending fine-grained state. The server only needs to provide sufficient candidate recall. The trade-off is candidate bandwidth.

**Candidate bandwidth arithmetic.** Suppose server returns: 500 candidate IDs + compact features. If each record: 500 bytes, that's: 250KB/request. At mobile scale this may be significant. Compress: IDs, quantized embeddings, precomputed metadata. Maybe server reduces to 100 before device rerank. Architecture must balance privacy and network cost.

**Local ranking model size.** A 7B model is unrealistic for many phones. Use: small MLP, small Transformer, quantized network. Personalization quality may come mostly from local user state rather than giant model. This is a useful design intuition.

**Knowledge distillation for device models.** Large server teacher trains small device student. Student can preserve ranking behavior. On-device adapter then personalizes further. This combines: central capability with: local privacy.

**Regional popularity.** Popularity doesn't need user identity. Compute: region/category-level aggregates. Potentially use DP if aggregate release itself could expose small cohorts. For high-volume counts, noise impact is small. This is a good place for DP.

**Minimum cohort thresholds for aggregates.** Do not publish statistics from tiny groups. Require $\mathrm{count}\ge K$. Especially when slicing: location × category × demographic-like context. Small cells can reveal individuals. Aggregate-query platform should enforce thresholds centrally.

**Privacy budget for analytics.** If product exposes repeated DP analytics, compose privacy budget. Not every team should be able to issue infinite queries to the same sensitive dataset. Privacy accounting becomes platform service. This is analogous to resource quotas.

**Training infrastructure.** Training datasets should carry metadata: region, consent/use-policy, retention class, privacy tier. Training job declares requirements. Scheduler/data-access layer prevents: EU-only data from entering disallowed global job. This should be enforced, not documented informally.

**Purpose limitation.** Data collected for personalization may not automatically be available for unrelated model tasks. Dataset registry tracks: approved purposes. A feature being technically accessible does not imply authorized use. This is increasingly important in shared ML platforms.

**Consent changes.** User can disable personalization. Need: serving behavior switches, future data collection stops, training eligibility changes. Do not only hide recommendation UI while continuing to collect the same events. Policy must propagate to data plane.

**Consent freshness.** If user opts out now: future event ingestion should stop quickly. Caches and local/server profiles may need reset. Like ACL revocation: opt-out is stricter than ordinary data freshness.

**Consent/version logging.** Every training example should know data-use policy valid when collected/used. This supports auditing. Without it, later policy changes become hard to enforce.

**Feature-store privacy tiers.** Classify features: public/catalog, aggregate, personal, sensitive. Access depends on service identity and purpose. Online serving only receives required features. Avoid one giant feature store readable by every model.

**Derived item/user embeddings.** Item embeddings generally low sensitivity. User embeddings higher. Separate storage and access. Don't mix them in same unrestricted index because both are “vectors.” Semantics matter.

**Cache design.** User-specific recommendation caches must be: user-scoped and: short-lived. A generic query cache should not accidentally reuse personalized output across users. For privacy, cache keys must include relevant context or cache only non-personal intermediates.

**On-device caches.** Can store personalized candidates locally. Useful offline. On logout/user switch: clear. Multi-user shared devices require account separation. Don't assume device = one user.

**Server logs.** Avoid storing: raw local-history payload, user embeddings, full recommendation features in broad debug logs. Log: version, latency, high-level counters. Raw traces under strict sampled access. Observability must respect minimization.

**Debugging without raw data.** Use: aggregate statistics, synthetic test users, privacy-reviewed sampled traces. This is harder than logging everything but necessary. Developers shouldn't need unrestricted access to raw user histories to debug standard incidents.

**Differentially private telemetry.** For some aggregate product metrics: DP can provide useful statistics with bounded individual influence. But operational metrics like service latency usually don't need sensitive user payload at all. Use simplest privacy mechanism appropriate to data.

**Deletion propagation graph.** A deletion request may need to reach: raw events, feature store, user embeddings, recommendation cache, training datasets, device sync state. Maintain lineage/dependency graph. Deletion is a distributed workflow.

**Tombstones.** Emit durable deletion/opt-out event: DeleteUser(u,v) with monotonically increasing version. Every derived-state service consumes it. This is more reliable than independent API calls to dozens of systems.

**Deletion idempotency.** Deletion event may retry. Processing should be idempotent. Each system tracks deletion version. No service should resurrect older user state from delayed event replay.

**Resurrection bug.** Dangerous scenario: user deleted. Old delayed stream event arrives later. Feature pipeline recreates profile. Fix: tombstone version dominates all earlier data. Check:

```math
\mathrm{eventTime}/\mathrm{version} < \mathrm{deleteVersion} \Rightarrow \mathrm{discard}
```

This is a strong operational detail.

**Backup deletion.** Backups complicate deletion. Policy may allow encrypted backups with bounded retention instead of immediate selective mutation. Architecture should track retention lifecycle. Do not claim instant deletion from every offline backup if system cannot provide it.

**Model-training snapshots.** Dataset snapshots containing deleted user may already exist. Need retention/deletion policy for snapshots. Immutable data is great for reproducibility but complicates deletion. Use partitioning/tombstones and rebuild when required. This is a genuine systems trade-off.

**Region migration.** User moves from region A to B. Residency rules may change. Need controlled migration: export allowed state, delete old copy, re-encrypt/reindex. Or rebuild profile from new activity. Do not duplicate indefinitely.

**Global item model with regional user models.** A clean decomposition: global: item/content representations. regional: population trends. device/user: personal state. This minimizes movement of personalized data while preserving strong shared learning. Very good architecture for many recommendation systems.

**Cold-start items.** Item data is usually less privacy-sensitive. Train rich content embeddings centrally. This helps compensate for less central user history. Strong candidate representations increase usefulness of local personalization.

**Explicit user controls.** Allow user to: clear history, disable personalization, select topics. These aren't just UX. They create stronger, lower-ambiguity signals than inferred behavior. System design can exploit explicit preference inputs.

**Explainability/privacy.** If showing: “Recommended because you viewed X,” that implies stored linkage. If local device computes explanation, server need not hold that history. Product explanation design affects data requirements. Interesting cross-functional trade-off.

**Privacy attacks on recommendation models.** Potential: membership inference, model inversion, attribute inference. DP can reduce some training leakage. But serving APIs may still reveal user-specific state through outputs. Rate limits and output minimization can matter. Privacy is not solely training-time problem.

**Model extraction.** An attacker querying personalized model may infer model parameters or user profile. Per-user authorization/rate limiting. Do not expose raw score vectors unnecessarily. Return ranked results only. This reduces information leakage.

**Shared-device risk.** Device-local personalization can leak between users if OS/app account switching poorly handled. State should bind to authenticated profile. On sign-out: clear or encrypt separately. On-device does not automatically mean private from other local users.

**Device compromise threat model.** If device itself compromised: local state can be stolen. Encrypt local storage using OS keychain/hardware protection. But no architecture can guarantee secrecy on a fully compromised endpoint. State threat assumptions explicitly.

**Central server compromise threat model.** Data minimization reduces blast radius. If server stores only ephemeral embeddings rather than detailed histories: attacker learns less. This is a concrete security value of minimization beyond compliance.

**Utility evaluation.** Compare architectures: centralized full history, compact centralized embedding, local state + server retrieval, fully local ranking. Measure: ranking quality, latency, bandwidth, device cost, privacy exposure. Create Pareto frontier. Privacy should be included as explicit design dimension.

**Privacy metric is not one number.** Potential dimensions: central raw-event retention, number of services with access, identifiability, formal DP budget, deletion latency, regional movement. A system can improve one and worsen another. Avoid vague “more private” claims without threat model.

**Personalization quality metric.** Use: NDCG, engagement, purchase, retention, depending product. But evaluate separately: cold-start, cross-device users, low-end devices, regions. On-device designs can disproportionately degrade users with weak hardware. This needs testing.

**Device-tier routing.** High-end devices: local reranker. Low-end: server-side coarse personalization. Privacy behavior should not silently become dramatically worse for low-end users without deliberate product policy. Architecture might use smaller local model rather than full fallback.

**Offline users.** On-device state allows personalization without network. When network returns: candidate/model updates sync. This is a secondary product advantage. But avoid uploading raw offline history unnecessarily.

**Federated model-update poisoning.** Malicious clients can send arbitrary gradients. Need: clipping, robust aggregation, anomaly detection. Secure aggregation hides individual updates, making anomaly detection harder. This creates a privacy-versus-robustness trade-off. A strong answer should notice it.

**Robust federated aggregation.** Possible: norm clipping, coordinate-wise robust estimators, client reputation/cohort controls. But secure aggregation may limit server's access to individual update statistics. Protocol may need client-side proofs or aggregate checks. This is nontrivial.

**Sybil attacks.** Attacker creates many clients to influence federated model. Need participation controls: authenticated devices/accounts, contribution caps, minimum history. Federated learning expands attack surface. Privacy and adversarial robustness interact.

**Local DP plus federated poisoning.** Heavy local noise makes malicious updates harder to distinguish from normal noisy updates. Again, privacy mechanisms can complicate robustness. Design should jointly consider both rather than layering independently.

**Non-IID client data.** Federated data is highly heterogeneous: user A likes sports, user B finance. FedAvg assumptions weaken. Potential: FedProx-like regularization, personalized FL, clustered models. But don't dive into algorithm names unless needed. Core point: federated client distributions are non-IID by construction.

**Personalized federated learning.** Global backbone: $\theta$ local head: $\phi_u$. Train global shared representation via federated updates. Keep local specialization. This often matches the underlying structure better than one global model.

**Regional federated aggregation.** Devices aggregate first within region. Then only DP-protected aggregate updates may move globally. This can satisfy residency requirements better. Hierarchy: device → regional secure aggregate → global model. But whether aggregates can leave region is policy-specific.

**Model deployment back to devices.** Need: signed artifacts, versioning, rollback. If model bug deployed: device may stay offline for days. Maintain backward-compatible local state. Don't make server require newest model immediately.

**On-device model rollback.** Keep previous model version. If quality/crash regression: server config instructs clients to switch back. But some clients may be offline. Version local-state schema carefully. A new model shouldn't irreversibly corrupt local profile.

**State-schema migration.** Suppose user embedding changes: 128D → 256D. On-device migration needed. Options: recompute from local history, projection, reset. Do not assume centralized backfill can fix local state. This is an important operational difference.

**Local history retention supports migration.** If only embedding stored, changing encoder may require profile reset. If some recent local history retained, device can regenerate. Trade: local storage versus: migration quality. Still no central exposure.

**Server compatibility window.** During rollout, server may receive: query vectors from v12 and v13. ANN indexes may need version support. Route by embedding version: $`q_{v12}\rightarrow \mathrm{Index}_{v12}`$ $`q_{v13}\rightarrow \mathrm{Index}_{v13}`$.
This is like encoder/index atomic compatibility, now complicated by slow device rollout.

**Device rollout means multiversion serving.** Unlike server deployment where switch can be rapid, device fleet can take weeks. Support: multiple model/protocol versions concurrently. This affects index/storage cost. Plan explicitly.

**Deletion with offline devices.** User requests deletion from another device/account. Offline device may still hold local profile. When it reconnects: receive tombstone and clear. If device never reconnects: central system no longer has it, but local storage remains under device control. Product/security policy should define semantics.

**Central user identity minimization.** Where persistent account identity not needed for ranking: use rotating pseudonymous/session identifiers. This limits linkage. But fraud, subscriptions, cross-device personalization may require stable identity. Again, only store what product truly needs.

**Linkability.** Even pseudonymous IDs can become identifiable if stable for years. Rotating IDs reduce long-term linkage. But rotation complicates personalization. This is another privacy-quality trade.

**Aggregated personalization cohorts.** Alternative to user-level profile: assign user locally to coarse interest cluster. Server receives: cluster ID rather than full embedding/history. Less personalized but simpler/privacy-preserving. Useful where fine personalization is unnecessary.

**Anonymous contextual recommendation.** Sometimes personalization gain over: query + session + region is small. Then skip persistent profile entirely. Architecture should validate whether long-term behavioral tracking is actually worth complexity. A senior answer questions the requirement rather than maximizing personalization automatically.

**A/B testing privacy architectures.** Compare: full central profile, local profile, no persistent profile. Measure incremental product value. If local/no-profile retains 98% of value, central history may be unjustified. This is a product decision with architectural consequences.

**Experiment logging under privacy constraints.** A/B measurement still needs outcomes. Use minimized experiment events: assignment, exposure, outcome. Potentially aggregate on-device/regional. Don't collect extra raw context just because experiment team might want it. Instrumentation should follow same privacy contract.

**Attribution without raw history.** Device can compute: local outcome metrics and upload aggregate counters. But causal experiments need unit-level pairing in many cases. Use pseudonymous experiment IDs with bounded retention if necessary. Design measurement explicitly.

**Privacy and debugging tension.** The more raw traces retained, the easier debugging. The more minimized, the safer. Compensate with: replay using synthetic users, structured telemetry, privacy-reviewed temporary sampling. Do not use “debugging” as excuse for unlimited permanent logging.

**Production incident: personalization collapses in one region.** Check: regional feature/model version, device rollout distribution, ANN compatibility, aggregate model update. Because raw user histories unavailable centrally, observability must expose: version counts, embedding statistics, candidate overlap without exposing underlying content. Good privacy architecture needs strong aggregate telemetry.

**Incident: federated update causes global regression.** Immediate: stop federation publication, rollback global model. Do not delete local user state unnecessarily. Investigate: poisoning, non-IID shift, buggy client version. Training and publication separation still applies.

**Incident: deletion request but recommendations still look personalized.** Possible: local device state remains, cache, server profile not cleared. Need trace deletion propagation. User-visible behavior itself can be a deletion test. Privacy workflows should be end-to-end tested.

**Incident: user's old profile reappears after reconnect.** Classic resurrection bug. Likely stale device/server event overwrote deletion tombstone. Use monotonic deletion version and fail-closed merge semantics. This is exactly why deletions need durable ordering.

**Incident: regional policy accidentally exports user embeddings globally.** Treat as data-boundary incident. Data access should be enforced by infrastructure: regional storage IAM, dataset policy, network egress controls. Do not depend on training code remembering not to read it.

**Incident: secure aggregation round repeatedly fails.** Client dropout too high. Need threshold/dropout-tolerant protocol. Maybe cohort selection biased toward stable devices. Monitor: round completion, participation, device distribution. Federated systems require operational SLOs too.

**Incident: DP model loses quality on rare language.** Expected possibility: noise overwhelms sparse subgroup signal. Mitigations: larger cohorts, hierarchical/shared representation, separate region/language model if allowed, different privacy-budget allocation subject to policy. But do not silently weaken privacy for minority group just to improve accuracy. Product/governance decision required.

**Incident: malicious federated clients poison one item category.** Contribution clipping limits single-client effect. But Sybil attack may bypass. Add: authenticated participation, aggregate anomaly monitoring, staged model publication. FL does not eliminate need for adversarial ML.

**Release process.** For global/device model: offline eval, privacy accounting, robustness/poisoning tests, regional canary, device-tier canary, federated shadow aggregation, progressive rollout. Track: quality, battery/CPU, bandwidth, privacy budget, regional compliance. The release bundle includes protocol as well as model.

**Privacy regression tests.** Examples: central server must not receive raw history field. deleted user state cannot be reconstructed by standard serving path. EU-only features cannot appear in US training manifest. cache cannot cross user/account. These should be automated invariants. Privacy should not depend on manual review alone.

**Security versus privacy.** Security asks: Can unauthorized actor access data? Privacy also asks: Should system collect/process this data in the first place? A perfectly encrypted giant centralized user-history database can be secure yet unnecessarily privacy-invasive. Data minimization addresses a different dimension. Strong candidates distinguish them.

**Why not federate everything?** Because: complexity, slow convergence, device heterogeneity, poor fit for huge item-side representations, harder debugging. Use federated learning where it materially reduces sensitive centralization. Do not turn it into an ideological default.

**Why not keep everything on device?** Because: global candidate retrieval, shared learning, large model compute may require server resources. Also cross-device synchronization becomes difficult. Hybrid architecture often gives better quality/latency.

**Why not just anonymize IDs?** Behavioral histories are often re-identifiable. Removing name does not remove sensitivity. Pseudonymization reduces exposure but is not equivalent to anonymity. Treat stable behavioral traces carefully.

**Why not hash user IDs?** Hashing a stable identifier is still linkable. If domain small, hashes may also be reversible by dictionary attack. This is not sufficient privacy protection.

**Why not claim embeddings are anonymous?** Because embeddings can encode individual-specific information. They are derived data, not magically anonymous. Protect them similarly to other personal profiles.

**Why not use differential privacy for every request?** DP is mainly about information released from datasets/learning mechanisms. Adding random noise to every online ranking score is not usually the right mechanism. Use DP where formal aggregation/training privacy is needed. Do not misuse the term.

**Why not use fully homomorphic inference everywhere?** Current cost/latency may be prohibitive for high-throughput large recommendation models. Choose mechanisms compatible with actual SLA. Privacy architecture must remain deployable.

**Strong 5-minute answer.** A strong answer would sound like: “I would start by minimizing what the server needs rather than assuming we should centralize user history and then try to protect it. I would keep high-resolution recent behavior and short-term user state on-device where possible, derive a compact query or user representation locally, and send only the representation required for server-side retrieval. The server maintains shared item representations and regional/global aggregate features.” Then: “For low-latency personalization I would use a hybrid pipeline: the device creates a session-aware query embedding, a regional ANN service retrieves a few hundred candidates, the server performs coarse ranking, and an optional on-device reranker uses private local history to produce the final list. This gives seconds-level personalization without requiring the central system to persist every interaction.” Then: “For global learning I would separate ordinary centralized training on low-sensitivity/shared item data from user-specific learning. Where raw behavioral data should remain local, clients can train small adapters or contribute clipped updates through secure aggregation. If formal privacy is required, I would add differential privacy at the aggregate and track the cumulative privacy budget; federated learning alone does not prevent individual updates from leaking information.” Then: “Regional constraints are enforced by the data plane: user state and restricted training shards remain in-region, while globally distributable model artifacts and permitted aggregates can cross regions. Consent, opt-out and deletion are durable control events. Deletion tombstones propagate to raw events, features, embeddings, caches and future training manifests, and old delayed events are prevented from resurrecting deleted profiles.”

Finally: “I would not claim that embeddings, gradients or pseudonymous IDs are anonymous. They remain sensitive derived data. The design goal is to minimize centralized information, limit retention and access, use formal privacy mechanisms where the threat model requires them, and quantify the utility cost. The right answer may be hybrid rather than fully federated: local user state and personalization, regional sensitive processing, and globally shared item/model representations.” What separates a senior answer A medium answer says: “Use federated learning, secure aggregation, and differential privacy.” A senior answer begins with data minimization and state placement; distinguishes inference privacy, training privacy and deletion/governance; understands that embeddings and gradients remain potentially sensitive; uses local/session state to get real-time personalization without global weight updates; treats secure aggregation and DP as distinct mechanisms with different guarantees; accounts for privacy-budget composition and non-IID federated data; designs regional data planes rather than merely tagging a global lake; handles deletion as a versioned distributed workflow that prevents stale-state resurrection; and chooses hybrid local/server learning based on latency, utility and actual threat model instead of forcing every component into federated infrastructure.

### Expert check: Mock 13 (personalization with minimal central data)

**Local privacy has a sample-size price.** Randomized response, the simplest local mechanism, reports the truth with probability $q=e^\epsilon/(1+e^\epsilon)$. Estimating a 10% rate to within ±1 percentage point at 95% confidence needs about 3,500 users without noise. With $\epsilon=2$ it needs about 10,400 (3.0 times as many), with $\epsilon=1$ about 38,800 (11 times) and with $\epsilon=0.5$ about 154,000 (45 times), because the estimator's variance grows as $1/(2q-1)^2$ (ML Chapter 57, "Randomized response: the simplest private mechanism"). Local privacy therefore suits population statistics over millions of users, not per-segment personalization over thousands. That is the quantitative reason for the mock's hybrid of on-device personalization, federated learning with secure aggregation and central differential privacy on aggregates.

**Rubric: what fails the bar.** A candidate fails who equates removing names with anonymization, quotes an $\epsilon$ without its consequence for accuracy, ignores membership inference against the model, or forgets that the privacy budget composes over releases. A candidate passes who minimizes collection, chooses local, federated or central mechanisms by the statistics needed, accounts the privacy budget, and audits the claim.

## Mock 14 — “Average Accuracy Is Excellent, but Remaining Errors Are Structured Edge Cases. Should You Fix Them with ML, Rules, Retrieval, Optimization, or Product Constraints?”

> **Interview prompt.** You have an ML system with excellent average accuracy, but the mistakes that remain are concentrated in a small number of structured edge cases. Decide which failures should be solved with more model training, deterministic rules, retrieval, optimization, or product constraints.

> **What this mock combines.** This mock asks you to decide where machine learning should stop and deterministic systems should take over—a core senior-system-design skill across Amazon, Meta, DeepMind, OpenAI, and Anthropic.

Assume the interviewer says: “Your ML system has excellent average performance, but almost all remaining errors fall into a small set of structured edge cases. How do you decide whether to retrain the model, add deterministic rules, use retrieval, add an optimizer, or change the product constraints?” This question tests one of the most important senior-level instincts:

**not every failure should be solved by making the model smarter**

A production ML system is normally a composition of learned and deterministic components. The correct boundary depends on the failure mechanism. A useful decomposition is:

**prediction + knowledge + constraints + optimization + execution**

Different mechanisms should solve different classes of errors.

**Start by classifying the failure.** Before proposing a fix, ask: Is this error caused by:

1. uncertainty in the underlying relationship;
2. missing or stale information;
3. a hard business/legal/security rule;
4. a combinatorial allocation problem;
5. an execution/reliability problem;
6. a badly specified objective?

Those map naturally to different solutions. A strong answer might begin: “I would first classify whether each edge case represents missing statistical generalization, missing information, a deterministic invariant, an optimization constraint, or an execution failure. Retraining only makes sense for the first category.” That immediately demonstrates architectural judgment.

**The decision matrix.** A useful mental table is:

| Failure type | Primary solution |
|---|---|
| Statistical pattern not learned | Model/data/training |
| Missing factual/current information | Retrieval / fresh features |
| Hard invariant | Deterministic rule/policy |
| Resource/slate allocation | Optimizer / solver |
| Irreversible side effect | Transactional execution controls |
| Ambiguous user intent | Clarification/product UX |
| Objective mismatch | Redesign loss/policy objective |

The rest of the interview is defending these boundaries.

**Example: Amazon search.** Suppose search ranker is excellent, except: query = “iPhone 15 case” occasionally ranks an iPhone itself above cases. Could retrain with more negatives. But if catalog taxonomy tells us: query intent = accessory and candidate type = phone, then a structured compatibility rule may be more robust. If violating the product type is categorically wrong: Compatible(query,item)=0 should probably remove the candidate. Do not rely on the neural model to learn a rule the catalog already knows exactly.

**Hard versus soft constraints.** This distinction is fundamental. Hard constraint: $\mathrm{Eligible}(x,a)\in\lbrace 0,1\rbrace$. If false: action is impossible. Examples: item out of stock, user blocked, unauthorized document, illegal ad, unsupported file type. Soft preference: price, novelty, relevance, seller quality. Soft preferences belong in learned utility. Hard constraints belong outside score ranking.

**Never encode hard invariants only as penalties.** Suppose:

```math
\mathrm{score} = \mathrm{relevance} - 1000\times \mathrm{policyViolation}
```

You might think violation is impossible to win. But future score scale changes. Or numerical/configuration bug. Better: if not eligible: remove candidate else: rank If a property must never be violated: implement it as an invariant.

**Safety/security boundary.** This is especially important for Anthropic/OpenAI agent systems. Suppose model sometimes proposes deleting unauthorized file. You could fine-tune model to propose it less often.

But security guarantee must still be:

```math
\mathrm{Execute}(a) \Rightarrow \mathrm{Authorize}(\mathrm{principal},a)
```

Behavioral training reduces attempted violations. Deterministic authorization prevents actual violations. You need both, but only one is the security boundary.

**When retraining is the right answer.** Retraining is appropriate when: the decision boundary is genuinely statistical, examples vary continuously, no deterministic source of truth exists, error generalizes beyond a narrow explicit rule. Example: spam detection. There is no exact list of all spam patterns. Need a model. Similarly: semantic relevance, fraud probability, image understanding, user preference.

**Diagnose systematic versus random model error.** Suppose 99% accuracy. Remaining failures cluster around: new jargon. Then likely representation/data gap. If failures cluster around: “any item with regulatory code X must never show in region Y,” that's a deterministic policy gap. Clustering the errors is the first step.

**Error taxonomy.** Build taxonomy: model_error missing_feature stale_feature retrieval_miss policy_violation constraint_conflict tool_failure ambiguous_request data_quality Every production incident/example gets categorized. Over time, this tells you where additional ML investment actually pays off.

**Retrieval versus training.** Suppose an LLM repeatedly gives outdated company policy. Option A: fine-tune on current policy. Bad if policy changes weekly. Option B: retrieve current policy at inference. Better. The general principle is:

**put rapidly changing knowledge in state/retrieval, not weights**

Weights are good for durable patterns. Retrieval is good for dynamic knowledge.

**Knowledge half-life.** Think of information as having update timescale. If fact changes every: years → model weights plausible. days → retrieval/features. seconds → online state/database. This mirrors the fast-state/slow-parameter principle. A model should not memorize inventory quantity. It should query it.

**Retrieval solves absence of information, not reasoning weakness.** If correct source never reaches model: training model harder may not help. Example enterprise RAG: query asks current Q3 travel policy. Model lacks policy text. Use retrieval. But if source is retrieved and model misinterprets it: then model/reasoning may be issue. Separate:

```math
P(\text{correct answer}) = P(\text{retrieve evidence}) \times P(\text{reason correctly}|\text{evidence})
```

conceptually.

**Diagnose retrieval versus ranker.** Search failure: correct product absent from candidates. Then final ranker cannot fix it. Need retrieval improvement. If correct candidate is present but ordered badly: ranker issue. Always ask: “Did the right answer/candidate enter the decision set?” This quickly localizes many failures.

**Structured lookup versus semantic retrieval.** Exact identifier: SKU, invoice number, ticket ID. Use deterministic lookup or lexical index. Don't force embedding similarity to recover exact key. Semantic request: “waterproof hiking shoes for winter.” Learned dense retrieval helps. Hybrid systems use both.

**Rules can complement models.** Rules are not inherently unsophisticated. They are excellent when: logic is known, coverage is explicit, exceptions are manageable, errors are high-severity. Example fraud: model predicts risk. Rules enforce: sanctions list, transaction limits, known compromised card. Learned risk and deterministic policy should coexist.

**Rule explosion is the danger.** If every model mistake becomes another rule: if x and y and z... eventually system becomes: contradictory, unmaintainable, impossible to reason about. So use rules only when they represent genuine stable invariants or business policy. Not as arbitrary patches for statistical errors.

**A decision test for rules.** Ask: Can a domain expert state the rule precisely? Will it remain true across future distributions? Would violating it always be wrong? If yes: rule likely appropriate. If instead: “usually users prefer X…” that is probabilistic. Model it.

**Product constraints.** Sometimes the best solution is neither rule nor ML. Example: model frequently confuses two high-risk actions because UI instruction is ambiguous. Product can require explicit structured choice: “Do you want to cancel the order or return it?” Reduce ambiguity before ML. A senior engineer changes the interaction when inference problem is unnecessarily hard.

**Ask for missing information.** If outcome depends on unobserved variable, no model can reliably infer it. Suppose user says: “Book my usual airport.” There are two equally plausible airports and no history. Do not hallucinate. Ask. This is a product/UX solution to irreducible uncertainty.

**Bayes error intuition.** If $P(Y|X)$ is intrinsically ambiguous because X lacks information, more model capacity cannot eliminate error. Need more features or user input. Senior ML system design includes recognizing information-theoretic limits.

**Deterministic optimization versus prediction.** Another common error: using a neural network to solve a combinatorial allocation that already has exact constraints. Example fulfillment: ML predicts: delivery times, demand, cost. Then optimizer chooses: warehouse, route, shipment allocation. Do not ask model to directly emit route if feasibility constraints are complex and exact.

**Prediction then optimization.** Architecture: ML estimates uncertain quantities then solver chooses feasible action. Formally: $\hat c_i=f_\theta(x_i)$ then:

```math
a^* = \arg\min_{a\in\mathcal F} C(a;\hat c)
```

Where $\mathcal F$ is hard feasibility set. This pattern is extremely important in Amazon logistics, ads, routing, and scheduling.

**Why not train model to output optimal action directly?** It may: violate constraints, generalize badly under capacity changes, make policies opaque. If solver is computationally affordable: let ML predict uncertain inputs. Let deterministic optimizer enforce feasibility. End-to-end policy learning can still be useful when optimization itself is too slow or unknown, but requires stronger justification.

**Example: delivery routing.** ML predicts: travel-time distributions. Operations research solver chooses route satisfying: vehicle capacity, delivery windows, driver constraints. A neural model directly predicting route could produce invalid tour. Use hybrid.

**Example: ads.** ML predicts: pCTR, pCVR. Auction/allocator uses: bids, budgets, eligibility, pricing. Prediction estimates outcome. Auction decides allocation. This is exactly the learned/deterministic boundary.

**Example: recommendation slate.** Ranker predicts per-candidate utility. Final compositor enforces: no duplicates, maximum category repetition, policy restrictions. Some diversity objectives may be optimization. Again, score != final decision.

**Example: fraud.** Model predicts: risk probability. Decision policy chooses: allow, challenge, review, decline based on expected cost. $`a^* = \arg\min_a E[\mathrm{Cost}(a,Y)|x]`$. Hard regulatory rules remain separate. Do not train model to mimic historical decline decision blindly. Historical policy may itself be suboptimal.

**Objective-design errors.** Suppose model makes structured errors because target is wrong. Example recommendation: optimizes CTR. Clickbait dominates. More training on CTR data makes problem worse. Need objective change:

```math
U = \mathrm{click} + \lambda \mathrm{satisfaction} - \mu \mathrm{hide}/\mathrm{report}
```

Not more data. This is one of the most important debugging distinctions.

**Label versus objective.** A model can be perfectly calibrated to wrong label. Then: offline metrics look excellent, product outcome poor. Before architectural changes ask: “Are we predicting the right thing?” This should always be in system-design diagnosis.

**Constraint learned as feature versus hard filter.** Sometimes constraint is not absolute. Example: price. User prefers cheap products but might pay more. Use feature. Example: item cannot be shipped to country. Hard filter. Know the semantic difference.

**Rules with uncertainty.** Some “rules” depend on uncertain external state. Example: inventory feed says maybe available. Could model risk of stockout. Then policy uses threshold. Do not pretend source is perfectly deterministic if it isn't. The boundary can be: probabilistic prediction + deterministic decision.

**Retrieval freshness.** If error is due to stale data: improving retriever model won't necessarily help. Example: product price updated but cache stale. Need freshness/SLA. A common senior-level diagnosis is:

**some ML errors are actually distributed-data consistency errors**

**Data quality before model quality.** Suppose predictions fail on a specific country. Check: feature missingness, schema, units, timestamps. Before adding model capacity. Structured edge cases often indicate data pipelines.

**Example unit bug.** Model trained with weight in kg. New region sends pounds. Errors concentrate in US. Could retrain on more US data and partially compensate. But correct fix is: unit normalization invariant. This illustrates model patch versus systems fix perfectly.

**Data validation rules.** Some semantics should be enforced: age ≥ 0, currency valid, timestamp monotonic where required, category ID exists. Don't make model robust to impossible malformed state if preprocessing can reject/correct it.

**Model robustness still matters.** Even with validators, real data can be messy. So defense: validate known invariants, model handles residual noise. This is not either/or. Hybrid layering creates robustness.

**Learning from residuals.** If deterministic baseline captures known structure: train model on residual. Example ETA: physics/routing baseline gives base time. Model predicts correction:

```math
\hat T=T_{\text{base}}+f_\theta(x)
```

This embeds known structure and reduces learning burden.

**Physics-informed hybrid systems.** DeepMind/scientific ML analogue: simulator encodes known laws. Model learns: unknown residual, surrogate, parameter correction. Do not ask network to relearn conservation laws from scratch when they are exact and enforceable.

**But hard-coded knowledge can be wrong.** Rules/physics assumptions may become stale. So monitor rule coverage/failure. Version deterministic logic like code. A rule is not automatically correct forever. Use tests and ownership.

**Rules need observability.** For each decision log: which hard filters fired, which rules applied. Otherwise rules become invisible shadow system. Metrics: rule trigger rate, override rate, conflict rate. Sudden increase indicates upstream shift.

**Rule conflict resolution.** If rules can conflict: define precedence. Better: central policy engine. Not hundreds of ad hoc ifs in ranking code. Policy should be declarative/versioned.

**Rules as safety envelope.** A useful architecture:

```text
Candidates
   |
   v
Hard eligibility
   |
   v
ML scoring
   |
   v
Optimization / slate
   |
   v
Final policy validation
```

Pre-filter prevents obvious invalids. Final validation catches race/stale state. Defense in depth.

**Why final validation matters.** State can change between: retrieval and: execution. Example product goes out of stock after ranking. Revalidate before checkout. Example user permission revoked after document retrieval. Revalidate before tool action. This is TOCTOU protection.

**Model may help detect rules, but should not define them.** Example: LLM extracts: “this contract contains export-controlled data.” Could assist classification. But if regulation requires deterministic blocking: policy engine acts on verified classification/metadata. If model uncertain: escalate. Do not let free-form model decide legal policy unreviewed.

**Human escalation.** For rare structured cases with high impact and low volume: human review may be optimal. Don't spend six months engineering model for: 20 ambiguous cases/year. Expected value matters. Use EngineeringCost versus: OperationalReviewCost. A mature design considers economics.

**Automation threshold.** Automate where: volume high and: error cost manageable. Escalate where: uncertainty × impact is high. A decision policy:

```math
\mathrm{if}~P(\mathrm{error}|x)\times \mathrm{Impact}(x)>\tau: \quad \mathrm{human}
```

conceptually. This applies in fraud, safety, enterprise agents.

**Structured edge cases are valuable signals.** If 90% of errors belong to five patterns: that's good news. It means you can design targeted mechanisms. Create: error taxonomy, root cause per class, owner, fix type. Do not throw them all into one retraining dataset.

**Error-class prioritization.** For class j:

```math
\mathrm{Priority}_j= \mathrm{Frequency}_j \times \mathrm{Impact}_j \times \mathrm{Fixability}_j
```

A frequent harmless error may rank below rare catastrophic one. This turns edge-case work into rational roadmap.

**Ablation before changing architecture.** For each failure class, run controlled experiments: add missing feature, use perfect retrieval, apply rule, simulate optimizer. Measure how much error disappears. This identifies bottleneck. Example: If providing correct document fixes 95% of failures: retrieval problem. If not: reasoning problem.

**Oracle analysis.** Very powerful. Replace one component with oracle: oracle retrieval, oracle feature, oracle classifier. Measure achievable improvement. If oracle retrieval raises answer accuracy from: 70 → 95%, retrieval is dominant bottleneck. If only: 70 → 73%, generation/model dominates. This is one of the best debugging tools.

**Candidate oracle.** For recommender/search: inject true best candidate into ranker set. If system still fails: ranking issue. If succeeds: retrieval issue. This decomposes end-to-end performance quantitatively.

**Perfect-feature oracle.** Suppose ETA poor for weather events. Feed true future weather in offline analysis. If error collapses: forecast input issue. If not: model architecture/target. Oracle tests prevent blind redesign.

**Counterfactual policy oracle.** For fraud: if perfect risk probability given, does current action policy minimize cost? Maybe no. Then improving classifier won't solve business outcome. Decision layer needs redesign. This is an advanced distinction.

**Error propagation formula.** End-to-end failure may be decomposed approximately:

```math
P(\mathrm{Fail}) = P(\mathrm{RetrievalFail}) + P(\mathrm{RankFail}|\mathrm{Retrieved}) +\dots
```

not exactly additive because dependencies overlap. But stage-wise conditional metrics help. A large system needs per-stage quality, not only final success.

**Build versus learn boundary by timescale.** Another useful framework: stable invariant → code/rule. slowly changing statistical pattern → model. rapidly changing fact → retrieval/state. real-time constraint → solver/policy. irreversible effect → transactional executor. This is compact enough to remember for interviews.

**Example: enterprise assistant.** Failure: wrong latest policy. Use retrieval. Failure: reads unauthorized doc. Use authorization rule. Failure: mis-summarizes retrieved policy. Model improvement. Failure: tries to email without permission. Tool policy. Failure: user's intent ambiguous. Clarification. Same application, five different mechanisms.

**Example: coding agent.** Failure: doesn't know latest API. Retrieval/docs. Failure: writes syntactically invalid code. Model + parser/checker. Failure: tests fail. Verifier + repair loop. Failure: tries deleting repository. Sandbox/capability. Failure: merge conflict. Deterministic VCS workflow. Again, model is one component.

**Example: Meta feed.** Failure: wrong interest inference. Model. Failure: blocked account appears. Hard filter. Failure: too much same creator. Slate constraint. Failure: new viral content missing. Freshness/retrieval. Failure: user clicked accidentally and profile overreacts. state update policy. Different roots.

**Example: Amazon search.** Failure: exact SKU absent. Lexical/identifier retrieval. Failure: semantically irrelevant result. model. Failure: out-of-stock item top result. fresh availability filter. Failure: ten near-identical variants fill page. slate constraint. Failure: delivery promise impossible. fulfillment planner. This is the answer style Amazon interviewers often value.

**Example: ads.** Failure: irrelevant high-bid ad wins. relevance eligibility. Failure: pCTR wrong. model/calibration. Failure: budget exhausted by morning. pacing controller. Failure: duplicate billing. transactional ledger/idempotency. Failure: advertiser ROAS misleading. causal measurement. Not one model can solve all of this.

**Example: DeepMind scientific ML.** Failure: surrogate violates conservation. physics constraint. Failure: uncertainty high in unseen region. active learning/new simulations. Failure: simulator too slow. surrogate model. Failure: optimizer chooses infeasible design. constrained solver. This shows the same architecture principle outside product ranking.

**Model fallback versus hard rule.** A rule can be too brittle if edge case evolves. Alternative: specialist model. Example: OCR model struggles with handwriting. Train handwriting specialist and route. This is appropriate when domain is complex but identifiable. Use rules for routing, models for uncertain subproblem.

**Mixture of experts at system level.** Not necessarily neural MoE. System router: if exact-ID query → lexical specialist. if semantic query → dense retriever. if high-risk transaction → fraud specialist. if uncertain → human. This is a modular architecture. Specialization can outperform one universal model.

**Routing errors become new failure mode.** If using specialists: router must be evaluated. Potential conservative route: when uncertain, run both or: use general model. Never ignore orchestration reliability. Modularity trades model simplicity for system complexity.

**Cascades.** Cheap deterministic/rule stage first. Then ML for unresolved cases. Example moderation: known malware hash → block. model classifier → score unknown files. human review → ambiguous. This is efficient and interpretable.

**Avoid rules that leak labels.** If training model after rules: historical labels may reflect those rules. Example fraud: all transactions from country X historically declined. Model learns country X = fraud without observing outcomes. This is selective-label bias. Rules affect future learning data. Important system interaction.

**Policy/model separation improves causal learning.** Log: model prediction and: final rule/policy action. Otherwise later training cannot distinguish: what model believed from: what system decided. This is essential in ads/fraud/agents.

**Decision logs.** A useful schema: features model_score model_version rules_triggered optimizer_inputs final_action policy_version outcome This enables debugging and retraining. If you only log final action, you lose causal structure.

**Rules can shadow.** Before enforcing new rule: run in shadow. Measure: how often fires, what decisions would change, false-positive risk. Then canary. Rules deserve release discipline too.

**Solver changes need experiments.** Changing slate optimizer or auction logic can shift ecosystem more than model update. Version and experiment it. Don't treat deterministic code as “non-ML therefore safe.” It still alters policy.

**Model + solver consistency.** If ranker trained assuming independent top-K but production optimizer applies strong diversity: training/serving objective mismatch. Potential: train with slate-aware loss or: include optimizer in evaluation. Hybrid systems still require joint optimization.

**Differentiable optimization?** Sometimes integrate solver into training. But only if complexity/benefit warrants. Often simpler: predict accurate utilities then optimize externally. Do not introduce differentiable solver just because it sounds sophisticated. Senior answers prefer operationally justified complexity.

**Rules that duplicate model features.** If rule says: “score down if seller return rate high” and model already uses return rate: could double-count. Hard rule only if threshold has policy meaning. Otherwise let model learn trade-off. Avoid overlapping soft logic scattered through stack.

**Product threshold versus model threshold.** Suppose fraud score calibrated: $p=0.02$. Policy chooses decline threshold based on economics. Threshold is not model property. If false-positive cost changes: change policy threshold without retraining. Separation improves agility.

**Calibration is critical for policy decisions.** If downstream optimizer treats score as probability: must calibrate. A model with better AUC but bad calibration may produce worse decisions. So before changing architecture, ask whether edge-case error is calibration problem.

**Slice calibration.** Overall calibration can be good. Rare high-risk slice bad. Use: hierarchical/slice calibration. If relation itself differs, retrain. If rank ordering good but probability scale off: calibrator is cheaper fix.

**Threshold instability.** If many decisions lie near threshold: small score noise causes flips. Could add: hysteresis, review band. Example: allow if <0.2, decline if >0.8, review otherwise. This is better than pretending classifier is certain everywhere.

**Reject option.** Classification need not always return class. Use: abstain. For edge cases: $P_{\max}< \tau \Rightarrow \mathrm{defer}$. Especially when volume small and error impact high. A well-designed system allows uncertainty to affect workflow.

**Conformal sets.** For classification, model can output set of plausible labels. If set size >1: don't execute irreversible action automatically. This gives a formal-ish uncertainty layer under assumptions. Again, not every decision must be forced.

**Distinguish ambiguity from out-of-distribution.** Ambiguous: two classes genuinely plausible. OOD: input unlike training data. Both may warrant fallback. But fixes differ: ambiguity → more information. OOD → collect new data/train. Use uncertainty + coverage.

**Out-of-distribution edge case.** Suppose model fails on new product category. Rules won't scale if category semantics complex. Collect labeled data and retrain. This is exactly where model improvement is appropriate. A senior answer shouldn't overuse deterministic logic either.

**New domain adaptation.** Options: fine-tune, adapter, specialist model. If failure slice small: specialist may minimize regression on main traffic. If slice grows: integrate into main model. Architecture can evolve.

**Catastrophic forgetting.** Adding edge-case data to global model can hurt main distribution. Use: replay, balanced sampling, regularization. Always measure regression matrix. “Fix edge cases” should not silently reduce core quality.

**Targeted fine-tuning.** If edge cases share semantic pattern: targeted fine-tune. But maintain broad validation. Overweighting rare class can alter calibration. Recalibrate afterward.

**Synthetic edge-case generation.** If structured pattern is underrepresented: generate controlled examples. Useful for: rare formats, corner cases, adversarial inputs. But verify synthetic realism. Do not replace deterministic rules with synthetic training if the rule is exact.

**Data augmentation versus invariant enforcement.** If invariant is: “rotating image shouldn't change class,” augmentation teaches invariance. If invariant is: “user without permission must not access file,” do not merely augment training. Enforce authorization. Know which invariants belong in representation and which in system control.

**When deterministic preprocessing is superior.** Example: date normalization, currency conversion, unit conversion, canonical identifiers. Do this before model. Don't ask network to infer that: 100 cm = 1 m from examples. Structured transformation reduces sample complexity and errors.

**Feature engineering is still useful.** Deep models don't eliminate obvious domain transformations. Examples: time since last event, log price ratio, normalized coordinates. If representation makes structure easier, use it. But avoid hundreds of brittle handcrafted rules replacing learning.

**Search query parser.** Exact constraints can be parsed: “red shoes under €100.” Price < 100 and color = red may be explicit. Semantic model handles fuzzy intent. Hybrid symbolic/neural query understanding is often strongest.

**Constraint extraction model.** Maybe LLM extracts: category=shoe color=red price_max=100 Then deterministic search filters enforce extracted constraints. But extraction can be wrong. Confidence or user-visible interpretation may be needed for high-impact constraints. This is model-to-structured-policy boundary.

**Verify model-extracted constraints against source.** If user explicitly said: “under 100,” parser can deterministically recover number. Use parser. LLM unnecessary. If natural phrasing complex: learned parser. But final representation should be structured. This reduces downstream ambiguity.

**Constraint relaxation.** Search may return zero results. Could relax soft constraints: brand preference. Never relax hard constraints: allergy, legal restrictions. Need semantic classification of constraints. This is product logic.

**Solver infeasibility.** If optimizer finds no feasible action: do not ask it to violate constraints. Fallback: relax only allowed constraints, ask user, decline action. Hard feasibility is part of product contract.

**Safety fallback hierarchy.** For agent: normal model path. If uncertain: verify. If policy conflict: deny. If ambiguous intent: ask user. If system dependency unavailable: fail closed for high-risk action. This is better than one generic fallback.

**Error-cost asymmetry.** False positive and false negative may have very different cost. A model's “accuracy” can hide this. Decision policy should use:

```math
\mathrm{ExpectedCost} = C_{\mathrm{FP}}P(\mathrm{FP}) + C_{\mathrm{FN}}P(\mathrm{FN})
```

Some edge cases need policy changes, not more classifier accuracy.

**Structured rare events.** Suppose false negatives occur only for transactions >€10K. Could use: higher threshold scrutiny, specialist model, human review. No need to globally alter model behavior for everyone. This reduces blast radius.

**Value-aware architecture.** Spend extra computation on high-impact edge cases. Example: normal transaction → cheap model. large transaction → graph model + human. This is adaptive compute applied to failure handling.

**Edge-case volume and economics.** For class j: volume $V_j$, impact $I_j$, engineering cost $E_j$. Fix if $V_jI_j > E_j$ roughly. Some very rare low-impact issues should simply be monitored. Engineering effort is finite.

**Maintenance cost of deterministic logic.** Every rule needs: owner, tests, expiration/review. Rules accumulate technical debt. Track rule count/trigger distribution. Retire obsolete ones. A rules engine without lifecycle governance becomes a second untested model.

**TTL for temporary rules.** Incident mitigation may add temporary rule. Give: expiry date. Example: block problematic catalog batch until data fixed. Do not let emergency patch become permanent hidden policy. This is an excellent operational practice.

**Shadow rules to collect counterfactuals.** If considering hard filter: shadow first. Log: would-have-filtered candidates. Assess: utility, false positives. This produces data for deciding whether rule should be model feature instead.

**Rules can bootstrap model.** If a rule approximates label: use it as weak supervision. Eventually train model. But keep hard rule if violation remains unacceptable. Weak supervision and enforcement are separate uses.

**Model can replace complex soft rules over time.** Legacy system may have 500 ranking heuristics. Train model to combine features. Retain only: hard invariants. This often simplifies architecture. Good modernization reduces soft-rule sprawl.

**Final policy should be explicit.** Think:

```math
\mathrm{FinalAction} = \mathrm{Policy}( \mathrm{Prediction}, \mathrm{RetrievedState}, \mathrm{Constraints}, \mathrm{Optimization}, \mathrm{Risk} )
```

Not: $\mathrm{FinalAction}=\mathrm{ModelOutput}$. This formula summarizes the entire mock.

**Debugging framework.** When an edge case occurs, ask in order:

1. Was necessary information available?
2. Was correct candidate/action in support?
3. Did model estimate value correctly?
4. Did deterministic policy apply correctly?
5. Did optimizer choose correctly?
6. Did executor commit correctly?
7. Was objective itself correct?

This gives a reusable failure-localization sequence.

**Oracle decomposition example.** Suppose end-to-end success = 82%. With oracle retrieval: 94%. With oracle ranker but real retrieval: 84%. Therefore retrieval dominates. Don't waste effort training bigger ranker. This type of analysis is extremely persuasive in interviews.

**Oracle policy example.** Fraud model AUC excellent. With perfect probability but current thresholds: loss improves only 2%. With current predictions but optimal decision policy: loss improves 15%. Then decision layer is bottleneck. This demonstrates why ML metric isn't always product metric.

**Reliability layer example.** Agent reasoning succeeds 95%. But task success only 70% because retries duplicate side effects. Model improvement from 95→97% solves little. Need transactional executor. Again, optimize bottleneck.

**Product constraint example.** Users frequently ask ambiguous command: “remove my account.” Could mean: logout, delete account, disconnect integration. No classifier can guarantee intent. Product should present structured options. This is a product-design fix.

**When to retrain after all.** Retrain if: same information and policy are available, system constraints correct, but model systematically misestimates outcome. Then collect targeted examples. Possibly change architecture. This is the clean definition of a model problem.

**When to use retrieval.** Use retrieval if: information exists externally, changes faster than model lifecycle, answer requires exact provenance/current state. Examples: documents, inventory, prices, current policy. Retrieval solves knowledge availability.

**When to use deterministic rules.** Use rules if: condition is precise, violation always wrong, logic stable/auditable. Examples: ACL, legal eligibility, type compatibility, schema validity. Rules solve invariants.

**When to use optimization.** Use optimizer if: multiple decisions interact, hard constraints couple choices, objective is explicit. Examples: route planning, budget allocation, slate composition, warehouse assignment. Optimizers solve allocation.

**When to use product constraints.** Use product/UX change if: user intent unavailable, risk too high, automation not justified. Examples: clarification, confirmation, restricting unsupported actions. Product constraints reduce problem ambiguity.

**When to use human review.** Use humans if: volume low, impact high, label/decision ambiguous. Humans solve cases where automation ROI or confidence is insufficient. But human review should be instrumented for future learning.

**Example full redesign — search.** Observed errors:

1. unavailable products;
2. exact model numbers missed;
3. subtle semantic relevance errors;
4. page shows five near-identical products.

Fix: availability → deterministic fresh filter. model number → lexical/structured retrieval. semantic errors → retriever/ranker training. duplicates → slate optimizer. One model should not solve all four. This is exactly the answer style the mock tests.

**Example full redesign — agent.** Errors:

1. outdated API usage;
2. unauthorized file access proposal;
3. duplicate email after timeout;
4. poor code choice.

Fix: outdated API → retrieval. unauthorized access → policy/sandbox. duplicate email → idempotent transactional executor. poor code choice → model training/verifier. Again, each error belongs to different subsystem.

**Example full redesign — fraud.** Errors:

1. sanctioned entity allowed;
2. new fraud pattern missed;
3. too many false declines around threshold;
4. review team overloaded.

Fix: sanctions → deterministic list. new fraud → model/graph features. threshold → calibrated expected-cost policy/review band. review overload → queue optimization/prioritization. No single accuracy metric captures this.

**Example full redesign — LLM enterprise assistant.** Errors:

1. stale policy answer;
2. unauthorized source cited;
3. unsupported factual statement;
4. overly long answer.

Fix: stale → retrieval freshness. unauthorized → ACL enforcement. unsupported → grounding/verifier. verbosity → output policy/prompt. Only some of these need model changes.

**Strong 5-minute answer.** A strong answer would sound like: “I would first cluster the remaining failures by mechanism rather than feeding them all back into training. The key distinction is whether the system lacks statistical generalization, information, a deterministic invariant, or an allocation/execution mechanism. Only the first category is primarily a model-training problem.” Then: “For hard properties such as authorization, inventory eligibility, schema validity or regulatory restrictions, I would use deterministic enforcement. A learned score can help predict risk or relevance, but it should not be the only mechanism protecting an invariant. If the issue is rapidly changing knowledge—prices, policies, current documents—I would retrieve or query it at decision time rather than attempting to memorize it in model weights.” Then: “If multiple candidate decisions interact under capacity or business constraints, I would separate prediction from optimization: the model estimates uncertain quantities such as relevance, conversion probability or travel time, and a deterministic solver selects a feasible action. For ambiguous user intent or high-impact decisions where required information is missing, the correct solution may be clarification, abstention or human review rather than a larger model.” Then: “I would use oracle analyses to identify the actual bottleneck. For example, inject the correct candidate to distinguish retrieval from ranking, or use perfect features to determine whether an upstream data problem dominates. I would also log the full decision decomposition—model score, rules, optimizer and final action—so future training does not confuse policy decisions with ground truth.” Finally: “The architectural principle is that the model estimates uncertain aspects of the world; deterministic systems enforce known truths, permissions and feasibility. A senior design minimizes both model burden and rule sprawl by placing each failure mode in the mechanism best suited to solve it.”

**What separates a senior answer.** A medium answer says: “Add more training examples for the edge cases and maybe some business rules.” A senior answer explicitly distinguishes missing information from bad prediction, hard invariants from soft preferences, prediction from optimization, and uncertainty from ambiguity; uses retrieval for dynamic knowledge, deterministic policies for non-negotiable constraints, solvers for coupled feasible decisions, and transactional execution for irreversible effects; uses oracle component substitutions to identify the actual bottleneck before investing; and recognizes that a product clarification or human review path can be the optimal solution when the information required for a reliable automated decision simply does not exist.

### Expert check: Mock 14 (structured residual errors)

**Decide by measured value, not by technique.** The mock's oracle decomposition (82% end to end, 94% with perfect retrieval, 84% with a perfect ranker) is the right instrument: it shows that retrieval holds most of the remaining value. The same logic decides between rules, retrieval, optimization and models. A rule is worth adding only if its accuracy on the cases where it fires exceeds the model's accuracy on those cases, measured on held-out data and monitored after launch, because rules decay as the world changes (Chapter 74; Mock 17 below, on the cost of keeping each component alive).

**Rubric: what fails the bar.** A candidate fails who retrains a larger model for every residual error, adds rules without measuring them or giving them owners, or fixes errors without classifying them first. A candidate passes who classifies errors by cause, estimates the value of each fix with oracle experiments, chooses the cheapest mechanism that captures it, and gives every rule an owner, a metric and an expiry.

## Mock 15 — “The Model Ranks Well but Its Probabilities Are Miscalibrated and Drift Differently Across Regions and Segments”

> **Interview prompt.** “Design a system that predicts a probability used directly in a high-stakes business decision. The model has excellent ranking metrics, but its probabilities are badly calibrated and drift differently across regions and user segments.”

> **What this mock combines.** This mock asks you to separate discrimination from calibration, derive decision thresholds from expected cost, handle delayed labels and base-rate shift, design slice/hierarchical calibration, recalibration cadence, uncertainty, monitoring, and explain why a model with better AUC can still produce worse decisions than a weaker but calibrated model.

Assume the interviewer says: “We have a model whose probability estimate is used directly in a high-stakes business decision. Its AUC and ranking metrics are excellent, but its probabilities are badly calibrated. Calibration also drifts differently across regions and customer segments. Design the system.” Examples include: - fraud probability driving approve/challenge/decline; - conversion probability driving ad allocation; - default probability driving credit-like risk decisions; - failure probability driving escalation; - purchase probability driving marketplace allocation; - ETA/on-time probability driving delivery promises. The key principle is:

```math
\text{discrimination} \neq \text{calibration} \neq \text{decision quality}
```

A model can be excellent at ordering examples while being unusable as a probability estimator.

**Start by separating the three layers.** I would structure the system as:

```text
Features
   |
   v
Predictive Model
   |
   v
Raw Score
   |
   v
Calibration Layer
   |
   v
Estimated Probability
   |
   v
Decision Policy / Optimizer
   |
   v
Action
```

Conceptually: $s=f_\theta(x)$ $\hat p=g_\phi(s,x_{\text{cal}})$

```math
a^* = \arg\min_a E[C(a,Y)\mid \hat p,x]
```

This separation is fundamental. The model estimates relative risk. The calibrator maps score to meaningful probability. The policy decides what to do with that probability.

**Why AUC can remain excellent while calibration is terrible.** AUC depends primarily on ordering. Suppose true probabilities are 0.1, 0.2, 0.8, 0.9. Model predicts 0.001, 0.01, 0.99, 0.999. Ordering is perfect. AUC can be excellent. But probabilities are badly overconfident. More generally, any strictly monotonic transformation of a score preserves ranking: $`s'_i=h(s_i)`$, for monotonic h. So: $\mathrm{AUC}(s')=\mathrm{AUC}(s)$ while calibration can change radically. A very useful interview statement is:

**AUC answers “who is riskier?”; calibration answers “how risky are they?”**

**Why this matters economically.** Suppose the model predicts fraud probability: $\hat p=0.20$. Whether we decline depends on actual meaning of 20%. If true rate is actually: 5%, we may decline far too many legitimate users. If true rate is 60%, we may be far too permissive. When probability enters a cost function, calibration becomes operationally critical.

**Derive the decision threshold instead of guessing it.** Consider two actions: $a=\mathrm{Intervene}$ or $a=\mathrm{DoNothing}$. Let: $C_{\mathrm{FP}}$ be intervention cost when event would not occur. Let: $C_{\mathrm{FN}}$ be cost of failing to intervene when event occurs. If $p=P(Y=1|x)$, expected cost of intervening is $(1-p)C_{\mathrm{FP}}$. Expected cost of doing nothing: $`\mathrm{pC}_{\mathrm{FN}}`$. Intervene when: $`(1-p)C_{\mathrm{FP}}< \mathrm{pC}_{\mathrm{FN}}`$. Therefore:

```math
p> \frac{C_{\mathrm{FP}}} {C_{\mathrm{FP}}+C_{\mathrm{FN}}}
```

under this simplified cost matrix. This is why calibrated probability matters.

**General decision formulation.** For arbitrary actions:

```math
a^* = \arg\min_a \sum_y P(y|x) C(a,y,x)
```

For fraud, actions may be:

```math
\lbrace \mathrm{allow}, \mathrm{challenge}, \mathrm{manualReview}, \mathrm{decline} \rbrace
```

For ads: $\lbrace \mathrm{show}, \mathrm{notShow}, \mathrm{bidAdjustment} \rbrace$. For fulfillment: different promise dates. The probability model should not hard-code business policy.

**Policy threshold is not a model hyperparameter.** This distinction is often tested. If business costs change tomorrow: you may change: $\tau$ without retraining the model. For example, manual-review capacity changes. Or fraud loss increases. The risk model can stay fixed while decision thresholds move. Keeping prediction and policy separate improves agility.

**Start diagnosis with calibration reliability plots.** For predictions around: 0.1, does event happen approximately 10% of the time? Bin predictions and compare: $E[Y|\hat p\in B]$ versus: $E[\hat p|\hat p\in B]$. Perfect calibration lies on: $y=x$. If model says 0.8 but observed frequency is 0.5: overconfident.

**Calibration must be measured on representative data.** If evaluation set is balanced 50/50 but production prevalence is 0.5%, probability calibration measured there may be meaningless for production. Calibration dataset must reflect the deployment distribution or be corrected appropriately. This is particularly important for fraud and rare events.

**Brier score.** For binary event: $\mathrm{BS} = \frac1N \sum_i (\hat p_i-y_i)^2$. Lower is better. It measures probability quality. But Brier score mixes: calibration and: resolution/discrimination. Use it alongside reliability analysis.

**Log loss.**

```math
L = -\frac1N \sum_i [ y_i\log\hat p_i + (1-y_i)\log(1-\hat p_i) ]
```

Strongly penalizes confident wrong predictions. Useful for probabilistic forecasting. But if labels are noisy, rare mislabels can dominate. Again, no one metric suffices.

**Expected Calibration Error.** A common metric:

```math
\mathrm{ECE} = \sum_b \frac{|B_b|}{N} \left| \mathrm{acc}(B_b)-\mathrm{conf}(B_b) \right|
```

Useful summary, but be careful. ECE depends on: binning strategy, number of bins, sample size. It can hide important rare slices. Never rely solely on global ECE.

**Calibration intercept and slope.** Fit:

```math
\mathrm{logit}(Y) = \alpha + \beta \mathrm{logit}(\hat p)
```

Interpretation roughly $\alpha\neq0$ means global bias. $\beta<1$ often means overconfident predictions. $\beta>1$ often means under-dispersed/underconfident predictions. These provide useful diagnostics.

**Calibration by decision region matters most.** Suppose operational threshold is $p=0.02$. Perfect calibration between: 0.8–1.0 may be irrelevant. You need high precision around: 0.01-0.05. Calibration evaluation should emphasize decision-sensitive regions. This is a senior-level point.

**Cost-weighted calibration.** If certain errors have larger impact, evaluate: $E[ w(x) |\hat p-P(Y=1|x)| ]$. Or directly evaluate expected policy cost. Ultimately: DecisionUtility is more important than global calibration metrics. Calibration is instrumental.

**Basic post-hoc calibration.** If ranking is good and only probability mapping is wrong, don't immediately retrain the whole model. Fit: g(s) on a held-out calibration set. This preserves ranking while correcting probability scale. This is often the cheapest and safest fix.

**Platt-style scaling.** For binary classifier score s: $\hat p = \sigma(\mathrm{as}+b)$. Only two parameters. Advantages: simple, stable, works with modest calibration data. Assumes approximately logistic relationship between score and log odds. Good baseline.

**Temperature scaling.** For neural logits z: $\hat p = \sigma(z/T)$ in binary form. For multiclass:

```math
p_k = \frac{e^{z_k/T}} {\sum_j e^{z_j/T}}
```

Single parameter: T. Good for correcting systematic over/underconfidence. But cannot correct arbitrary calibration shapes.

**Isotonic regression.** Fit monotonic nonparametric mapping: g(s). Advantages: flexible. Preserves score ordering. Disadvantage: needs more data, can overfit sparse regions, stepwise probabilities. Useful when calibration curve is clearly nonlinear.

**Beta calibration and richer methods.** Can use more flexible low-dimensional parametric mappings. But interview priority should remain: start simple, validate. A sophisticated calibrator isn't automatically better. It can overfit and be operationally harder to maintain.

**Calibration should usually use held-out data.** Do not calibrate on same data used to fit model. Otherwise probabilities can look artificially good. Typical split: train model, validation/model selection, calibration, final test. At very large scale, temporal splitting is often better.

**Temporal calibration split.** Train through: June. Fit calibrator: July. Evaluate: August. This better approximates real deployment drift than random splitting across the same time window. For dynamic systems, calibration is fundamentally temporal.

**Why calibration drifts.** Several possibilities: base-rate change, covariate shift, concept drift, policy change, label definition change, selection bias. These require different responses. Do not simply “recalibrate” every observed degradation without knowing why.

**Base-rate or prior shift.** Suppose fraud prevalence changes: $P(Y=1)$ but: $P(X|Y)$ is approximately unchanged. Ranking can remain stable while calibration shifts. This is a classic label/prior shift. A recalibrator may fix it rapidly, and in the pure case it has a closed form: if the prevalence moves from $\pi$ to $\pi'$ while $P(X\mid Y)$ stays fixed, adding $\log\frac{\pi'}{1-\pi'}-\log\frac{\pi}{1-\pi}$ to every calibrated logit restores calibration (ML Chapter 11, "Calibration under shift"; ML Chapter 57, "Label shift by maximum likelihood", for estimating $\pi'$ without labels). *(Sharpened in this edition.)*

**Odds correction under pure prior shift.** If old prevalence is $\pi_{\mathrm{old}}$ and new prevalence: $\pi_{\mathrm{new}}$, under ideal prior-shift assumptions:

```math
\mathrm{logit}(p_{\mathrm{new}}) = \mathrm{logit}(p_{\mathrm{old}}) + \log \frac{\pi_{\mathrm{new}}}{1-\pi_{\mathrm{new}}} - \log \frac{\pi_{\mathrm{old}}}{1-\pi_{\mathrm{old}}}
```

This shifts the intercept while largely preserving ranking. It's useful intuition. But verify the prior-shift assumption.

**Covariate shift.** P(X) changes. For example: new customer segment enters. Calibration can degrade if model has different error profile there. Need evaluate: $P(Y|\hat p,X_{\mathrm{slice}})$. Might require segment-aware calibrator or model retraining.

**Concept drift.** The relationship itself changes: $P(Y|X)$ changes. Example fraudsters adapt. Then post-hoc calibration may not be enough. Ranking itself can eventually degrade. Retraining/features needed. This is a critical distinction:

**recalibration fixes probability mapping; it cannot recover missing predictive signal.**

**Segment-specific calibration.** Suppose: EU users are overpredicted. US calibrated. New users underpredicted. One global mapping: g(s) may not suffice. Could use g(s,region,segment). But this introduces data sparsity and maintenance complexity.

**Naive per-segment calibrators can overfit.** If a region has: 200 positive examples, isotonic regression may be unstable. Use hierarchical shrinkage. Let: $\phi_s$ be segment calibration parameters. Regularize toward global: $\phi_s\sim N(\phi_0,\Sigma)$. Large segments learn independently. Small segments borrow strength.

**Hierarchical calibration.** Conceptually:

```math
\mathrm{logit}(p) = a_0+b_0s + a_{\mathrm{region}} + b_{\mathrm{region}}s
```

With strong regularization on regional terms. This captures systematic region differences without fitting completely independent models. Very useful in large multi-market systems.

**Calibration features should be stable.** Potential calibrator features: region, device class, new/existing customer, category. Avoid hundreds of unstable high-dimensional features. Otherwise calibrator becomes another full model. At that point, perhaps underlying model should be retrained instead.

**Calibration is not an excuse for bad modeling.** If calibration layer needs: 500 features and a deep network, maybe base model misses important interactions. Post-hoc calibrator should generally be simpler than predictive model. Use it to adjust scale, not rebuild prediction from scratch.

**Region-specific base rates.** Suppose event rate: Region A: 1%. Region B: 10%. A model trained globally may rank correctly in each but produce wrong probability. Region feature in model may help. Or regional calibrator. Choice depends whether differences are purely prior or feature-conditioned.

**Segment calibration can conflict with individual calibration.** A model can be calibrated globally but not within groups. This is expected. Calibration satisfies: $P(Y=1|\hat p=p)=p$. Group calibration asks: $P(Y=1|\hat p=p,G=g)=p$. Stronger condition. Important when decisions differ by geography/segment.

**Fairness and calibration can conflict with other criteria.** In groups with different base rates, simultaneously satisfying various fairness constraints can be mathematically incompatible except under special conditions. Do not casually promise: equal FPR, equal FNR, and group calibration all at once. Product/legal policy must choose appropriate objective. This is a sophisticated high-stakes point.

**Do not use protected attributes casually.** Segment calibration may involve sensitive attributes. Whether they may/should be used depends on policy/law/application. Technically useful does not imply appropriate. If used for monitoring but not serving, make that distinction explicit.

**Base-rate monitoring.** Maintain: $\hat \pi_s(t)$ for each segment s. But labels may be delayed. So current base rate may not be directly observable. Need mature-cohort or nowcasting approach.

**Delayed labels.** Suppose chargebacks arrive after: 30 days. You cannot know today's true calibration immediately. Recent “negative” examples are censored. If you recalibrate treating them as negatives: system becomes badly biased. This is one of the most important pitfalls.

**Mature cohorts.** For 30-day label: only evaluate events older than: 30 days or chosen maturity horizon. Calibration dashboard might say: “latest fully mature cohort: August 1.” This sacrifices freshness for correctness.

**Label-delay modeling.** Alternatively estimate:

```math
P(Y=1|Y \text{ not yet observed at }t,x)
```

Survival/hazard models can nowcast eventual event probability. Useful when waiting full maturity is too slow. But now calibration depends on another model. Validate carefully.

**Delay-adjusted calibration.** Suppose only 60% of eventual fraud labels arrive within seven days. A naïve seven-day event rate underestimates prevalence. Use estimated maturation curve. Track:

```math
F(\Delta)=P(\mathrm{label}~\mathrm{observed}~\mathrm{by}~\Delta|\mathrm{eventual}~\mathrm{positive})
```

Then adjust monitoring.

**Selective labels.** Fraud example: high-risk transactions are declined. We never observe whether they would have become fraud if allowed. Observed labels exist mostly for approved transactions. Then $P(Y|X,A=\mathrm{allow})$ is not necessarily: $P(Y|X)$. Calibration measured only on approved traffic is policy-selected.

**This can create apparent good calibration.** A model may look excellent on allowed transactions because risky cases were removed. But probability estimates for declined region are unverified. If policy changes threshold: you enter unsupported region. This is dangerous.

**Safe exploration / alternative actions.** To gather labels in uncertain zones: challenge, manual review, low-value controlled approval. Not reckless exposure. The product action space can be designed to obtain information safely. This links calibration to causal data collection.

**Propensity logging.** If current policy probabilistically chooses action: log: $\mu(a|x)$. Then off-policy estimators can help. But support remains necessary. If action probability was zero in a region: historical data cannot directly identify outcome there.

**Post-treatment labels.** Suppose intervention changes outcome. Fraud challenge may prevent fraud. Then the label under action differs from natural outcome. Maybe what we need isn't: $P(Y|X)$ but: $P(Y(a)|X)$ for each action. This becomes causal decision modeling. A single risk probability may be insufficient.

**Example: intervention effectiveness.** If challenge prevents: 80% of fraudulent transactions but annoys: 5% legitimate users, decision needs treatment effects. Expected utility:

```math
\mathrm{EU}(\mathrm{challenge}) = p\cdot \mathrm{Benefit}_{\text{prevent}} - (1-p)\cdot \mathrm{FrictionCost}
```

If treatment effectiveness varies by user: need model that predicts those outcomes. Calibration of underlying event risk is still important but not the whole decision problem.

**Calibration drift from policy changes.** Suppose threshold moves. Traffic reaching downstream system changes. Observed label distribution changes. Calibration may appear to drift. This is policy-induced selection shift. Always log policy version. Model monitoring must know who was exposed to which decision rule.

**Calibration architecture.** A robust design:

```text
Raw model score
      |
      v
Global calibrator
      |
      v
Segment adjustment
      |
      v
Probability
      |
      v
Policy / cost model
      |
      v
Action
```

Version each component independently. The calibrator can update more frequently than base model.

**Calibrator publication cadence.** If ranker remains stable but base rates move daily: update calibrator hourly/daily. Global model retraining may remain weekly. This is exactly the fast-state/slow-parameter principle again. Calibration has smaller blast radius than backbone retraining.

**Training continuously is not serving continuously.** Generate candidate calibrator every hour. Publish only if it passes: mature validation, monotonicity, slice metrics, policy simulation. This preserves control.

**Calibrator rollback.** Keep previous: $g_{\phi_{\mathrm{old}}}$ warm. If decision volumes change unexpectedly after new calibration: rollback immediately. No need roll back whole model. Component separation reduces blast radius.

**Policy simulation before deployment.** Take historical representative score stream. Apply: old calibrator + policy versus: new calibrator + same policy. Estimate: action rates, expected cost, review volume, decline volume. This catches major operational shifts.

**Threshold volume sensitivity.** If score density is high near threshold: tiny calibration change can move huge traffic. Let score density near $\tau$: $f(\tau)$ be high. Then: small probability shift → large action-volume change. Monitor decision elasticity. This matters for operations.

**Review-capacity constraints.** Suppose manual review capacity: 100K/day. Policy cannot send: 500K/day. Then decision optimization has resource constraint: $\sum_i 1[a_i=\mathrm{review}] \le C_{\mathrm{review}}$. Calibration feeds a constrained allocator. Thresholds may need dynamic adjustment. This is prediction + optimization again.

**Dynamic thresholding can cause instability.** If queue high: raise review threshold. Then fewer cases reviewed. But labels become more selected. Future calibration dataset changes. Log threshold/policy. Feedback effects matter.

**Separate risk from capacity shadow price.** A transaction's calibrated risk should not change because review queue is full. Decision does. Keep: $p_i$ stable. Policy incorporates: $\lambda_{\mathrm{capacity}}$. This maintains interpretability.

**Calibration for ads.** pCTR used in auction. If pCTR systematically overestimated: ads with those profiles win too often. Advertisers may be overcharged or pacing misallocated depending auction semantics. Thus calibration directly affects economics. AUC alone is insufficient.

**Calibration for conversion.** Be explicit about probability semantics. If $\mathrm{pCVR}=P(\mathrm{purchase}|\mathrm{click})$, expected purchase/impression: $\mathrm{pCTR}\times \mathrm{pCVR}$. If $\mathrm{pCVR}=P(\mathrm{purchase}|\mathrm{impression})$, do not multiply again. A semantic mistake can be larger than calibration error. Always define target probability first.

**Calibration for ETA promises.** Suppose model predicts P(delivered by Friday)=0.95. Promise policy relies on that. If actual coverage only: 80%, customer promises fail. Distribution/quantile calibration matters. Calibration is not only binary classification.

**Quantile calibration.** For predicted quantile: $\hat q_\tau(x)$, we want approximately $P(Y\le \hat q_\tau(x)) = \tau$. For 95th percentile ETA: about 95% of actual times should fall below predicted q95. Measure by slice. Same conceptual problem.

**Multiclass calibration.** If model predicts category distribution: $p_1,\ldots,p_K$, need calibration of class probabilities. Temperature scaling common. But class-specific calibration may differ. High-stakes decisions may require one-vs-rest calibration for critical class.

**Top-label calibration is not full distribution calibration.** A classifier can have calibrated top-class confidence but poor probabilities for other classes. If downstream optimizer uses full probability vector: evaluate full distribution. Use: log loss, classwise reliability.

**Distribution calibration for forecasting.** For probabilistic forecast: $F(y|x)$, use: PIT diagnostics, coverage, CRPS. If decision uses tails: calibrate tails specifically. Mean accuracy does not guarantee distribution quality.

**Region drift diagnosis.** Suppose calibration degrades only in Italy while Germany remains healthy. Compare: score distribution, feature distribution, base rate, policy, label delay. Potential causes: local fraud attack, regional product launch, feature bug, currency/unit issue. Do not immediately fit a new regional calibrator. First understand cause.

**Feature pipeline bugs can masquerade as calibration drift.** If one region's feature defaults to zero: ranking may remain somewhat okay, but probabilities shift. Check missingness/freshness. A new calibrator might hide the bug temporarily. Never use calibration as bandage for data corruption.

**Model output shift with constant event rate.** If score distribution changes suddenly but mature outcome base rate does not: model/input pipeline issue. If scores stable but event rate changes: base-rate shift. This simple comparison helps localization.

**Calibration intercept drift.** If mostly global offset: intercept changes. Likely base-rate shift. If slope changes: model confidence relationship changed. If nonlinear distortion: more complex distribution/concept shift. Plot calibration curve over time.

**Calibration monitoring matrix.** For each region/segment/time window track: sample size, positive count, mean predicted probability, observed rate, Brier, log loss, calibration intercept, calibration slope. Also policy action rate. This provides much more signal than ECE alone.

**Minimum sample size.** Do not alert on calibration from 10 positives. Use: confidence intervals, minimum event counts. For rare segments: aggregate longer window or: hierarchical estimate. Otherwise dashboards become noise.

**Binomial uncertainty.** If k positives out of n: observed rate itself has uncertainty. Reliability plots should show confidence intervals. A noisy small bin should not trigger aggressive recalibration.

**Adaptive binning.** Equal-width bins may leave high-risk tails sparse. Equal-frequency bins give more stable estimates. For operational threshold region: custom bins around threshold. Calibration visualization should match decision needs.

**Hierarchical monitoring.** If small region lacks enough positives: shrink estimate toward parent region/global. This improves stability. But still flag that uncertainty is high. Never present a precise calibration number unsupported by data.

**Calibration uncertainty itself affects policy.** If predicted probability: 0.15 but calibrator uncertainty large: maybe send to review rather than auto-decline. High-stakes decision could use: posterior interval, not just point estimate. This is an advanced design option.

**Conformal-style risk sets.** Could produce confidence bounds on risk. If interval crosses action threshold: defer/escalate. For example $p\in[0.08,0.22]$ and decline threshold: 0.15. Then decision uncertain. This may justify review.

**But uncertainty estimates must be validated.** A wide Bayesian-looking interval is not automatically trustworthy. Evaluate empirical coverage. Do not add uncertainty machinery that is itself uncalibrated.

**Calibration after class rebalancing.** Suppose training oversamples fraud: true positive rate: 1%. Training sample: 50%. Raw network probability will generally not be production probability. Either: correct logits for prior, or: calibrate on representative production data. This is very common.

**Prior correction intuition.** If model learns odds under training prior: $\pi_{\mathrm{train}}$, adjust to deployment prior: $\pi_{\mathrm{deploy}}$. But only valid under assumptions about class-conditional sampling. Simpler operationally: fit calibrator on deployment-like held-out data.

**Focal loss and calibration.** Focal loss may improve rare-class discrimination but can worsen probability calibration. Similarly: class weighting, oversampling. Ranking gains don't guarantee probabilistic correctness. Always recalibrate after training choices that alter loss weighting.

**Regularization and calibration.** Modern neural networks can be overconfident. Label smoothing can affect calibration. Ensembling often improves probability estimates. But serving cost matters. Use post-hoc calibration before expensive ensemble if discrimination already strong.

**Deep ensembles.** Train multiple models: $p= \frac1M\sum_m p_m$. Can improve: calibration, uncertainty. Cost: training and serving. May be justified in high-stakes low-QPS systems. Not automatically for million-QPS ads.

**Ensemble disagreement.** Variance across models can identify epistemic uncertainty. Useful for: review escalation, OOD detection. Again, expensive. Could distill ensemble into single calibrated model afterward.

**Calibration under OOD.** A calibrator trained on normal traffic can become dangerously confident on OOD inputs. Need separate: support/OOD signal. If request outside training support: probability may not be reliable regardless of calibration. Potential fallback: human/review/default safe action.

**OOD plus calibration.** Conceptually:

```math
\mathrm{ReliableProbability} = \mathrm{CalibratedScore}
```

only conditional on: $x\in \mathrm{SupportedDistribution}$. Monitoring must track both. Calibration is not a global guarantee for arbitrary input.

**Score clipping is not calibration.** Setting: $p=\min(\max(s,0.01),0.99)$ may reduce extreme confidence but does not make probabilities correct. Useful numerical guardrail. Not statistical calibration. Be precise.

**Threshold tuning is not calibration either.** Choosing threshold that achieves desired precision at one point does not make scores probabilistic. A threshold can work operationally while probability estimates remain wrong. If downstream uses only one fixed threshold, full calibration may be less important. But high-stakes multi-action systems often benefit from true probabilities.

**Calibration can preserve ranking.** Monotonic calibrators preserve ordering: Platt scaling with a positive slope and temperature scaling exactly, isotonic regression up to ties, because it is non-decreasing and merges neighbouring scores into flat steps, which can lower AUC slightly on small calibration sets. *(Sharpened in this edition: the handbook said that all three "usually" preserve ordering.)* Therefore if AUC already excellent: post-hoc calibration can improve decisions without hurting retrieval/ranking. This is a major practical advantage.

**Non-monotonic segment calibrators can change global ordering.** If separate regions use different mappings: candidate A in region 1 and B in region 2 may reorder globally. Usually decisions are within region, so okay. But if one global allocation compares calibrated values across segments: group-specific calibration changes allocation. This must be intentional.

**Cross-segment allocation problem.** Ads or marketplace may compare candidates from different categories/regions. If probabilities aren't comparable: allocation inefficient. Calibration creates common economic scale. This is one reason calibrated probabilities matter beyond thresholding.

**Calibrate the quantity downstream actually needs.** If auction needs: expected value: $E[V|x]$, don't separately calibrate purchase probability while ignoring purchase value distribution. Maybe predict $P(\mathrm{purchase}|x)$ and $E[\mathrm{value}|\mathrm{purchase},x]$. Then $\mathrm{EV} = p\times E[\mathrm{value}|\mathrm{purchase},x]$. Both components may need calibration.

**Calibration of expected loss.** Fraud policy may need $E[\mathrm{loss}|x]$. Risk probability alone insufficient if losses vary from: €5 to €50,000. Predict: event probability and: conditional severity. Then:

```math
E[\mathrm{loss}] = P(\mathrm{fraud}|x) E[\mathrm{loss}|\mathrm{fraud},x]
```

Policy acts on expected cost. This is more principled than probability threshold alone.

**Severity calibration.** Conditional loss model can drift too. Maybe fraud probability stable but average transaction size doubles. Expected risk changes. High-stakes systems should model both frequency and severity.

**Decision simulation.** Before calibrator launch, replay: historical score stream, new calibrator, cost matrix. Estimate: false positives, false negatives, review volume, expected loss. This ties statistical calibration directly to business outcome.

**But historical replay is policy-selected.** If decisions censored labels: simulation has limitations. State assumptions explicitly. For large policy change, use: controlled experiment, shadow review, safe exploration. Do not overclaim offline counterfactual accuracy.

**Online A/B for calibration.** Can test new calibrator/policy. But if calibrator changes high-stakes actions: start with: shadow, manual review, small bounded canary. Not blindly 50/50. Experiment design must respect risk.

**Shadow mode.** Run: old probability/policy and: new calibrated probability on same traffic. Log disagreement. Sample high-impact disagreements for human/expert review. This is very informative before live action.

**Disagreement matrix.** Cases: old allow / new decline. old decline / new allow. old challenge / new allow. These are where business impact lies. Focus evaluation budget there. Same principle as model disagreement sampling.

**Policy-independent calibration monitoring.** If possible maintain a stream of labels not fully determined by current action. For fraud, perhaps manual review sample. For ads, randomized exploration. This gives unbiased sentinel calibration measurement. Extremely valuable.

**Random audit bucket.** Keep small representative sample with outcome ascertainment independent of score. This provides: population prevalence, calibration, drift. Without it, policy-induced censoring can make the system blind.

**Calibration and feedback loops.** Suppose overestimated risk causes more declines. Then fewer risky-looking transactions are observed. Future calibrator sees selected lower-risk population. Could become even more distorted. This is a feedback loop. Use exploration/audit data.

**Fast regional recalibration can overreact.** A region sees 50 fraud cases in one hour. Calibrator shifts massively. Then policy declines too much. Use: minimum sample, Bayesian shrinkage, bounded parameter movement. Continuous calibration also needs stability controls.

**Bounded calibration updates.** For calibrator parameter $\phi_t$: $\Vert\phi_{t+1}-\phi_t\Vert \le \epsilon$. Or require: action-rate movement < threshold unless emergency. This prevents noisy labels from destabilizing policy.

**Emergency base-rate shift.** Sometimes true regime changes abruptly: fraud attack, pandemic logistics disruption. Then slow adaptation is too conservative. Use external incident signal/manual override. Maybe increase challenge rate. Don't wait for delayed labels. Policy layer can react faster than calibrator.

**Manual overrides should expire.** Emergency threshold/rule gets: TTL. Otherwise temporary mitigation becomes permanent hidden policy. Version and audit. Same rule-governance principle as before.

**Calibration by product version/client.** Sometimes drift comes from UI change. Click propensity changes because button moved. Model score relation changes. Slice by: app version, surface. The calibration architecture should accommodate known structural cohorts.

**Calibration by model version.** Never combine probabilities from models with different score semantics under same calibrator unless validated. Calibrator is coupled to model version. A release bundle contains: (ModelVersion,CalibratorVersion). This is analogous to encoder/index compatibility.

**Calibration after quantization.** Quantization can change logits slightly. Usually ordering remains similar. Probability scale may shift. Evaluate and recalibrate actual production artifact. Do not reuse full-precision calibration blindly.

**Calibration after distillation.** Student may mimic rankings well but have different logit scale. Recalibrate student separately. Teacher calibrator is not transferable by assumption. This commonly appears in cost optimization.

**Calibration after ensemble changes.** Changing number of ensemble members alters probability distribution. Again: new artifact, new calibration qualification. Treat calibrator as dependent component.

**Regional deployment architecture.** A possible system: global base model, regional calibrators.

```text
Global Model
   |
Raw Score
   |
+--+---------+---------+
|            |         |
EU Cal      US Cal    APAC Cal
|            |         |
v            v         v
Regional Policy Engines
```

Useful when rank relationships transfer globally but base rates differ.

**When regional base models are better.** If feature-outcome relation differs substantially: global model + regional calibration may be insufficient. Then: regional adapters, regional heads, or separate models. Use calibration diagnostics to decide. If slope/nonlinear residual errors persist after recalibration: prediction model likely needs localization.

**Calibration decomposition as diagnostic.** Suppose after perfect calibrator: Brier score improves dramatically and policy cost recovers. Base model is fine. If even nonparametric calibration can't fix segment error: score lacks sufficient information. Need new features/model. This is a useful oracle-like test.

**Isotonic oracle test.** Fit flexible isotonic calibration on large held-out segment. If downstream decisions remain poor: ranking/discrimination is limiting. If decisions recover: probability scale was primary issue. This is analogous to oracle component replacement.

**Precision-recall curves are threshold metrics, not calibration.** PR curve tells discrimination trade-off. It does not tell whether: score 0.2 means 20%. Similarly ROC. Don't confuse these with probability reliability. This is a classic interview trap.

**Better AUC can produce worse business decisions.** Model A: AUC 0.90, well calibrated. Model B: AUC 0.94, badly overconfident. Using fixed probability threshold: B may create far more false positives. If B recalibrated, it may dominate. But until then: higher AUC does not imply better deployed policy. This directly answers the mock premise.

**Better calibration can improve decision without changing AUC at all.** Post-hoc monotonic mapping: AUC unchanged. Expected business cost can improve substantially. This is a clean example of why different ML metrics represent different system properties.

**Calibration and ranking systems.** For pure top-K ranking within one request, absolute calibration may matter less. But if score is used for: cross-request pacing, auctions, thresholding, resource allocation, calibration becomes crucial. Always ask how prediction is consumed.

**pCTR in ads.** Two ads: A: true pCTR 0.01. B: 0.02. If model predicts: 0.1 and 0.2, ranking correct. But eCPM: $\mathrm{bid}\times \mathrm{pCTR}$ is inflated 10×. If bids vary, allocation across advertisers can change incorrectly. Thus even ranking system may require calibration.

**Recommendation score may not need probability semantics.** If score is purely latent utility used only for ranking: don't force probability interpretation. Calibration is needed only if downstream interprets it probabilistically. This is another architectural judgment:

**calibrate what must be probabilistic; don't pretend every score is a probability.**

**Monitoring without mature labels.** Fast signals: score distribution, action rate, segment mix, feature drift. Slow signals: true calibration. Do not infer calibration solely from score drift. Use these as anomaly indicators until labels mature.

**Dual-speed monitoring.** Fast layer: minutes: feature health, score shift, policy volumes. Slow layer: days/weeks: mature calibration, Brier, cost. This is appropriate for delayed-outcome systems.

**Leading indicators.** If decline rate doubles immediately after calibrator update: something changed even before true fraud labels arrive. Could be intended. Compare policy simulation. Use action-volume guardrails. Operational metrics provide early warning.

**Segment dashboards.** For each meaningful slice: N, positives, mean prediction, actual rate, decision rate, cost. But avoid thousands of arbitrary slices causing false alerts. Define critical slices in advance. Use exploratory slicing for investigation.

**Automatic recalibration eligibility.** A recalibration job should only publish if: enough mature labels, calibration improves, no major discrimination regression, action-volume changes within allowed range, critical slice metrics pass. This can be automated.

**Why discrimination might change after calibrator.** A strictly monotonic global calibrator won't change ranking. Segment-aware mapping can. If downstream compares across segments: AUC globally may change. Monitor both calibration and discrimination after the full deployed transformation.

**Model and calibrator ownership.** Ideally one platform supports: model registry, calibrator registry, policy registry. Every decision trace logs all three. This makes incidents reproducible.

**Decision trace.** For each event log: raw_score model_version calibrated_probability calibrator_version segment policy_version threshold/cost inputs final_action eventual_outcome label_maturity This is essential. Without it, you cannot tell whether regression came from: model, calibration, policy.

**Incident: decline rate doubles, AUC unchanged.** Likely: calibrator shift or: threshold/policy. Check: mean calibrated probability, calibrator version, base-rate estimate. Don't retrain the model first.

**Incident: calibration worsens but ranking still good.** Post-hoc recalibration likely enough. Verify data pipeline and base-rate shift first. This is the straightforward case.

**Incident: calibration and AUC both degrade in one region.** Likely concept/feature drift. Regional recalibration alone won't solve. Inspect: feature distributions, missingness, new attack/product patterns. Retrain/model adaptation.

**Incident: calibration looks perfect globally but bad for new users.** Global aggregation hides subgroup. Add: new-user calibrator or: feature/model improvement. Use hierarchical shrinkage if sample sparse.

**Incident: calibration improves but business loss worsens.** Possible: cost matrix wrong, threshold wrong, intervention effect ignored, selective labels. Calibration is not the final objective. Revisit decision policy. This is very important.

**Incident: predicted rate matches observed rate but individual decisions poor.** A trivial constant predictor: $p=\pi$ can be calibrated globally. But has no discrimination. Calibration alone is insufficient. Need both: resolution/discrimination and: calibration.

**Calibration versus sharpness.** A useful probabilistic model should issue differentiated probabilities when evidence supports it. If all predictions are 0.05 and true prevalence 5%: perfectly calibrated globally, useless for ranking decisions. So we need: calibration + resolution. This is forecasting language worth knowing.

**Brier decomposition intuition.** Brier can conceptually decompose into: uncertainty, resolution, reliability. Good model: reliable/calibrated and: resolves different risk groups. You don't need to derive decomposition unless asked. But it explains why calibration alone isn't enough.

**Strong launch strategy.** For a new calibration stack:

1. fit on mature temporal holdout;
2. test global/slice calibration;
3. replay policy costs/volumes;
4. shadow production;
5. inspect disagreements;
6. canary bounded traffic;
7. ramp progressively;
8. monitor fast policy volumes;
9. later verify mature outcome calibration.

This is a complete production answer.

**Release gate.** A release might require $`\mathrm{ECE}_{\mathrm{critical}}< \epsilon`$ though preferably more robust metrics, $`\mathrm{Brier}_{\mathrm{new}}\le \mathrm{Brier}_{\mathrm{old}}`$, decision cost non-inferior, critical slice calibration confidence intervals acceptable, review/decline volumes within capacity. No single threshold is universal.

**Strong 5-minute answer.** A strong answer would sound like: “I would separate the predictive model, the calibration layer and the decision policy. AUC tells me whether the model orders risk correctly; it does not tell me whether a score of 0.2 means a 20% event rate. Because the probability is consumed directly by a high-stakes decision, I need probability calibration on production-like data and then a policy derived from the actual cost matrix rather than an arbitrary threshold.” Then: “If ranking is already strong, I would first try a simple post-hoc monotonic calibrator such as logistic/temperature scaling, and use isotonic or a richer mapping only if the calibration curve is genuinely nonlinear. Calibration is fitted on a held-out temporal cohort, evaluated with reliability diagrams, Brier/log loss, intercept/slope and—most importantly—around the probability region where decisions actually change.” Then: “Because calibration drifts differently by region, I would determine whether this is prior shift, covariate shift or true concept drift. A global model with hierarchically regularized regional calibrators works well when ranking transfers but base rates differ. Small segments should shrink toward global parameters rather than getting unstable independent calibrators. If both discrimination and calibration degrade in a region, that is evidence for model or feature adaptation rather than just recalibration.” Then: “Delayed and policy-selected labels are a major complication. I would evaluate only mature cohorts or use explicitly validated delay models, and I would not treat declined or otherwise censored examples as known negatives. A small randomized or independently reviewed audit stream is extremely valuable because it gives representative labels that are not completely selected by the current policy.”

Finally: “The calibrated probability remains separate from the action policy. If review capacity, fraud loss or intervention cost changes, I can update the policy without retraining the model. Every decision logs the raw score, calibrated probability, model/calibrator/policy versions and eventual mature outcome. This makes it possible to distinguish model drift, calibration drift and policy drift operationally. A model with higher AUC can absolutely produce worse decisions than a weaker but calibrated model; the correct production objective is expected decision utility under calibrated uncertainty.” What separates a senior answer A medium answer says: “Use temperature scaling or isotonic regression and monitor ECE.” A senior answer distinguishes ranking, probability estimation, and action selection; derives thresholds from expected cost; recognizes that calibration must be evaluated on representative mature labels rather than rebalanced training data; diagnoses prior, covariate and concept drift differently; uses hierarchical calibration for sparse regional slices; understands selective labels and intervention-induced censoring; keeps calibrator and policy independently versioned so each can update at an appropriate cadence; and evaluates the final system by expected business loss and operational capacity rather than by AUC or ECE alone.

### Expert check: Mock 15 (miscalibration drifting by segment)

**Two closed forms and one caution.** Under pure prior shift the correction is a constant added to the logit, as the sharpened paragraph above now states. In the laboratory, a model calibrated at a prevalence of 2% predicts 2.2% on data whose observed prevalence is 4.0%; adding $\log\frac{0.04}{0.96}-\log\frac{0.02}{0.98}$ to its logits gives 4.00%. Estimating the new prevalence needs no labels when the confusion matrix is known (ML Chapter 57, "Label shift by maximum likelihood"). Isotonic regression fitted on 600 points produces 17 distinct calibrated values; ties among them lower the test AUC from 0.8553 to 0.8520. The decision threshold derived from costs (the mock's $`C_{FP}/(C_{FP}+C_{FN})`$) is only as good as the calibration around it, which is why calibration is evaluated in the decision region and per segment with shrinkage (ML Chapter 11, "The bias of binned ECE, and what to use instead").

**Rubric: what fails the bar.** A candidate fails who reports only global ECE, refits a full model for a pure prior shift, fits isotonic calibrators on a few hundred positives per segment without shrinkage, or changes thresholds without logging the calibrator version. A candidate passes who separates model, calibrator and policy, uses the closed-form correction where it applies, calibrates per segment with hierarchical shrinkage, and evaluates by decision cost.

### Check calibration at the score the product actually uses

Two regions use the same model. Among cases scored 0.8, a mature audit finds that 72 of 80 outcomes are positive in region A and 8 of 20 are positive in region B. Assume the numbers describe all cases in this score bin for the audit period. A probability of 0.8 is calibrated at that score when roughly 80% of the cases receiving it turn out positive.

The pooled count is $72+8=80$ out of $80+20=100$, so the bin looks calibrated. In region A the observed rate is $`72/80=90\%`$, ten points above the forecast. In B it is $`8/20=40\%`$, forty points below. The pooled error cancels because the larger region overcontributes positives by $72-0.8(80)=8$, while the smaller region undercontributes by $8-0.8(20)=-8$.

Check the time window and outcome definitions before fitting anything. A regional shift in label delay may produce a temporary apparent miscalibration. If the differences persist on mature, independent data, test calibration by region and decide whether small groups need shrinkage toward a common calibration curve. Keep ranking evaluation separate. Replacing a score with a monotone within-region calibration map can preserve rankings within that region while changing the decisions made at a probability threshold.

```python
from fractions import Fraction

forecast = Fraction(4, 5)
assert Fraction(72 + 8, 80 + 20) == forecast
assert Fraction(72, 80) - forecast == Fraction(1, 10)
assert Fraction(8, 20) - forecast == Fraction(-2, 5)
```

## Mock 16 — “Design a Demand-Forecasting and Inventory-Placement System for Millions of Products Across a Global Fulfillment Network”

> **Interview prompt.** “Design a demand-forecasting and inventory-placement system for millions of products across a global fulfillment network. Demand is sparse, promotions create shocks, stockouts censor the labels, and bad forecasts create both lost sales and excess inventory.”

> **What this mock combines.** This mock combines hierarchical time-series forecasting, quantile/probabilistic predictions, intermittent demand, stockout censoring, promotion/price causal effects, cold-start products, reconciliation across product/region hierarchies, inventory optimization and the newsvendor trade-off, network placement, experimentation, and how to separate forecast quality from decision quality.

Assume the interviewer asks: “Design a system that forecasts demand for millions of products across many fulfillment regions and decides where to place inventory. Demand is sparse, promotions create shocks, stockouts censor observed sales, products are frequently launched and discontinued, and bad forecasts create both lost sales and excess inventory.” This question is not just forecasting. It is:

**forecasting + causal correction + uncertainty estimation + inventory optimization + network constraints**

The central principle is:

**the forecast estimates uncertain future demand; the optimizer decides inventory actions under asymmetric business costs.**

You should not train one model to directly output “put 347 units in FC-12” unless there is a very strong reason.

**Start by defining the decision.** The first question is not: “Which forecasting model should I use?” It is: “What decision will consume the forecast?” Examples: procurement quantity, regional inventory placement, replenishment, safety stock, transfer between fulfillment centers. The loss from forecast error is asymmetric. Underforecast: stockouts, lost revenue, slow delivery, customer dissatisfaction. Overforecast: holding cost, markdowns, obsolescence, working-capital cost. Therefore:

**forecast accuracy alone is not the final objective.**

**High-level architecture.**

```text
Transactions / Traffic / Inventory / Price / Promotions
                         |
                         v
                 Canonical Event Lake
                         |
        +----------------+----------------+
        |                                 |
        v                                 v
Point-in-Time Feature Store       Demand-Censoring Logic
        |                                 |
        +----------------+----------------+
                         |
                         v
                Forecasting Platform
      point / quantile / distribution forecasts
                         |
                         v
                 Forecast Reconciliation
          product x region x time hierarchy
                         |
                         v
                Inventory Optimizer
     purchase / placement / transfer / safety stock
                         |
                         v
                 Fulfillment Network
                         |
                         v
        Sales / stockouts / lead times / returns
                         |
                         +---------- feedback ------->
```

The forecasting and optimization layers should be independently versioned and evaluated.

**Define the forecast target carefully.** Observed sales are not always demand. Let: $D_t$ be latent customer demand. Let: $I_t$ be available inventory. Observed sales are roughly $S_t=\min(D_t,I_t)$ in a simplified system. If inventory reaches zero: $S_t=I_t$ even if $D_t\gg I_t$. So training naïvely on historical sales systematically underestimates demand for stockout periods. This is one of the most important points in the whole interview.

**Stockout censoring.** Suppose true demand: $D=100$. Inventory available: $I=40$. Observed sales: $S=40$. Training on S=40 teaches the model that demand was 40. Then next replenishment may again order too little. This creates a self-reinforcing loop:

```math
\mathrm{Underforecast} \rightarrow \mathrm{Stockout} \rightarrow \mathrm{CensoredSales} \rightarrow \mathrm{LowerTrainingLabel} \rightarrow \mathrm{Underforecast}
```

You must explicitly correct for this.

**Detect censoring periods.** For each product-location-time interval, store: inventory on hand, available-to-promise, stockout duration, lost-buy-box/availability state, page views/search demand if available. A label may be: fully observed, partially censored, fully censored. Do not mix them blindly.

**Demand reconstruction.** Potential signals during stockout: page views, add-to-cart attempts, search impressions, waitlist/backorder activity, substitute purchases, historical conversion rate. For example, if $\mathrm{Views}=1000$ and expected conversion absent stockout: $p=0.08$, latent demand estimate could be around: 80. But that itself is model-based. Track uncertainty.

**Survival/censoring-style treatment.** Another framing: sales during availability reveal demand arrivals until inventory runs out. After stockout, demand is right-censored. Likelihood-based models can account for $D_t\ge S_t$ rather than assuming: $D_t=S_t$. This is statistically cleaner than imputing a single exact lost-sales number.

**Demand should be probabilistic.** A point forecast: $\hat D=100$ is insufficient for inventory decisions. Compare: Product A: D tight distribution around 100 versus Product B: $D\in[20,300]$ with same mean. They should not receive identical safety stock. We want $P(D_{t:t+h}|X)$. At minimum: quantiles.

**Quantile forecasts.** Predict $q_{0.5}, q_{0.9}, q_{0.95}$. Train with pinball loss:

```math
L_\tau(y,\hat q) = \begin{cases} \tau(y-\hat q), & y\ge\hat q\\ (1-\tau)(\hat q-y), & y< \hat q. \end{cases}
```

Quantiles map naturally to service-level decisions.

**Distributional forecasting.** Alternatives: negative binomial, zero-inflated distributions, mixture models, deep probabilistic forecasting. For intermittent demand, ordinary Gaussian assumptions are often poor. The important interview point is not naming one model. It is modeling:

**uncertainty and skew**

because the downstream decision depends on tails.

**Newsvendor intuition.** For a simple single-period inventory problem: underage cost: $C_u$ and overage cost: $C_o$. Optimal order quantity satisfies: $`F_D(Q^*) = \frac{C_u}{C_u+C_o}`$. Therefore:

```math
Q^* = F_D^{-1} \left( \frac{C_u}{C_u+C_o} \right)
```

This is a very strong equation to use in the interview. It shows directly why: probabilistic forecast + asymmetric cost is better than point forecast.

**Example newsvendor calculation.** Suppose lost unit costs: $C_u=\mathrm{USD} 8$ and excess unit costs: $C_o=\mathrm{USD} 2$. Critical fractile: $\frac{8}{8+2}=0.8$. Order around: $q_{0.8}$ of demand distribution. If underage is very costly: use higher quantile. The business cost determines desired service level.

**Multi-period problem is harder.** Real inventory has: lead times, replenishment, transfers, storage constraints. So actual system is multi-period stochastic optimization. Forecast horizon depends on: supplier lead time, transfer time, planning cycle. If lead time is 30 days: a 2-day forecast is nearly irrelevant to procurement.

**Forecast horizons.** Different decisions need different horizons. Hours-days: local fulfillment placement, operational balancing. Weeks: replenishment. Months: procurement/manufacturing. Train/evaluate multiple horizons. Performance generally decreases with horizon. No single forecast should be assumed optimal everywhere.

**Hierarchical demand structure.** Demand exists across hierarchy: global, country, region, fulfillment center, category, brand, product, SKU. Forecasts should be coherent. For example Forecast(global) should approximately equal: $`\sum_r \mathrm{Forecast}(\mathrm{region}_r)`$. Independent models can violate this badly.

**Hierarchical reconciliation.** Approaches: bottom-up, top-down, middle-out, statistical reconciliation. Suppose SKU-level forecasts are noisy but category forecasts stable. Reconciliation adjusts forecasts so hierarchy sums consistently. This is especially useful with sparse long-tail SKUs.

**Global models versus one model per SKU.** Millions of products make one model/SKU impractical and statistically weak. A global model shares information across products. Features: product category, brand, price, region, calendar, history. Model learns cross-series patterns. This is usually superior for long-tail/cold-start data.

**Product embeddings.** Represent product: $z_i$ from: title, category, brand, image, attributes. This lets new products borrow demand patterns from similar products. Very important for cold start.

**Cold-start product.** No sales history. Use: content similarity, brand/category priors, launch type, price, marketing plan. Forecast uncertainty should be wider. Do not fabricate precise demand from almost no evidence. This wider uncertainty naturally creates different inventory policy.

**Hierarchical priors for cold start.** Example:

```math
\mathrm{Demand}_{\mathrm{newSKU}} \sim \mathrm{Prior}(\mathrm{category},\mathrm{brand},\mathrm{region})
```

As observations arrive: posterior becomes SKU-specific. Conceptually Bayesian. A practical neural model can learn equivalent shrinkage behavior.

**Sparse/intermittent demand.** Many SKUs sell: 0,0,0,1,0,0,2,... Ordinary MSE forecasting often performs poorly. Need model: whether demand occurs, then quantity conditional on occurrence. For example $P(D>0|x)$ and $P(D|D>0,x)$. This is a hurdle model.

**Zero-inflated distributions.** Could model: $P(D=0)=\pi$ plus count distribution otherwise. Negative binomial often handles overdispersion better than Poisson. Again, focus on matching demand characteristics.

**Croston-style methods.** For highly intermittent classical demand: estimate: inter-arrival time and: nonzero size separately. Mention as baseline if interviewer asks. But at Amazon-scale, global learned models with covariates can outperform classical per-series methods. Still benchmark against simple baselines.

**Promotions.** Promotions create large demand shocks. Features: discount size, promotion channel, placement, start/end dates, marketing spend. But promotions are not random. Products likely to sell may be selected for promotion. So historical association: $\mathrm{Promotion} \rightarrow \mathrm{Sales}$ is confounded. This matters if you need counterfactual forecast under a new promotion plan.

**Forecasting conditional on known promotion.** If future promotion is already fixed and you only need $P(D|\text{promo}=1,X)$, supervised prediction may be acceptable. But if deciding: whether to run the promotion, you need causal effect: D(1)-D(0). Do not confuse prediction with intervention.

**Price effects.** Demand depends on price. If price changes endogenously: historical correlation can be misleading. High-demand products may have higher prices. For counterfactual pricing: need elasticity/causal model. For forecasting under already-decided future price: price can simply be an input. This is a key distinction.

**Promotion leakage.** Do not include realized future promotion outcome: clicks, sales, actual campaign traffic when forecasting before promotion. Only features known at prediction time. Point-in-time correctness is essential.

**Known-future covariates.** Legitimate future-known inputs: calendar, holidays, scheduled promotion, planned price, known product launch. Unknown future features: realized weather unless using forecast available then, future traffic, future competitor price. Store forecast/version available at decision time.

**Weather.** Weather affects: umbrellas, seasonal clothing, delivery demand. Use weather forecast that was available at prediction time. Training on realized future weather creates leakage. This is a classic point-in-time issue.

**Holidays and events.** Features: Black Friday, Prime-like event, Christmas, sports events. These create nonstationary demand. Use event-specific models or embeddings. Rare events have little direct training data. Transfer across years/products.

**Event-relative time.** Useful: days until promotion, days since launch, days before holiday. This helps model shape of ramp. Demand may spike before and after event asymmetrically.

**Product lifecycle.** New launch: growth. Mature: stable. End-of-life: decline. Model lifecycle stage. An SKU's recent low demand may mean: temporary dip or: terminal decline. Product metadata helps.

**Substitution.** Stockout of product A may increase product B demand. Demand is not independent by SKU. This matters especially within: same category, compatible substitutes. A naïve model may misinterpret substitute spike as intrinsic growth.

**Complementarity.** Demand for accessories depends on base product. Example: console sales drive game/controller demand. Use: product graph, cross-series features. At scale, category/product graph can improve forecast.

**Cannibalization.** Promotion for one SKU can reduce sibling sales. So total category demand may stay similar while allocation across SKUs changes. Hierarchical/category forecasting helps distinguish: category expansion from: within-category substitution.

**Demand decomposition.** One possible factorization:

```math
D_{\mathrm{sku},r,t} = D_{\mathrm{category},r,t} \times \mathrm{Share}_{\mathrm{sku}|\mathrm{category},r,t}
```

Forecast category total. Then SKU share. This can improve sparse SKU forecasts. But direct global models can also learn both. Use if decomposition reflects business structure.

**Traffic funnel.** For e-commerce:

```math
\mathrm{Demand} \approx \mathrm{Traffic} \times P(\mathrm{view}) \times P(\mathrm{purchase}|\mathrm{view})
```

Forecasting components can improve interpretability. Traffic shocks and conversion shocks are different. A monolithic demand series hides cause.

**Availability affects conversion.** When delivery becomes slow: conversion falls. Thus demand signal depends on fulfillment state. The system can enter feedback loop: poor placement → slow delivery → lower purchases → model predicts lower demand → even less inventory. Need distinguish latent demand from demand suppressed by poor service. This is another censoring-like effect.

**Lost-sales estimation.** Observed demand may be suppressed by: stockout, bad delivery promise, missing buy box. Potential counterfactual demand estimator uses: traffic, historical conversion, similar regions. This is difficult and uncertain. Track imputed labels separately.

**Label quality hierarchy.** Demand labels could be: fully observed sales during availability, partially censored, imputed lost sales. Training weight: $w_{\mathrm{observed}}>w_{\mathrm{imputed}}$ where appropriate. Do not hide label uncertainty.

**Forecast granularity.** Could forecast: hourly, daily, weekly. Fine resolution helps operational placement but increases noise. Often use hierarchical temporal model: daily base then intraday allocation. Different decisions require different temporal granularity.

**Temporal reconciliation.** Daily forecasts should sum to weekly forecast. Hourly to daily. Hierarchical reconciliation applies across both: space/product and: time. This can materially improve consistency.

**Features.** Typical: lagged demand, rolling averages, seasonality, price, promotion, inventory state, traffic, search volume, delivery promise, holiday/event, product lifecycle, category/brand, weather, regional macro trends. But remember: only point-in-time available features.

**Search/query signals as leading indicator.** Before sales spike, search volume may increase. Use: query impressions, product views, wishlists. These can act as leading demand indicators. But they are themselves policy-influenced. More recommendation exposure increases views. So normalize where possible.

**Policy-selected demand signals.** If product is ranked higher: it gets more traffic. Raw page views are not purely exogenous demand. This is another feedback loop. Training should distinguish: organic intent signals from: exposure-created signals. Use impressions/exposure features explicitly.

**Returns.** Sales are not always retained demand. High return-rate products create inventory cycling. Forecast: gross sales and: net retained demand/returns. Returns can replenish inventory depending timing/condition. Operational inventory model needs return flow.

**Returns are delayed.** Return labels arrive later. Use mature historical rates to forecast returns. Don't subtract future unknown returns as if immediate. Need separate flow forecast.

**Supply uncertainty.** Demand is only one side. Supplier lead time may vary. Let: L be lead time distribution. Inventory decision depends on demand over random lead time: $D_{t:t+L}$. Lead-time uncertainty increases safety stock. Forecast it too.

**Lead-time model.** Predict: supplier manufacturing delay, shipping delay, customs. Use distribution, not point estimate. Then inventory optimizer combines: demand uncertainty and: supply uncertainty. This is more realistic than fixed lead times.

**Safety stock intuition.** Classical approximation:

```math
\mathrm{SafetyStock} \propto z_\alpha \sigma_{\mathrm{demand}~\mathrm{during}~\mathrm{leadtime}}
```

Higher variability or longer lead time requires more buffer. Precise formula depends assumptions. Use this conceptually.

**Multi-echelon inventory.** Global network may have: supplier, central FC, regional FC, delivery station. Inventory at upstream node can serve multiple regions. Putting everything downstream reduces latency but fragments inventory. Optimization must balance: pooling versus: proximity. This is a major systems trade-off.

**Risk pooling.** Central inventory aggregates uncertainty. If regional demands independent-ish: variance of aggregate grows slower than sum of individual safety stocks. Thus central pooling reduces required buffer. But increases delivery time. Inventory placement trades: risk pooling against: latency.

**Placement optimization.** Decision variables: $x_{i,r}$ units of SKU i placed in region r. Objective may include: expected lost sales, holding cost, transfer cost, delivery latency, capacity. Conceptually:

```math
\min_x E[ C_{\mathrm{stockout}} + C_{\mathrm{holding}} + C_{\mathrm{transfer}} + C_{\mathrm{delivery}} ]
```

Subject to: inventory conservation, FC capacities, supplier constraints.

**Constraints.** For SKU i: $`\sum_r x_{i,r}\le \mathrm{Supply}_i`$. For warehouse r:

```math
\sum_i \mathrm{volume}_i x_{i,r}\le \mathrm{Capacity}_r
```

Potential: hazmat, temperature control, seller restrictions. ML should not be expected to learn these feasibility constraints implicitly. Use optimizer.

**Forecast then optimize.** Model outputs: $P(D_{i,r,t})$. Solver outputs: $`x^*`$. This separation lets us update: business costs, warehouse capacity, service-level constraints without retraining demand model. Strong senior design.

**Optimization under scenarios.** Sample demand scenarios: $D^{(1)},\ldots,D^{(K)}$. Optimize expected or risk-sensitive cost across scenarios. This allows nonlinear network constraints. Monte Carlo scenarios are practical with probabilistic forecast.

**CVaR inventory optimization.** If extreme stockouts are costly: minimize: expected cost plus: tail risk.

```math
\mathrm{Objective} = E[C] + \lambda \mathrm{CVaR}_\alpha(C)
```

This is useful for critical products. Not every SKU needs same risk tolerance.

**Service-level differentiation.** High-margin/essential item: higher service level. Low-margin bulky slow-mover: lower. Critical fractile differs by SKU. Use business economics. A universal “95% in stock” target may be inefficient.

**Storage cost heterogeneity.** Large appliance occupies much more warehouse volume than phone case. Holding cost should include: capital, space, obsolescence. Optimization operates on actual resource use. Not merely units.

**Perishable products.** Expiration creates additional overage cost. Forecast horizon and placement tighter. FIFO/expiry constraints. Potential spoilage model. The same framework extends but costs change.

**Fashion/obsolescence.** End-of-season inventory may be nearly worthless. Overforecast cost high. Optimal quantile lowers. This demonstrates why decision cost changes forecast usage.

**Critical replacement parts.** Stockout extremely costly. Even sparse demand may justify high safety stock. Expected demand may be tiny, but tail/service-level constraint dominates. Average forecast alone would be misleading.

**Forecast metrics.** Point forecast: MAE, RMSE, WAPE. Probabilistic: pinball loss, CRPS, coverage. But don't stop there. Also evaluate: inventory cost using forecast in optimizer. Forecast metric and decision quality can diverge.

**WAPE caveat.** $\mathrm{WAPE}= \frac{\sum|y-\hat y|} {\sum y}$. Useful aggregate. But large-volume SKUs dominate. Long-tail performance can disappear. Report by: volume decile, category, region.

**MAPE problem.** $\mathrm{MAPE} = \frac{|y-\hat y|}{y}$ fails when: $y=0$ and explodes for tiny demand. Poor choice for intermittent demand. This is a common interview point.

**Quantile coverage.** If predicting q90: we expect approximately $P(D\le q_{0.9})\approx0.9$. Evaluate globally and by slice. If q90 only covers 70%: inventory planner will systematically understock. Distributional calibration matters.

**Sharpness.** A forecast can achieve 90% coverage with extremely wide interval. Need both: calibration and: sharpness. Narrow uncertainty bounds with correct coverage are better. Same probabilistic-forecasting principle as before.

**Decision-focused metric.** Replay optimizer using historical forecasts. Compare: lost sales, inventory holding, delivery speed, markdown. Potential: CostPerUnitDemand. A slightly worse MAE model might yield better inventory decisions because its tails are calibrated.

**Forecast value added.** Compare against simple baseline: last week, seasonal average, category forecast. Measure incremental business value. Complex deep model must beat strong baselines. At millions of SKUs, maintenance cost matters.

**Forecast bias.** Overforecast: Bias>0. Underforecast: Bias<0. Systematic bias often matters more operationally than symmetric error. Track by: SKU class, region, horizon. Calibration correction may be enough.

**Regional bias.** Suppose EU underforecasted 15%. Could be: tax/price feature bug, regional holiday missing, calibration drift. Do not immediately train separate EU model. Diagnose feature/data first.

**Forecast reconciliation as regularizer.** SKU forecasts noisy. Category forecast stable. Reconciliation can reduce extreme noise while preserving hierarchy. This is especially useful in sparse data. Think of it as structured shrinkage.

**Inventory state in training.** If product frequently stocked out: historical sales are heavily censored. Need explicit availability features. Potentially exclude severely censored periods from ordinary supervised loss. Use specialized lost-demand estimator.

**Do not use current inventory as pure demand predictor naïvely.** Inventory correlates with sales because: high inventory allows more sales. Model might learn: high inventory → high demand. This is reverse causality. Use inventory primarily for censoring/context, not as an unconstrained proxy for latent demand without care. Very important.

**Forecasting versus replenishment feedback.** Order more inventory. Availability improves. Sales rise. Model sees more sales. Forecast increases. This may be genuine revealed demand—or a feedback artifact. Need latent-demand framing.

**Promotion feedback.** Forecast predicts high demand. Business chooses promotion. Promotion raises demand. Observed outcome validates forecast partly because forecast caused intervention. If future promotion decisions use same forecast, causality becomes entangled. Log treatment policy.

**Scenario forecasts.** Better to forecast conditional scenarios: D(price,promo,availability). Then business optimizer can compare planned interventions. But causal validity is needed if choosing among interventions. This becomes causal forecasting.

**Demand elasticity.** Model: $Q=f(\mathrm{price},X)$. For pricing decisions, estimate $\frac{\partial Q}{\partial \mathrm{price}}$ causally. Historical observational regression can be biased. Use experiments/instruments where possible. This bridges forecasting and pricing.

**New-product launch.** No historical sales. Signals: preorders, search interest, similar product launch curves, brand strength, marketing campaign. Use analog retrieval: find similar prior launches. This is a practical cold-start strategy.

**Launch uncertainty.** Early launch data can be highly volatile. Don't overreact to first hour. Use hierarchical prior + Bayesian update. Posterior uncertainty shrinks as observations accumulate. This prevents massive placement oscillations.

**Real-time demand updates.** Some demand shocks emerge quickly. Architecture can have: daily baseline forecast plus: intraday correction.

```math
\mathrm{Forecast}_{t} = \mathrm{Baseline} + \mathrm{NowcastCorrection}_t
```

This is more stable than fully retraining global model every few minutes.

**Nowcasting signals.** Recent: traffic, sales velocity, search volume. But use robust smoothing. A bot spike should not relocate inventory nationally. Data-quality filters matter.

**Shock detector.** Detect deviations:

```math
z_t= \frac{\mathrm{Observed}-\text{Expected}} {\sigma}
```

If large: activate shock model/manual review. Examples: viral event, weather emergency, celebrity mention. This is preferable to making all forecasts hyperreactive.

**Shock persistence.** One-hour spike may disappear. Use: decay, hysteresis. Do not immediately move physical inventory for ephemeral demand. Physical transfers have inertia. Fast demand state should not imply equally fast physical action. This is another timescale separation.

**Inventory decision timescales.** Seconds-minutes: online availability/ranking. Hours: local transfer planning. Days: regional repositioning. Weeks: procurement. Forecasting can update faster than action feasibility. Keep decision cadence aligned with physical system.

**Transfer costs.** Moving units between FCs costs money/time. Optimizer should avoid thrashing: A→B today, B→A tomorrow. Add: movement cost, hysteresis. This stabilizes placement.

**Existing in-transit inventory.** State includes: on-hand, reserved, inbound, outbound, in-transit. Do not optimize only current shelf quantity. Inventory is a pipeline.

**Available-to-promise versus physical inventory.** Recall earlier distinction. Physical inventory: exists. ATP: available after reservations/commitments. Demand decisions should use ATP. Otherwise forecast/placement can double-count committed stock.

**Reservation uncertainty.** Some reserved orders cancel. Could model release probability. But customer promise system may conservatively treat reservations as committed. Inventory optimization and checkout semantics must align.

**Multi-item baskets.** Products interact through fulfillment. Placing complementary items together can reduce split shipments. Optimizer may include co-purchase graph. This goes beyond SKU-independent demand. Potential objective: minimize split shipments while maintaining availability.

**Warehouse capacity coupling.** Even if every SKU has optimal individual stock: sum may exceed FC capacity. Thus independent newsvendor decisions are insufficient. Need network-wide constrained optimization. This is exactly why prediction and solver layers separate.

**Computational scale.** Suppose: 10M SKUs × 100 regions = 1B SKU-region series. Cannot run a heavy optimizer over all variables naïvely every hour. Need decomposition.

**Hierarchical optimization.** Possible: global procurement first, regional allocation second, FC placement third. Use aggregation and decomposition. High-value SKUs get detailed optimization. Long tail gets heuristic allocation. Adaptive computational fidelity is important.

**Candidate region pruning.** A product need not be considered for every FC. Use feasible candidate regions based on: demand, shipping reach, storage capability. This sparsifies optimization graph. Same retrieval-before-ranking principle appears again.

**Lagrangian decomposition.** Capacity constraints can be represented by shadow prices. Each SKU solves local placement with: warehouse capacity price: $\lambda_r$. Coordinator updates $\lambda_r$. Useful conceptual tool for massive optimization. You need not derive full algorithm unless interviewer pushes.

**Shadow price interpretation.** If FC nearly full: $\lambda_r$ high. Only high-value inventory should occupy additional space. This creates economically interpretable allocation. Same concept as resource-aware model routing.

**Forecast-serving architecture.** Forecasts can be precomputed batch/nearline. Store: SKU, location, horizon, quantiles, model version, data cutoff. Inventory optimizer reads versioned snapshot. No need to score millions of forecasts synchronously on checkout path.

**Freshness SLO.** Forecast age differs by horizon. Intraday SKU forecast: maybe minutes/hour. Long-term procurement: daily. Demand pipeline should expose: ForecastAge. Stale forecast can trigger fallback.

**Fallback forecasts.** If model pipeline down: seasonal baseline, last-week profile, category prior. Optimization should continue. Do not stop replenishment because neural forecast unavailable. Forecast model is important but should degrade gracefully.

**Model release.** New forecast model: backtest on rolling historical windows. Then: shadow forecast. Run optimizer simulation. Canary on limited categories/regions if action risk manageable. Compare business outcomes over sufficient horizon. Because physical inventory effects are delayed and persistent.

**Backtesting.** Use rolling origin: train up to t, forecast future, move forward. Not random train/test split. Time-series leakage is otherwise severe. This is mandatory.

**Promotion/event backtesting.** Ensure test includes: holidays, launches, stockouts. Average quiet-week performance is insufficient. Use stratified event slices. The hard periods matter most economically.

**Forecast model drift.** Monitor: residual bias, quantile coverage, feature shift. If only bias shifts: recalibration may suffice. If ranking/covariate relationship changes: retrain. Same diagnostic principle as probability calibration.

**Data incident: inventory feed lag.** Model thinks inventory available when it is not. Observed sales/dropouts distorted. Forecasting labels become wrong. Need quarantine affected intervals. Do not retrain on them. Data quality is part of forecasting system.

**Data incident: promotion metadata missing.** Model sees unexplained demand spike. May learn false trend. Detect mismatch: sales spike + no promotion flag. Use marketing system reconciliation. Cross-system consistency checks matter.

**Data incident: duplicate orders.** Sales counts double. Forecast updates high. Procurement overreacts. Dedup by transaction/order ID. Again, event integrity precedes ML.

**Distribution shift from new fulfillment policy.** Faster shipping increases conversion. Demand model trained under slower promises underestimates. Need include delivery promise as feature or retrain. Operational policy changes alter demand distribution.

**Forecast and ranking interaction.** If ranking starts promoting product more: demand increases. Inventory forecast should account for planned exposure policy if material. Otherwise ranking and supply planning fight each other. This is a closed-loop system.

**Exposure-aware demand forecasting.** Potential feature: planned impression share. Or separate: latent demand from: policy-driven demand. For major recommendation campaigns, scenario forecasting is appropriate. This gets very sophisticated, but mentioning the interaction shows senior judgment.

**Experimentation is difficult.** Changing inventory placement affects shared stock and fulfillment network. User-level A/B may be invalid. Potential: regional experiments, FC clusters, switchbacks with long carryover. Inventory decisions persist, so washout can be long. This is a key causal-evaluation issue.

**Simulator/digital twin.** Use fulfillment simulation to test: forecast model, placement policy before real rollout. Inputs: historical demand scenarios, network capacities, lead times. Measure: stockouts, cost, delivery. Simulation isn't final proof, but very valuable.

**Replay with historical demand.** Run optimizer using historical forecasts. But be careful: historical observed demand was affected by historical stockouts. Use corrected demand scenarios where possible. Otherwise policies that prevented stockout may look artificially unnecessary.

**Decision-focused training.** Advanced option: train forecast to minimize downstream inventory loss rather than pure forecast loss. Could weight errors by business cost. But this can reduce interpretability and transfer. A strong default remains: calibrated probabilistic forecast - explicit optimizer. Decision-focused training is an extension, not starting point.

**Why not directly predict inventory quantity?** Because the optimal quantity changes if: holding cost, warehouse capacity, lead time, service-level policy changes. Direct policy entangles business rules with demand model. Separating demand forecast makes system reusable and auditable.

**Why not optimize MAE only?** Inventory costs are asymmetric. Underforecasting 100 units of a hot product may cost much more than overforecasting 100 slow-moving units. Use probabilistic metrics and business replay.

**Why not use yesterday's sales?** Fails for: seasonality, promotions, stockouts, new launches, regional changes. Still keep naive baseline. If complex model cannot beat it reliably, something is wrong.

**Why not forecast every SKU independently?** Sparse data and cold start. Global shared models learn cross-product structure. Independent models also create huge operational burden.

**Why not only forecast category demand?** Category forecast is more stable but cannot decide SKU placement. Use hierarchy: stable aggregate plus: SKU allocation/share. Reconcile.

**Why not ignore stockout periods?** If stockouts are rare, maybe simple exclusion works. If common, excluding them creates selected dataset: only periods when inventory sufficient. You lose exactly high-demand periods. Need censoring correction.

**Why not impute lost sales exactly?** Because latent demand is uncertain. A point imputation can create false confidence. Better: soft/probabilistic label or censored likelihood. Track imputation provenance.

**Why not keep huge safety stock everywhere?** Because: working capital, storage, obsolescence, fragmentation. The whole point of probabilistic optimization is allocating uncertainty economically.

**Why not centralize all inventory?** Risk pooling improves. But delivery latency worsens. Network design trades: pooling against: proximity. There is no single optimum independent of delivery promise.

**Observability.** Forecast metrics: bias, WAPE/MAE, pinball loss, coverage. Operational: stockout rate, days of supply, inventory turns, markdown, split shipments, delivery speed. System: forecast age, feature lag, optimizer solve time, infeasible solutions. Slice by: category, region, volume decile, product lifecycle.

**Forecast calibration dashboard.** For q90: expected coverage: 90%. Track by: category, horizon, region. If winter clothing q90 coverage falls to 65%: inventory policy will underprotect that segment. This is a concrete actionable metric.

**Inventory turns.** Roughly:

```math
\mathrm{InventoryTurns} = \frac{\mathrm{AnnualizedCOGS}} {\mathrm{AverageInventory}}
```

Higher is generally more capital efficient. But maximizing turns alone can cause stockouts. Need balance with service level.

**Lost-sales estimate.** Hard to observe directly. Use: stockout traffic, substitution, waitlist. Report uncertainty. Do not pretend lost sales is exact. This is important in business evaluation.

**Forecast value by SKU class.** A 1% improvement on high-volume SKU can be more valuable than 20% on tiny SKU. Prioritize modeling effort using economic value. Yet critical long-tail items may have high stockout cost. Use value-weighted and coverage metrics.

**Example full design.** Assume: 10M SKUs, 20 regional planning zones, daily forecast, 90-day horizon. Architecture: global probabilistic sequence model, product/content embeddings, regional/calendar/promotion features, censoring-aware demand labels, quantile outputs q10/q50/q90/q95. Reconcile: SKU→category→region→global. Then stochastic optimizer uses: demand scenarios, supplier lead-time distributions, holding/stockout costs, FC capacities. Outputs: procurement, regional placement, transfer recommendations. Real-time availability remains separate and authoritative. This is a coherent end-to-end answer.

**Example failure: model underpredicts promoted products.** Investigate: promotion metadata available? promotion intensity encoded? historical promotions selected non-randomly? If future promo fixed: improve conditional model. If system deciding promo: need causal treatment model. Do not solve causal intervention with observational forecast alone.

**Example failure: high forecast accuracy but frequent stockouts.** Possibilities: tails undercalibrated, optimizer using median instead of appropriate quantile, lead-time uncertainty ignored, inventory execution failed. Don't retrain forecast first. Trace: forecast → optimizer → replenishment → execution.

**Example failure: q90 calibrated but excess inventory too high.** Maybe underage/overage cost ratio changed. Decision policy too conservative. Forecast may be fine. Adjust optimizer/service level. This is prediction versus decision separation.

**Example failure: observed demand falls after stockout.** Expected. Don't interpret as true demand decline. Use latent demand estimator. This is a classic feedback-loop trap.

**Example failure: new product wildly overstocked.** Cold-start prior too optimistic. Need: wider uncertainty, hierarchical prior, smaller initial allocation, fast Bayesian update. Use staged inventory commitment instead of large one-shot purchase where possible.

**Example failure: regional forecasts sum to more than global.** Reconciliation issue. Independent models inconsistent. Use hierarchical reconciliation. This matters for constrained procurement.

**Example failure: transfers oscillate between FCs.** Optimizer overreacts to noisy forecasts. Add: transfer cost, hysteresis, minimum holding period. Physical systems need damping.

**Example failure: inventory placement improves forecast metrics but worsens customer experience.** Maybe optimizing central inventory pooling increases shipping distance. Add: delivery-time cost/service constraint. Inventory optimization objective was incomplete. Again, objective design matters.

**Strong 5-minute answer.** A strong answer would sound like: “I would separate latent demand estimation from inventory optimization. Historical sales are not a clean demand label because stockouts censor them: observed sales are roughly min(demand, available inventory). So the data model must identify availability windows and either use censoring-aware likelihoods or probabilistic lost-demand estimates from traffic, historical conversion and substitution behavior.” Then: “I would forecast a distribution rather than a point estimate. At minimum I want calibrated quantiles by SKU, region and horizon because the inventory decision depends on asymmetric overage and underage costs. In the single-period newsvendor case the optimal quantity is the demand quantile at Cu/(Cu+Co), which directly connects forecast uncertainty to business economics.” Then: “At Amazon scale I would use a global model that shares information across products and regions rather than one model per SKU. Product content, category, brand, price, promotions, lifecycle, calendar and regional features help sparse and cold-start items. I would explicitly handle intermittent demand and reconcile forecasts across SKU/category/region and temporal hierarchies so the planning system receives coherent totals.” Then: “The optimizer consumes demand scenarios together with supplier lead-time uncertainty, current ATP, in-transit inventory, warehouse capacities, holding costs, transfer costs and delivery-service requirements. It solves procurement and placement under hard constraints. I would not ask the forecast model to learn warehouse feasibility or business cost implicitly.” Finally: “Evaluation has two layers. First I measure probabilistic forecast quality—bias, pinball loss and quantile coverage—using rolling temporal backtests. Then I replay the actual inventory optimizer and measure stockouts, lost sales, holding cost, inventory turns and delivery. A model with slightly worse MAE but better calibrated tails can produce substantially better inventory decisions. The system should therefore be optimized for downstream decision value, not forecasting accuracy alone.”

**What separates a senior answer.** A medium answer says: “Use a time-series model with promotions and seasonality, then add safety stock.” A senior answer recognizes observed sales as censored demand; models uncertainty and quantiles rather than only a point forecast; derives inventory levels from asymmetric overage/underage economics; shares statistical strength across sparse SKUs with global/hierarchical models; separates predictive features known at forecast time from post-treatment leakage; distinguishes forecasting under a known promotion from estimating a promotion’s causal effect; reconciles SKU/region/time hierarchies; combines demand and lead-time uncertainty in a constrained network optimizer; and evaluates the full decision policy rather than stopping at MAE.

### Expert check: Mock 16 (demand forecasting and inventory)

**Censored sales and pooled risk, in numbers.** The mock's stockout loop is quantitative. With true daily demand of 10 units and inventory between 6 and 13, stockouts occur on 59% of days and mean sales are 8.15. A model trained on sales underestimates demand by almost 20% and then orders too little. A censored-Poisson likelihood, which treats a stockout day as "demand at least the inventory", recovers 9.98 (Chapter 84, "Censoring by stockouts"). The placement side has its own closed form. Pooling independent demand from $k$ regions into one stock point reduces the safety stock for the same service level by a factor $1/\sqrt{k}$: half for four regions, a quarter for sixteen (Chapter 84, "Risk pooling and what a service level means"). This is the reason network placement is optimized jointly rather than per region. The mock's newsvendor critical fractile (0.8 for an 8:2 cost ratio) chooses the quantile at each stock point.

**Rubric: what fails the bar.** A candidate fails who trains on sales as demand, forecasts a point value for an inventory decision, evaluates intermittent demand with MAPE, or optimizes each region independently. A candidate passes who corrects censoring, forecasts quantiles with checked coverage, separates forecasting from optimization, and quantifies pooling and service levels.

## Mock 17 — “Six Months After Launch, Cost Has Doubled and Nobody Knows Which Components Matter: Control ML Technical Debt”

> **Interview prompt.** Your ML system is accurate and fast at launch, but six months later inference cost has doubled, feature dependencies have exploded, retraining takes three times longer, and nobody knows which components are still useful. Redesign the platform to control ML technical debt.

> **What this mock combines.** This mock asks you to reason about feature and model lineage, dependency graphs, shadow features, ablation, ownership, model/feature contracts, deprecation, reproducibility, training-serving skew, cost attribution, migration strategy, and how to keep a large ML platform evolvable rather than turning it into an unmaintainable web of hidden dependencies.

**Data → Features → Training → Models → Serving → Decisions → NewData**

and technical debt emerges when this graph is neither explicit nor measurable. The core principle is:

**Every ML dependency should be versioned, owned, observable, and removable.**

**Start by measuring where the complexity came from.** I would not begin with a rewrite. First reconstruct the system dependency graph and cost graph. Suppose launch configuration had: 80 features and now: 740. Training originally consumed: 20TB and now: 150TB. Inference feature hydration grew from 3 remote reads/request to 25. Model latency itself may only have increased 10%, while feature infrastructure accounts for most of the doubled cost. The first question is therefore:

**What does each component cost, and what product value does it contribute?**

**Build explicit lineage.** For every production model version I want to answer: Which training data created it? Which feature definitions? Which code? Which labels? Which upstream datasets? Which embedding/index versions? Which runtime? Which deployment configuration? Conceptually:

```math
\mathrm{ModelVersion} \rightarrow \mathrm{TrainingManifest} \rightarrow \mathrm{FeatureVersions} \rightarrow \mathrm{DatasetVersions} \rightarrow \mathrm{SourceEvents}
```

This must be machine-readable rather than maintained in documentation. Without lineage, debugging and deletion are both guesswork.

**Treat the release as a bundle.** A production model is rarely just: $\theta$. It may actually be:

```math
R= ( \mathrm{Model}, \mathrm{Features}, \mathrm{Calibration}, \mathrm{Index}, \mathrm{Runtime}, \mathrm{Policy}, \mathrm{Prompt}, \mathrm{ServingConfig} )
```

For a recommender:

```math
R= ( \mathrm{retriever}, \mathrm{itemEncoder}, \mathrm{ANNIndex}, \mathrm{preRanker}, \mathrm{ranker}, \mathrm{slatePolicy}, \mathrm{features} )
```

For an LLM service:

```math
R= ( \mathrm{checkpoint}, \mathrm{quantization}, \mathrm{runtime}, \mathrm{prompt}, \mathrm{router}, \mathrm{tools}, \mathrm{safety} )
```

Reproducibility requires versioning the complete compatible bundle.

**Build a dependency graph, not merely a model registry.** A registry that says: “model-v53” is not sufficient. We need:

```text
model-v53
   |
   +--> feature:user_30d_click_rate:v8
   |       |
   |       +--> event:impression:v12
   |       +--> event:click:v9
   |
   +--> feature:item_embedding:v17
   |       |
   |       +--> encoder:v17
   |
   +--> ANN-index:v17.4
   |
   +--> calibrator:v6
```

Then when an event schema changes, the platform can identify all downstream consumers. This is impact analysis.

**Feature contracts.** A feature should have an explicit contract. Conceptually:

```math
F= ( \mathrm{name}, \mathrm{type}, \mathrm{entity}, \mathrm{eventTime}, \mathrm{freshness}, \mathrm{default}, \mathrm{owner}, \mathrm{privacyClass}, \mathrm{version} )
```

A feature such as: user_purchase_rate_30d must specify exactly: which events count, window semantics, event-time versus ingestion-time, how missing values behave, whether refunds are included, point-in-time reconstruction semantics. Otherwise “same feature” can mean different things offline and online.

**Feature semantics are more important than feature names.** Consider: item_ctr_7d. Possible implementations: raw clicks / impressions, position-adjusted clicks / impressions, unique-user clicks, bot-filtered clicks, exponentially weighted seven-day CTR. These are different features. A feature registry should version semantic changes, not silently reuse the same name. If semantics change: $v_1\neq v_2$. 

**Offline-online parity.** One common technical-debt pattern is separate code for: training feature calculation and: serving feature calculation. They drift. Then $X_{\mathrm{train}}\neq X_{\mathrm{serve}}$. The model learns one distribution and sees another. Where possible, define feature transformation once and compile/materialize it for: batch PIT generation and: online serving. However, “same code” alone isn't enough. Temporal semantics must also match.

**Point-in-time correctness.** Suppose an impression occurs at: 10:00. Feature: 30-day purchase rate. Training must reconstruct what was knowable at: 10:00. Not current value generated later. Formally: $\mathrm{featureTime}\le \mathrm{decisionTime}$. If backfills silently use future information, offline quality becomes artificially high. A mature ML platform should make PIT joins a standard primitive.

**Feature cost attribution.** Every feature should expose not only value but cost. For feature $F_j$:

```math
C_j= C_{\mathrm{storage}} + C_{\mathrm{compute}} + C_{\mathrm{network}} + C_{\mathrm{freshness}} + C_{\mathrm{training}}
```

Then estimate marginal value:

```math
V_j= Q(\mathcal F)-Q(\mathcal F\setminus F_j)
```

The relevant ratio is approximately $`\frac{\Delta \mathrm{ProductValue}_j}{C_j}`$. Without this, feature count only grows.

**Why feature count tends to be monotonic.** A team adds feature because experiment improves: +0.1%. Nobody later verifies whether that improvement still exists after the model and other features change. Six months later: feature may be redundant. Yet production still computes it forever. Therefore features need lifecycle management: proposal → experiment → production → periodic revalidation → deprecation. Production should not be an absorbing state.

**Feature ablation infrastructure.** You should be able to answer: “What happens if we remove feature family X?” without manually editing the system for two weeks. Train/evaluate with feature groups removed. Examples: graph features, real-time features, long-term history, expensive cross features. Measure: quality, training time, serving cost. A feature family contributing: 0.02% while causing 15% of serving cost is a deprecation candidate.

**Conditional redundancy.** A feature can have been valuable when introduced and useless now. Suppose:

$F_1$ originally provided price sensitivity. Later new embedding $F_2$ captures same information. Marginal contribution becomes $I(Y;F_1|F_2)\approx0$. Therefore historical experiment evidence is not permanent. Periodic re-ablation is necessary.

**Shadow removal.** Before deleting feature: production path can compute ranking twice in shadow: full feature set versus: without feature. Measure: score difference, top-K difference, affected slices. If disagreement tiny: confidence in removal increases. Then canary actual deletion. This makes technical-debt cleanup scientifically testable.

**Dead feature detection.** A surprising number of production features may be effectively unused because: model weight near zero, tree never splits on them, missing almost always, constant due pipeline bug. Automatically detect: low variance, high missingness, unused feature attribution, zero-gradient influence. But attribution isn't sufficient proof. Run ablation.

**Feature fanout is a serving anti-pattern.** Suppose 500 candidates/request. For each candidate: 10 separate RPCs. At: 100K QPS: $500\times10\times100K = 500M$ logical remote reads/s. Even if caches help, architecture is poor. Do not build online ranking as per-feature RPC graph. Use: bulk multi-get, entity feature blobs, precomputed candidate-side state.

**Separate static and dynamic features.** Static/slower candidate features: category, content embedding, seller history. Precompute. Dynamic: inventory, session state, current price. Fetch online. This reduces hot-path dependency count. A strong general rule:

**request-independent computation should be moved off the request path whenever practical.**

**Packed feature layouts.** Instead of: 30 RPCs for one item, store related serving features together. Example: ItemServingBlob

————— embedding quality_score category seller_score historical_stats version Then one bulk read. Trade-off: some unused bytes transferred. But at high QPS, reduced RPC overhead usually matters enormously.

**Feature freshness should be explicit.** Not every feature needs milliseconds. Examples: privacy/block state: near-immediate, often fail closed. inventory: seconds. session behavior: seconds. seller-quality aggregate: hours. category metadata: days. If every feature is placed on expensive real-time streaming infrastructure “just in case,” cost explodes. Define: FreshnessSLO(F). Choose architecture accordingly.

**Cost-aware freshness.** Let value loss from stale feature be $L_F(\Delta t)$. Streaming infrastructure cost: $C_F$. Choose freshness where marginal quality benefit justifies cost. Many teams overbuild freshness. A 24-hour feature refreshed every 10 seconds is technical debt disguised as sophistication.

**Ownership.** Every feature/model/index/data source should have owner. Without ownership: deprecated components survive because nobody is authorized/confident enough to delete them. Registry should include: owner team, on-call, deprecation status, consumers. If owner disappears: component becomes technical-debt candidate.

**Dependency budgets.** Allowing every model to consume unlimited new dependencies creates fragile systems. Possible governance: maximum hot-path feature families, maximum remote RPC count, maximum serving bytes/request, latency budget. New dependency must justify itself against budget. This turns complexity into measurable resource.

**Training-time explosion.** Retraining takes 3× longer. Decompose:

```math
T_{\mathrm{train}} = T_{\mathrm{data}} + T_{\mathrm{feature}} + T_{\mathrm{compute}} + T_{\mathrm{evaluation}}
```

Maybe model FLOPs increased only 20%, but dataset construction expanded from 1 hour to 8 hours. Or feature joins dominate. Measure end-to-end training wall time, not GPU kernel time only.

**Data duplication.** Over time teams often create: daily snapshot, 7-day snapshot, 30-day snapshot, experiment-specific copy, backfill copy. Petabytes become duplicated. Use immutable canonical event storage plus manifests referencing partitions rather than copying whole datasets where possible. A training dataset can be:

```math
\mathrm{Manifest}=\lbrace \mathrm{partitionIDs},\mathrm{featureVersions},\mathrm{labelRules}\rbrace
```

This improves reproducibility without multiplying bytes.

**Materialize expensive reuse, not everything.** On-the-fly feature generation reduces storage but increases repeated computation. Materializing every experiment's features explodes storage. Use cost model. If transformation is: expensive and: shared by many runs, materialize. If cheap/rare: compute lazily. This is cache/materialization economics.

**Training data caching.** Feature shards can be reused across experiments when semantics match. Avoid recomputing identical 30-day aggregates for 100 hyperparameter trials. Cache based on content/version hashes. This can dramatically reduce research cycle time.

**Immutable training manifests.** Every model should refer to exact manifest: dataset_manifest_id feature_bundle_id label_version sampling_policy cutoff_time Then Train(config,manifest) is reproducible. “Use the latest table” is unacceptable for serious production models.

**Reproducibility versus data mutability.** Source lake may receive late corrections. If an old dataset query is rerun today, result may differ. Therefore either: immutable event versions or: snapshot/manifest semantics are necessary. Otherwise an old model cannot be recreated.

**Training-service cost attribution.** Every training run should expose: GPU-hours, CPU-hours, storage read, network, feature compute. Then dashboards can answer: Which team/model causes most compute? Which feature family causes most preprocessing? Without attribution, optimization is political guesswork.

**Experiment garbage collection.** Research creates: checkpoints, temporary feature tables, embeddings, indexes. Most become useless. Assign TTL to experimental artifacts. Production promotion removes TTL. Otherwise ML storage grows monotonically. This is basic but enormously valuable.

**Checkpoint retention policy.** Do not keep every checkpoint forever. Maybe retain: best, release checkpoints, periodic milestones, recent debugging window. Archive/delete the rest. Frontier/research settings may require more lineage, but still need explicit policy.

**Model zoo debt.** After six months, maybe production has: v17, v22, regional-v9, mobile-v4, fallback-v3, legacy-v11. Ask which are genuinely necessary. Every active model costs: capacity, monitoring, evaluation, on-call complexity. Retire dominated models.

**Dominated model.** Model A is dominated if another model B has: better quality, lower or equal cost, no worse latency/safety for all workloads A serves. Then A should usually be retired. Keeping it “just in case” forever creates operational entropy.

**But retain rollback compatibility intentionally.** Retiring a production version and maintaining one prior rollback version are different. During a release: keep previous known-good warm. After stability window: decommission older versions. Have a deliberate retention horizon.

**Index debt.** Recommendation/search systems accumulate: ANN indexes, delta indexes, legacy encoders. Critical invariant:

```math
\mathrm{EncoderVersion} \leftrightarrow \mathrm{IndexVersion}
```

Registry should know whether index has any active consumer. Unused indexes can be huge. Automated reachability analysis enables garbage collection.

**Reachability-based artifact GC.** Starting from active production release bundles: traverse dependency graph. Anything not reachable and not protected by retention/legal/debug policy is a GC candidate. This is analogous to garbage collection in programming languages. Very powerful for ML infrastructure.

**Hidden downstream consumers.** The reason teams fear deleting tables/features is unknown consumers. Require all access through catalog/registry or query auditing. Then consumer graph is visible. A dataset with no registered/accessed consumers for 90 days is safer to retire. Shadow deprecation period can confirm.

**Deprecation protocol.** For feature/table/API: mark deprecated. Notify consumers. Block new consumers. Provide replacement. Monitor remaining reads. Then remove. This is standard software API lifecycle applied to ML artifacts.

**Schema evolution.** Feature/event schema changes should be: backward compatible where practical, versioned otherwise. Never redefine field semantics silently. Example: price changes: cents → dollars. That can destroy a model while type remains float. Semantic schema matters.

**Data contracts.** Producers guarantee: schema, units, freshness, null semantics, volume bounds. Consumers declare assumptions. Monitoring verifies contract. This prevents many “ML regressions” that are actually upstream data incidents.

**Data-quality SLOs.** For a feature source: missing rate, freshness, duplicate rate, distribution bounds. Example MissingRate <0.1%. p99 freshness<5min.
Model serving health should include upstream data SLOs.

**Quarantine instead of propagation.** If new data partition fails contract: do not immediately expose it to: training, online state. Quarantine. Serve previous good state. This is essential for continual learning. Fresh bad data is worse than slightly stale correct data.

**Training-serving skew detection.** For sampled impressions, log actual online feature vector. Compare against offline reconstruction. For feature j:

```math
\Delta_j = F^{\mathrm{serve}}_j-F^{\mathrm{offline}}_j
```

Monitor mismatch. This catches temporal and implementation skew.

**Do not log everything forever.** Full online vectors can be expensive/sensitive. Sample. Log: feature hashes, versions, selected critical values. Enough to diagnose parity. Observability itself has cost/privacy implications.

**Model complexity budget.** Teams often add larger layers because offline metric rises. But production should evaluate: $\frac{\Delta Q}{\Delta \mathrm{Cost}}$. Require capacity qualification before merge. A model PR should state: quality delta, latency delta, memory delta, GPU cost. This makes serving economics part of development.

**Feature complexity budget.** Likewise a new feature should declare: source, freshness, storage, training cost, serving cost, expected lift. A 0.01% offline lift does not justify arbitrary platform cost. Make complexity visible at review time.

**Cost per successful outcome.** For the whole model:

```math
\mathrm{CPS} = \frac{\text{inference + data + infra cost}} {\text{successful product outcomes}}
```

This is better than cost/request when models change user success rates. For agent systems: cost/successful task. For commerce: cost/incremental purchase.

**Technical debt can reduce experimentation velocity.** A system may still meet latency SLO but take: three weeks to add one feature. That is a platform failure. Track: idea-to-experiment time, experiment-to-production time, rollback time. Developer velocity is a system metric. This was a key DeepMind research-platform idea too.

**Feature discoverability.** Teams often recreate identical features because they cannot find existing ones. Feature registry should support: search, documentation, owners, usage statistics. Reusing a well-defined feature is better than maintaining five near-duplicates.

**Duplicate-feature detection.** Potentially compute similarity/correlation among features. Find: user_click_30d and: click_rate_month with nearly identical semantics. Then consolidate. But semantic review still needed. Correlation alone does not prove equivalence.

**Model observability should trace dependencies.** When quality drops: dashboard should show: model version, feature versions, feature freshness, index version, calibration version. This reduces incident localization dramatically. A model metric without dependency context is weak observability.

**Change correlation.** Suppose conversion falls at 14:03. Ask automatically: What changed around 14:03? feature pipeline deployment, model release, index publication, upstream schema. A unified change log is extremely powerful.

**Release manifests.** A release manifest might contain: ranker=v41 retriever=v18 query_encoder=v18 ann_index=v18.7 feature_bundle=v203 calibrator=v11 slate_policy=v5 Atomic release ID: $R_{219}$. Every request logs $R_{219}$. Incident rollback becomes straightforward.

**Canary by bundle, not partial accidental combinations.** If ranker v41 was tested with feature bundle v203: don't accidentally deploy it with v202. Compatibility matrix. Release tooling should prevent unqualified combinations. The platform should make unsafe states hard to express.

**Platform contracts reduce coordination cost.** Instead of teams manually orchestrating: training, registry, deployment, monitoring, provide standardized interfaces. Examples: FeatureSpec TrainingSpec ModelArtifact ReleaseManifest. Consistency reduces bespoke infrastructure.

**But don't make platform too rigid.** Central platform that supports only common case may cause teams to bypass it. Provide: safe extension points. Core guarantees: lineage, security, versioning, observability. Research flexibility: custom training code/model architecture. This tension is important.

**Golden path.** A strong platform offers default path: register feature → build PIT dataset → train → evaluate → register model → shadow/canary → deploy → monitor. Teams can escape defaults when justified. This dramatically reduces repeated engineering.

**Ownership separation.** Platform team owns: primitives. Product ML team owns: model semantics and business objectives. Don't centralize every model decision in infrastructure team. Clear boundaries prevent platform bottleneck.

**SLO ownership.** Feature producer owns freshness/quality. Model team owns quality/SLO. Serving platform owns latency/availability. But incident traces connect them. Shared ownership should be explicit rather than ambiguous.

**Technical-debt review cadence.** Periodically review: feature count, artifact count, serving dependency count, training cost, unused resources. Quarterly/monthly depending scale. Technical debt won't clean itself. Make deletion an explicit engineering objective.

**Complexity score.** You can define system complexity dashboard:

```math
K = w_1N_{\mathrm{features}} + w_2N_{\mathrm{RPCs}} + w_3N_{\mathrm{models}} + w_4N_{\mathrm{indexes}} +\dots
```

Not as absolute truth. But useful trend indicator. If quality flat while complexity doubles: something is wrong.

**Pareto pruning.** Plot components on: quality contribution versus: cost/complexity. Ideal to remove dominated components. The system should periodically move back toward Pareto frontier. This is the same economic reasoning as inference optimization.

**Migration strategy: don't rewrite everything.** A full platform rewrite is risky. First build: lineage, cost attribution, registries around current system. Then identify top debt sources. Migrate incrementally. Visibility before replacement. This is usually the senior answer.

**Strangler migration.** Wrap legacy path. New components gradually replace old ones. Example: old feature pipeline and new unified feature store run in parallel. Compare outputs. Move feature families incrementally. Then retire old stack. Do not big-bang migrate a mission-critical recommender unless necessary.

**Dual computation.** During migration: compute $F_{\mathrm{old}}$ and $F_{\mathrm{new}}$. Compare. Only switch when parity established. For features where semantics intentionally changed, compare expected behavioral difference rather than exact equality.

**Shadow serving.** Run new ranker/platform on production requests without affecting response. Measure: latency, feature parity, top-K overlap, cost. This validates infrastructure under real workload before user impact.

**Migration kill switch.** At every stage: ability to route back to legacy. No irreversible schema deletion until rollback window passes. This makes modernization manageable.

**Do not let dual-running become permanent.** Migration creates temporary complexity: old + new. If organization never deletes old path: technical debt doubles. Set migration milestones and decommission dates. This is surprisingly common.

**Compatibility layer needs expiry.** Adapters enable transition. But permanent adapters become opaque dependencies. Track: who still uses them. Retire after migration. Temporary infrastructure needs TTL too.

**Example diagnosis.** Suppose inference cost doubled. Breakdown reveals: ranker GPU +20%. feature service +120%. Cause: 60 newly added per-candidate real-time features. Ablation shows only 8 provide meaningful incremental lift. Redesign: precompute 30, remove 22, pack remaining online features. Cost returns near launch level with negligible quality loss. That is a far better solution than quantizing the ranker.

**Training example.** Training went from: 4h → 12h. Trace: GPU compute: 3h → 4h. Feature preparation: 1h → 8h. Cause: each experiment independently recomputes graph aggregates. Fix: versioned shared graph-feature materialization/cache. Training falls to 5h. Again, profile first.

**Reproducibility example.** Model v83 performs strangely. Nobody can reproduce because: training query used mutable tables, feature definitions changed in place. Fixing model v83 is nearly impossible. This is why immutable manifests and semantic versions matter before incidents happen.

**Hidden dependency example.** Team wants to delete table A. Unknown nightly job still reads it. Without lineage they are afraid. So table survives forever. A dependency graph converts fear into measurable migration work. Technical debt often persists because deletion confidence is low.

**Feature ownership example.** Feature producer changed units. No consumers alerted. Several models degrade. With contract registry: breaking schema/semantic change requires: new major version and consumer migration. ML features should have API discipline.

**LLM analogue.** The same technical-debt problem occurs with LLM systems. Six months later: 15 system prompts, 4 routers, 3 retrieval layers, 10 tool-specific hacks, multiple safety filters. Nobody knows which improves quality. Apply same: versioning, ablation, bundle evaluation, cost attribution. Prompt/tool complexity is ML technical debt too.

**Agent analogue.** An agent may accumulate: special-case recovery prompts, tool-specific rules, retry heuristics. Eventually interactions become unpredictable. Convert: hard invariants → orchestrator policy. soft behavior → model/scaffold. Remove redundant prompt hacks. This is the build-vs-learn boundary from Mock 14 applied to maintainability.

**Technical debt and feedback loops.** Removing a feature can change: ranking, which changes data, which changes future training. Therefore long-running A/B may be needed for some deprecations. A feature that appears redundant offline may influence exploration/ecosystem behavior. Measure product effect, not only prediction agreement.

**Deprecating training-only feature.** Sometimes feature isn't served online but produces training labels/candidates. Dependency graph must include: data-generation pipelines, not only inference dependencies. ML systems have hidden feedback dependencies ordinary service graphs miss.

**Cost attribution should follow lineage.** If feature F feeds 20 models: its infrastructure cost should be attributable to consumers. Otherwise shared services appear “free” to product teams. Allocation may be approximate. The goal is making economic trade-offs visible.

**Shared feature economics.** A feature costing USD 1M/year but used by 50 high-value models may be efficient. Same feature used by one minor model may not be. Do not optimize component cost without utilization context.

**Platform success metrics.** I would measure: quality preserved/improved, cost/request, training wall time, feature/index count, experiment cycle time, rollback time, incident MTTR, percentage artifacts with owner/lineage. This makes technical-debt reduction measurable.

**Reliability improvement.** Explicit manifests and ownership also reduce: configuration drift, partial release, mismatched indexes, stale features. So platform cleanup isn't just cost saving. It improves correctness.

**Security/privacy improvement.** Lineage tells you: where sensitive data flows. Deletion propagation becomes possible. Unused features/data can be removed. Reducing unnecessary dependencies also reduces attack surface. Technical debt is a security/privacy issue too.

**Strong 5-minute answer.** A strong answer would sound like: “I would not start with a rewrite. I would first make the current system measurable by constructing a machine-readable dependency and cost graph from source events through feature definitions, training manifests, models, indexes and serving bundles. Every production decision should be attributable to an immutable release manifest.” Then: “Features need explicit contracts covering semantics, event time, freshness, missing behavior, owner and version. The platform should support point-in-time training reconstruction and online/offline parity so changing one feature implementation does not silently introduce skew. I would attach serving and training cost to each feature family and build automated ablation pipelines so we can measure current marginal value rather than relying on experiments from six months ago.” Then: “I would aggressively distinguish static from dynamic serving state. Request-independent candidate features should be precomputed and packed; the hot path should use bulk reads rather than per-candidate per-feature RPCs. Freshness would be an explicit per-feature SLO instead of putting everything on expensive real-time infrastructure.” Then: “On the training side I would replace mutable ‘latest table’ dependencies with immutable dataset manifests and reusable versioned materializations. Every run reports GPU, feature-computation, storage and network cost. Experimental artifacts get TTLs, active model/index reachability determines garbage-collection eligibility, and feature/model deprecation becomes a first-class lifecycle with owners and shadow-removal tests.” Finally: “I would migrate incrementally rather than big-bang rewrite: build observability around the legacy system, dual-compute high-value features on the new path, shadow production, move consumers gradually, and set explicit retirement dates for old compatibility layers. The goal is not merely fewer lines of code. It is a system where every dependency has known semantics, cost, consumer, owner and removal path.”

**What separates a senior answer.** A medium answer says: “Create a feature store, clean unused features, refactor pipelines, and optimize the model.” A senior answer recognizes that ML debt is primarily hidden dependency debt; reconstructs end-to-end lineage before deleting anything; treats feature semantics and temporal correctness as versioned contracts; quantifies marginal feature value against training and serving cost; supports automated ablations and shadow removals; versions release bundles rather than isolated checkpoints; uses immutable training manifests; garbage-collects unreachable artifacts; imposes ownership and deprecation lifecycles; and migrates using dual computation and shadowing rather than a risky rewrite. The deeper principle is:

> **Principle.** If you cannot tell what depends on a component, what it costs, and what breaks when you remove it, you do not actually control the ML system.

### Expert check: Mock 17 (ML technical debt)

**Every dependency is a recurring cost.** The mock's re-ablation argument has a simple operational counterpart. If each upstream feature breaks (schema change, outage, silent drift) on 0.1% of days, 500 features produce about 180 feature incidents a year and 150 features about 55. Removing features whose marginal contribution has vanished cuts the failure surface in proportion, which is why periodic ablation and ownership review are part of reliability, not only of cost (Sculley et al. 2015, "Hidden technical debt in machine learning systems", cited in Chapter 77's further reading). Chapter 77's incident arithmetic and burn-rate alerting decide which dependencies deserve their own monitors.

**Rubric: what fails the bar.** A candidate fails who proposes a rewrite, measures component value only by offline metrics, keeps features without owners, or cuts cost without measuring the quality lost. A candidate passes who builds a lineage and cost inventory, re-ablates periodically, assigns owners and expiry, and retires components with measured impact.

### A follow-up when fast updates change the input distribution

A recommender updates a popularity feature every minute. After one faulty aggregation window, most impressions go to the same small set of items. The next update uses interaction data produced by that ranking, which can reinforce the change even after the faulty window expires. Keep the last known good feature snapshot and version every update. During the incident, compare the affected model with the same model on the good snapshot. Also count how much traffic each candidate source received, since a shifted input distribution can outlast the first scoring error. A small randomized exposure sample with independently set limits can help measure changes outside the feedback loop.

## Laboratory: the numbers in the expert checks

The laboratory recomputes the numbers of the seven expert checks: a learner updated every 1,000 impressions on its own feedback with and without exploration, run-to-run instability caused by a few brittle tasks, the sample-size cost of randomized response, the closed-form prior-shift correction and isotonic ties, a censored-Poisson demand estimate and risk pooling, and the incident rate of a feature set. It runs on a CPU in about a second.

```python
# Laboratory: the numbers behind the expert checks of cross-company mocks 11-17 (ML Chapters 11, 31, 57; Chapters 84, 95).
import math, numpy as np
from scipy import stats, optimize
m141_rng = np.random.default_rng(14101)
# Mock 11. Minute-level updates on a model's own feedback: two items, B slightly better; batches of 1,000 impressions.
R, batches, per = 4000, 200, 1000
ctr = np.array([0.050, 0.055])
def m141_run(policy, eps=0.05):
    clicks = np.ones((R, 2)); shows = np.full((R, 2), 20.0)       # weak prior: 1 click in 20 impressions each
    for _ in range(batches):
        mean = clicks / shows
        if policy == "thompson":
            pick_b = (m141_rng.beta(clicks[:, 1], shows[:, 1] - clicks[:, 1]) > m141_rng.beta(clicks[:, 0], shows[:, 0] - clicks[:, 0]))
            frac_b = np.where(pick_b, 1.0, 0.0)
        else:
            frac_b = np.where(mean[:, 1] > mean[:, 0], 1 - eps / 2, eps / 2) if policy == "eps" else (mean[:, 1] > mean[:, 0]).astype(float)
        nb = m141_rng.binomial(per, frac_b); na = per - nb
        clicks[:, 0] += m141_rng.binomial(na, ctr[0]); clicks[:, 1] += m141_rng.binomial(nb, ctr[1])
        shows[:, 0] += na; shows[:, 1] += nb
    return np.mean(clicks[:, 0] / shows[:, 0] > clicks[:, 1] / shows[:, 1]), np.mean(shows[:, 1] / shows.sum(1))
for pol in ("greedy", "eps", "thompson"):
    wrong, share = m141_run(pol)
    print(f"Mock 11: {pol:8s}: ends believing the worse item is better in {wrong:.1%} of runs; share of traffic to the better item {share:.2f}")
# Mock 12. How a few brittle tasks make whole runs unstable: 20 critical tasks, 3 with p = 0.5, 17 with p = 0.98.
p = np.array([0.5] * 3 + [0.98] * 17)
runs = m141_rng.random((100_000, 20)) < p
score = runs.mean(1)
print(f"Mock 12: run score mean {score.mean():.3f}, sd {score.std():.3f}; P(run >= 0.95) {np.mean(score >= 0.95):.3f}; "
      f"P(run <= 0.80) {np.mean(score <= 0.80):.3f}; P(a p=0.5 task passes 5 of 5 seeds) {0.5 ** 5:.3f}")
# Mock 13. Local differential privacy by randomized response: the variance cost of epsilon.
for eps in (2.0, 1.0, 0.5):
    q = math.exp(eps) / (1 + math.exp(eps)); lam_rr = q * 0.1 + (1 - q) * 0.9   # P(report yes) when the true rate is 10%
    n_rr = 1.96 ** 2 * lam_rr * (1 - lam_rr) / (0.01 ** 2 * (2 * q - 1) ** 2)
    print(f"Mock 13: epsilon {eps}: truthful with probability {q:.3f}; users for a +-1% (95%) estimate of a 10% rate {n_rr:,.0f} "
          f"(vs {1.96 ** 2 * 0.1 * 0.9 / 0.01 ** 2:,.0f} without noise, {n_rr / (1.96 ** 2 * 0.1 * 0.9 / 0.01 ** 2):.1f}x)")
# Mock 15. Prior shift corrected in closed form, and isotonic ties.
n = 400_000
def m141_sample(pi):
    y = m141_rng.random(n) < pi
    x = np.where(y, m141_rng.normal(1.5, 1, n), m141_rng.normal(0, 1, n))
    return x, y
def m141_logit(x, pi):                                           # Bayes-optimal calibrated logit under prevalence pi
    return 1.5 * x - 1.125 + math.log(pi / (1 - pi))
x, y = m141_sample(0.04)
for name, lg in (("old calibration (pi 0.02)", m141_logit(x, 0.02)), ("shifted logit (pi 0.04)", m141_logit(x, 0.02) + math.log(0.04 / 0.96) - math.log(0.02 / 0.98))):
    pr = 1 / (1 + np.exp(-lg))
    print(f"Mock 15: {name}: mean predicted {pr.mean():.4f} vs observed {y.mean():.4f}")
def m141_pava(v):                                                # isotonic regression (pool adjacent violators) on sorted scores
    vals, wts = [], []
    for t in v:
        vals.append(float(t)); wts.append(1.0)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]; vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w; wts[-2] = w; vals.pop(); wts.pop()
    return np.repeat(vals, np.array(wts, int))
def m141_auc(s, y):
    r = stats.rankdata(s); n1 = y.sum(); return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
xs, ys = m141_sample(0.3); xs, ys = xs[:600], ys[:600]
order = np.argsort(xs); iso = np.empty(600); iso[order] = m141_pava(ys[order].astype(float))
xt, yt = m141_sample(0.3)
iso_test = np.interp(xt, xs[order], iso[order])
print(f"Mock 15: AUC of raw scores {m141_auc(xt, yt):.4f}; after isotonic calibration fitted on 600 points {m141_auc(iso_test, yt):.4f} "
      f"({len(np.unique(iso))} distinct calibrated values)")
# Mock 16. Stockout censoring: naive mean of sales versus a censored-Poisson maximum-likelihood estimate; risk pooling.
lam, days = 10.0, 5000
dem = m141_rng.poisson(lam, days); inv = m141_rng.integers(6, 14, days); sales = np.minimum(dem, inv); cens = dem >= inv
def m141_nll(l):
    ll = np.where(cens, np.log(np.maximum(stats.poisson.sf(inv - 1, l), 1e-300)), stats.poisson.logpmf(sales, l))
    return -ll.sum()
mle = optimize.minimize_scalar(m141_nll, bounds=(1, 30), method="bounded").x
print(f"Mock 16: true demand {lam}; mean sales {sales.mean():.2f} ({cens.mean():.0%} of days stocked out); censored MLE {mle:.2f}")
for k in (4, 16):
    print(f"Mock 16: pooling {k} regions with independent demand: safety stock x{1 / math.sqrt(k):.2f} of the separate total")
# Mock 17. Features as a failure surface.
for nf in (500, 150):
    print(f"Mock 17: {nf} upstream features, each breaking on 0.1% of days: {nf * 0.001 * 365:.0f} feature incidents a year")
```

**Measured output.** After 200 updates, the greedy learner believes the worse item is better in 18.6% of runs (78% of traffic to the better item), 5% exploration in 2.1% (88%) and Thompson sampling in 0.2% (94%). Twenty critical tasks with three at $p=0.5$ give a run score of 0.908 with standard deviation 0.052; 38.8% of runs score at least 0.95 and 5.4% at most 0.80, and a $p=0.5$ task passes five of five seeds with probability 0.031. Estimating a 10% rate to ±1% needs 10,411, 38,826 and 153,960 users at $\epsilon=2$, 1 and 0.5, against 3,457 without noise (3.0, 11.2 and 44.5 times). At 4.02% observed prevalence the old calibration predicts 2.19% and the shifted logits 4.00%; isotonic calibration on 600 points (17 distinct values) changes the test AUC from 0.8553 to 0.8520. With demand 10, mean sales are 8.15 (59% of days stocked out) and the censored MLE is 9.98; pooling 4 and 16 regions scales safety stock by 0.50 and 0.25. Five hundred and 150 features breaking on 0.1% of days give 182 and 55 incidents a year.

## Fundamentals and follow-up

### Drift and calibration

**Fundamentals.** Within one score bucket, a model predicts probability 0.2 and 30 of 100 outcomes are positive. How far is empirical frequency from predicted probability?

**Follow-up.** This bucket's observed rate changed after a mix shift. How do you investigate whether calibration worsened within subgroups?

### Worked solutions

**Fundamentals.** The observed probability is 0.3, which is 0.1 above the predicted probability.

**Follow-up.** Keep the scores, outcome window and bucket rules fixed across periods. Estimate observed frequency and sample size inside each score bucket and subgroup. Compare within-stratum gaps over time and standardize pooled estimates to a common subgroup mix. The standardized comparison separates changes in subgroup composition from changes within a subgroup.
