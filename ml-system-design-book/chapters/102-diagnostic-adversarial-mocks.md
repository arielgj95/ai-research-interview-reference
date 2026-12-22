# Diagnostic and adversarial mocks

A graph on a dashboard shows an abrupt improvement after a release. The model may have improved, but the parser, traffic mix, or unit of counting may also have changed. The useful first step is to identify exactly what moved and select a comparison that changes one suspected cause at a time.

The cases below begin with symptoms. Work through each by deciding what observation would separate two explanations, which records can reproduce it, and how to limit the impact while you investigate.

## A method for diagnosis

**Restate the symptom precisely.** "The model got worse" is not a symptom; "online click-through fell 3% relative on Android in Brazil starting Tuesday at 14:00 UTC, while offline log loss on Monday's data is unchanged" is. Ask for, or propose to measure: what metric, by how much, since when, in which segments, and what changed around that time (deployments, data, traffic, external events). The time of onset and the segments affected eliminate most hypotheses before any deep analysis.

**Build a hypothesis tree.** Enumerate causes by layer, so that none is forgotten: the data (inputs changed, labels changed, pipelines broke, distribution shifted), the model (a new version, a retrain on bad data, a numerical problem), the serving system (features missing or stale, a different code path, a configuration change, a capacity problem), the measurement (the metric's definition, logging, the experiment's assignment or analysis), and the world (seasonality, competitors, user adaptation, adversaries). A good candidate says the tree aloud and then prunes it.

**Choose discriminating measurements.** For each pair of hypotheses, ask what observation would differ between them, and prefer cheap observations: a breakdown by segment or by time, a comparison of logged features with recomputed ones, a replay of logged requests through the old and new model, a holdout or a backtest. A measurement that every hypothesis predicts equally is useless, however interesting.

**Mitigate before you understand, when users are harmed.** Roll back, fall back or switch off the change first if the harm is ongoing and the rollback is safe; diagnose on copies of the data. Interviewers check whether the candidate protects users first.

**Fix the cause and the class.** After the root cause, propose the guardrail, test or monitor that would have caught it earlier, and the process change that makes the class of failure less likely. A postmortem that fixes only the instance is incomplete (Chapter 77).

**Beware single stories.** Many real incidents have two contributing causes (a data change that only mattered because of a missing validation). After finding one cause, check whether it explains the full magnitude and all affected segments.

## Diagnosis as sequential testing

The method above orders hypotheses by plausibility and checks by cost. It can be made quantitative, which also shows what the ordering buys. Treat the candidate causes $c$ as hypotheses with prior probabilities from experience (how often each cause explained this symptom before), and each check as an observation with likelihoods $P(\text{positive}\mid c)$. After each result the posterior is updated by Bayes' rule, and the next check is the one with the largest *expected information gain per unit cost*, the mutual information between the cause and the check's outcome divided by its cost (ML Chapter 62 defines and computes the gain). Stop when one cause has high posterior probability or when the remaining checks cannot change the decision. Three practical consequences follow. Base rates matter: a rare cause is checked early only if its check is cheap or decisive. Cheap, discriminating checks (recompute the metric from raw logs, re-evaluate on a time split) come first even when they test less likely causes. And a check that every cause predicts equally (rerunning the job) has zero gain however reassuring it feels. The incident statistics behind priors and the monitoring signals behind likelihoods are in Chapter 77; the specific mechanisms behind each mock below are derived in Chapters 68–99 (for example, feedback loops in Chapter 68, train–serve skew and point-in-time joins in Chapters 72–73, calibration under shift in Chapter 77, experimentation pitfalls in Chapter 96, and pretraining instabilities in Chapter 90).

```python
# Laboratory: diagnosis as sequential testing. Choose checks by expected information gain per unit cost.
import numpy as np, itertools
dg_rng = np.random.default_rng(10201)
causes = ["leakage", "train-serve skew", "feedback loop", "metric mismatch", "population shift"]
prior = np.array([0.30, 0.25, 0.15, 0.20, 0.10])
# P(check is positive | cause): rows are checks, columns are causes. Costs in engineer-hours.
checks = {"time-split re-evaluation": ([.90, .10, .20, .10, .30], 2.0),
          "replay serving features into the offline scorer": ([.10, .90, .10, .10, .20], 4.0),
          "exploration-slice comparison": ([.10, .10, .85, .15, .20], 8.0),
          "metric recomputation from raw logs": ([.10, .10, .10, .90, .10], 1.0),
          "covariate-shift test on recent traffic": ([.20, .20, .30, .10, .90], 1.0)}
def entropy(p): p = p[p > 0]; return -np.sum(p * np.log2(p))
def eig(post, lik):
    lik = np.array(lik); p_pos = post @ lik
    out = 0.0
    for p_o, l in ((p_pos, lik), (1 - p_pos, 1 - lik)):
        if p_o > 0: out += p_o * entropy(post * l / p_o)
    return entropy(post) - out
def run(policy, cause, stop=0.9):
    post = prior.copy(); spent = 0.0; done = set()
    while post.max() < stop and len(done) < len(checks):
        names = [c for c in checks if c not in done]
        name = policy(post, names); lik, cost = checks[name]; done.add(name); spent += cost
        pos = dg_rng.random() < lik[cause]
        post = post * (np.array(lik) if pos else 1 - np.array(lik)); post /= post.sum()
    return spent, post.argmax() == cause
greedy = lambda post, names: max(names, key=lambda c: eig(post, checks[c][0]) / checks[c][1])
fixed = lambda post, names: names[0]                      # the order in which the checks were listed
for label, pol in [("information gain per hour", greedy), ("fixed order", fixed)]:
    res = [run(pol, dg_rng.choice(5, p=prior)) for _ in range(20_000)]
    print(f"{label:26s}: mean hours {np.mean([r[0] for r in res]):.2f}, correct diagnosis {np.mean([r[1] for r in res]):.3f}")
print("first check by gain per hour:", greedy(prior, list(checks)), "| expected gains (bits):",
      {c: round(eig(prior, l), 3) for c, (l, _) in checks.items()})
```

For an offline-better, online-worse symptom (Mock 2) with five candidate causes and five checks, choosing by information gain per hour started with the one-hour metric recomputation and reached a diagnosis in 13.6 hours on average, against 15.7 hours for the order in which the checks were listed, with the same accuracy (0.759 against 0.756). The accuracy is below the 0.9 stopping threshold because some runs exhaust all five checks without a confident posterior; in those runs, a further, more decisive measurement is needed, which is the point at which an interviewer expects a candidate to design one. The priors and likelihoods are illustrative, not estimates from incident data.

## Mock 1: the lift that vanished

*Symptom.* "A new ranking model improved offline metrics, passed shadow testing, and showed +3% engagement in an A/B test for the first two days. Over the next two weeks the lift fell to zero, and the long-term retention metric is now slightly negative for treatment."

*Hypotheses.* A **novelty effect** (users engage with anything new, then return to their baseline); **primacy** in the opposite direction is ruled out by the shape. A **feedback loop**: the new model's choices change what is logged and therefore what the model is retrained on; if both arms retrain on pooled logs, the control learns from the treatment's data and the difference shrinks (contamination), or the treatment's own retraining amplifies a bias (for example, more clickbait, which raises short-term clicks and reduces satisfaction). **Objective mismatch**: the model optimizes a short-term proxy (clicks) that is positively correlated with long-term value on the old policy's distribution but negatively at the new operating point (Goodhart's law). **Interference** between arms through shared supply (content creators adapt, inventory is shared). **Measurement problems**: a sample-ratio mismatch appearing over time (a bug that drops treatment users who churned), or a metric definition that changed.

*Discriminating measurements.* Plot the effect by **user cohort by first-exposure date**: under a novelty effect, each cohort shows an initial lift that decays with time since exposure, while new users (who have no baseline) show a persistent effect if the model is genuinely better. Check whether models are retrained per arm or on pooled data. Compare the content mix shown in each arm over time (shares of content types, average quality scores, clickbait classifier rates). Check sample-ratio mismatch day by day. Look at long-term metrics by segment: if retention falls mainly among heavy users who were shown more low-quality content, the objective is the issue.

*Likely conclusion and fix.* Commonly, a combination: the model exploited a short-term proxy, the initial lift was partly novelty, and the long-term cost appeared only later. Fix the objective (add satisfaction and long-term proxies such as return visits, survey responses, and negative feedback to the value function, Chapter 78), retrain per arm in future experiments, require experiment durations long enough to see novelty decay, and keep long-running holdouts for long-term effects (Chapter 96).

*Pushback.* "We can't run every experiment for months." Use surrogate metrics validated to predict long-term outcomes (Athey et al., 2019, surrogate indices), run long holdouts only for a few major launches, and estimate novelty decay from cohort curves rather than waiting.

## Mock 2: offline better, online worse

*Symptom.* "The new model has higher offline AUC on held-out logs, but online click-through is lower."

*Hypotheses.* **Training–serving skew**: features online differ from those used offline (Chapter 73); a single broken feature can destroy online quality while offline evaluation, which uses the logged or recomputed values, is unaffected. **Offline evaluation bias**: logged data reflects the old model's choices; the new model is better at ranking items the old model showed, but online it shows different items, on which its performance is unknown (counterfactual evaluation, Chapter 96). **Metric mismatch**: AUC measures pairwise ordering over all pairs, while the product depends on the top few positions and on calibration (if scores feed an auction or thresholds, a better-ranking but miscalibrated model can perform worse). **Leakage** in offline evaluation: a feature that encodes the label (computed after the event) inflates offline metrics. **Latency**: the new model is slower, so more requests time out and fall back to a worse default.

*Discriminating measurements.* Compare logged online feature values with the values used in offline evaluation for the same requests (skew report per feature). Replay logged requests through the serving binary and compare scores with offline scores. Measure top-$`k`$ metrics and calibration offline. Check timeout and fallback rates in the treatment arm. Audit feature timestamps for leakage.

*Fix and prevention.* Log served features and train on them; a pre-launch skew check that scores a sample of live traffic offline and online and requires agreement; evaluation metrics aligned with the product (top-$`k`$, calibration); latency budgets enforced in shadow tests.

## Mock 3: serving cost is ten times too high

*Symptom.* "Offline quality is excellent, but serving the model costs ten times our budget. Redesign it without losing much quality."

*Approach.* First decompose the cost: requests per second, candidates scored per request, cost per candidate (model size, sequence length, feature fetches), and utilization of the hardware. A tenfold reduction rarely comes from one technique; it comes from multiplying several factors of two or three.

*Levers.* **Score fewer candidates**: a cheaper pre-ranker before the expensive model (a cascade, Chapter 78); measure the recall of the pre-ranker against the expensive model's top results. **Make each evaluation cheaper**: distil the model into a smaller student (Chapter 45), quantize to 8 bits (usually near-lossless for ranking models; validate calibration), prune features that contribute little (feature importance by ablation), shorten user-history sequences or cache sequence encodings (a user's history encoding can be computed once per session rather than once per candidate, which for target-attention models requires splitting the model into a user part and a candidate part). **Use hardware better**: batch across requests (dynamic batching), raise utilization with autoscaling and mixed workloads, move to accelerators suited to the model. **Avoid recomputation**: cache scores for (user, item) pairs that recur within short windows, precompute for heavy users in batch. **Change the product**: serve fewer requests (client-side prefetch policies that request rankings less often, pagination), or route low-value traffic (logged-out users, bots) to cheaper models.

*Example arithmetic.* A pre-ranker reducing candidates from 2,000 to 400 ($\times5$), distillation to a model with a third of the compute ($\times3$), and int8 quantization ($\times1.5$ in throughput) give about $\times22$ in compute, more than the tenfold target, under an illustrative multiplicative throughput model. The quality cost and actual combined speedup require measurement; these factors are not independent guarantees. The interviewer will ask how you know the quality cost: offline evaluation of each step against the original model's rankings, followed by an online test of the combined system.

*Pushback.* "Distillation lost 3% quality." Distil with the teacher's soft scores on the production candidate distribution (not only on logged positives), keep the large model for the final top 50, or accept a smaller compression ratio; the decision is a cost–quality trade-off to present with numbers.

## Mock 4: the scaling run that does not scale

*Symptom.* "A 200-billion-parameter model trains correctly on 64 GPUs. On 1,024 GPUs, throughput is only 2.5 times higher instead of 16 times."

*Hypotheses.* **Communication**: gradient synchronization or parameter gathering across nodes does not overlap with computation and dominates at scale (inter-node bandwidth is an order of magnitude lower than intra-node NVLink bandwidth, Chapter 98). **Parallelism layout**: tensor parallelism spanning a slower inter-node fabric without enough work to amortize communication, pipeline bubbles that grow when the global batch is held constant and the micro-batch count per pipeline falls, or data-parallel groups whose all-reduces cross congested links. **Batch size**: if the global batch was kept fixed, each GPU's micro-batch shrank and arithmetic intensity fell. **Stragglers**: one slow GPU or node (thermal throttling, a degraded link) slows every synchronous step, and the probability of at least one straggler grows with the node count. **Input pipeline**: data loading that was sufficient for 64 GPUs cannot feed 1,024 (storage bandwidth, tokenization on CPUs). **Checkpointing**: synchronous checkpoints that take longer as the cluster grows. **Collective algorithm or topology misconfiguration**: rings that cross switches inefficiently, NCCL environment variables that disable the fast network path, or an inactive GPUDirect RDMA.

*Discriminating measurements.* A profile of one step on both scales broken down into compute, exposed communication, idle (bubble and straggler) time, and data loading. Per-rank step times (a straggler shows as one rank finishing compute late while others wait in the collective). Bus bandwidth achieved by the collectives compared with the hardware's measured capability (run collective benchmarks). Scaling experiments at 128, 256 and 512 GPUs to find where efficiency breaks (a sharp drop at the point where a new network tier is crossed points to topology).

*Fix.* Prefer fast intra-node tensor-parallel groups when the model and topology permit; increase micro-batch count to shrink bubbles or use interleaved schedules; overlap gradient reduction with the backward pass and bucket gradients; use hierarchical collectives; fix network configuration; scale the global batch with the GPU count (within the critical batch size, adjusting the learning rate); identify and drain bad nodes with pre-flight checks; make checkpointing asynchronous; scale the input pipeline. The laboratory's model shows how a fixed communication cost per step caps speed-up.

*Pushback.* "Communication is already overlapped." Then check whether the overlap is real in the profile (overlap fails when the communication kernels compete with compute for the same streaming multiprocessors or when bucket sizes are wrong), and look at stragglers: at 1,024 GPUs, a single node at 70% of the baseline speed can reduce job throughput by 30% and increase step time by about 43% if that node determines every synchronous step.

## Mock 5: the better model that users dislike

*Symptom.* "Model B beats model A on our benchmarks and in pairwise human preference, but it costs 40% more to serve, its answers are 60% longer, and enterprise customers report that its tool-calling behaviour broke their integrations. Should we ship it?"

*Analysis.* This is a release decision under several objectives, not a single number. Separate: **quality** (benchmarks and preference), **verbosity** (part of the preference win may be length bias in human raters and model graders; evaluate with length-controlled comparisons, Chapter 95), **cost** (40% more per request, partly because of length; cost per successful task is the relevant measure), **compatibility** (changed tool-calling formats or behaviours break integrations that depend on them; this is a contract, not a quality question), and **segments** (consumer chat may benefit while enterprise tool use is harmed).

*Proposal.* Do not ship B as a silent replacement. Measure length-controlled preference; if B's advantage survives, ship it as a new model version that customers opt into, keep A available with a deprecation schedule, document the behavioural changes, and fix the tool-calling regressions (they are often formatting differences that targeted post-training or a stricter tool-call schema can repair). Consider a verbosity adjustment (training or system prompt) that preserves quality at lower length and cost. For consumer products, an experiment measuring task success and retention, not preference alone, decides.

### Practice tracing a regression to a request class

A rollout increases overall p95 latency from 70 to 110 ms. The median is unchanged, and the same period saw more long requests. First compare old and new behavior on the same recorded inputs, using the same offered load and recording failures. Break down queue time, preprocessing time and model time for short and long requests separately. Next replay both versions with the old and new workload mixes. A difference between versions under the same mix supports a version effect. A difference between mixes under the same version supports a workload effect. Both effects can be present at once, and their size can depend on the load.

Give the interviewer's operations team a decision rule. If the new version exceeds the latency budget on the real mix and there is a known compatible rollback, restoring the old version can reduce user impact while the diagnosis continues. Keep the replay evidence because a successful rollback may also coincide with the traffic spike ending.

## Mock 6: probabilities miscalibrated differently across regions

*Symptom.* "Our fraud model ranks well everywhere (AUC is stable), but its predicted probabilities are miscalibrated, and differently in each region: too high in one, too low in another. Thresholds and expected-loss calculations are therefore wrong."

*Hypotheses.* **Prior shift**: base rates differ by region and changed since training; a model trained on pooled data is calibrated on the pooled base rate, not each region's. **Label delay and censoring**: regions differ in how long chargebacks take to arrive, so recent labels are incomplete differently by region (Chapter 81). **Sampling**: the training set was downsampled (negatives) and the correction was applied with the global rate. **Feature shift** that preserves ranking within regions but changes score scale.

*Discriminating measurements.* Reliability diagrams by region and by time; base rates by region over time; label maturity curves by region; checks of the sampling correction.

*Fix.* Per-region (or per-segment) **recalibration** on recent, mature labels (Platt scaling or isotonic regression on a held-out calibration set per region, Chapter 11), with a hierarchical approach for small regions (shrinking regional calibration towards the global one); prior-shift correction when only base rates change, $p'=\frac{\pi' p/\pi}{\pi' p/\pi+(1-\pi')(1-p)/(1-\pi)}$, where $\pi$ is the training base rate and $\pi'$ the current one; calibration monitoring by region with alerts. The laboratory demonstrates prior shift and its correction. Ranking metrics like AUC are invariant to monotone transformations of the score and therefore blind to calibration, which is why calibration needs its own monitoring.

## Mock 7: a sudden drop after a holiday

*Symptom.* "Conversion-prediction quality dropped sharply in late November and has not recovered."

*Hypotheses.* **Seasonality and distribution shift**: holiday traffic differs (more gift buyers, deal hunters, new users), so a model trained on October data is miscalibrated; the shift may persist into December. **Data pipeline**: a holiday code freeze delayed a fix, or a capacity problem at peak broke a feature pipeline. **Retraining on anomalous data**: if the model retrains daily, it learned from holiday data and now generalizes poorly to post-holiday behaviour. **Promotions** changed prices and therefore conversion rates.

*Measurements and fixes.* Compare feature distributions and calibration by day; check pipeline health dashboards for the period; inspect what the retrained models learned (feature importance shifts). Fixes: include previous years' holiday data with time features, train with sample weights that emphasize recent but not only recent data, add promotion and price features, and set up seasonal-aware monitoring that compares with the same period of the previous year instead of the previous week.

## Mock 8: a retrieval-augmented assistant got worse after an index update

*Symptom.* "After we re-embedded our document corpus with a new embedding model, answer quality fell."

*Hypotheses.* **Encoder–index mismatch**: queries are still embedded with the old model while documents use the new one (or vice versa), so similarities are meaningless; the most common cause (Chapter 82). **Chunking changes** that accompanied the re-embedding. **Missing documents** (the rebuild failed for a source). **The new embedding model is worse on this domain** despite better general benchmarks. **Normalization**: the new model expects cosine similarity with normalized vectors and the index uses inner product on unnormalized vectors.

*Measurements.* Check versions of the query encoder and the index; recall at $k$ on a labelled retrieval set for old and new systems; document counts by source in both indexes; similarity score distributions (a mismatch produces near-random, compressed similarities).

*Fix and prevention.* Publish the encoder and index atomically as one release, gated by retrieval recall on a domain evaluation set; keep the old index for rollback; evaluate embedding models on in-domain data before switching.

## Mock 9: fraud losses rise while the model's metrics look fine

*Symptom.* "Our fraud model's precision and recall on labelled data are stable, but fraud losses doubled this month."

*Hypotheses.* **Adversarial adaptation**: fraudsters found a pattern the model does not catch; because labels for new attacks arrive with delay (chargebacks take weeks), the labelled evaluation does not yet contain them. **Selection effects**: the model's evaluation uses only transactions that were not blocked; blocked transactions have no outcome labels, so the evaluation set is shaped by the model itself (Chapter 81). **Losses per fraud rose**: fewer but larger frauds. **A new channel or product** outside the model's coverage.

*Measurements.* Losses by segment, merchant, payment method and device; new clusters of transactions (unsupervised anomaly detection, rule hit rates); early signals (customer disputes, manual reports) before chargebacks mature; the fraction of losses on transactions the model scored low.

*Fix.* Rapid rules for the identified pattern while the model is retrained; early-label proxies; an exploration budget (a small random fraction of borderline transactions are allowed through and labelled, or sent to manual review) to keep evaluation unbiased; monitoring of losses by segment, not only model metrics.

## Mock 10: recommendations collapsed into a few topics

*Symptom.* "Over six months, our feed's content diversity decreased steadily; users see narrower topics, and new creators get little exposure. Engagement is flat."

*Hypotheses.* **Feedback loop**: the model recommends what it predicts users like, users engage with what they are shown, and the model's training data increasingly reflects its own choices, narrowing (Chapter 78). **Popularity bias** in collaborative signals. **Exploration removed** in a past optimization. **Objective**: optimizing short-term engagement without diversity or novelty terms.

*Fix.* Exploration slots with logged propensities, diversity-aware re-ranking (determinantal point processes or maximal marginal relevance), new-creator exposure guarantees, inverse-propensity weighting in training, and long-term experiments on user satisfaction with more diverse feeds (Chapter 96). Monitor diversity metrics (topic entropy per user, exposure Gini for creators) as guardrails.

## Mock 11: a latency regression after a routine deploy

*Symptom.* "After a deploy that changed only a feature's definition, p99 latency of the ranking service went from 80 ms to 190 ms, while p50 is unchanged."

*Hypotheses.* A change to a feature that requires a new lookup for some requests (a feature computed from a slow store for a subset of users, such as users with long histories); **tail amplification** in fan-out (more requests hit a slow shard); **garbage collection or memory pressure** from larger feature payloads; **cache misses** because the new feature's key changed and the cache is cold; **a slow code path** triggered only for certain inputs.

*Measurements.* Latency by stage (traces), by user segment and by shard; cache hit rates before and after; memory and garbage-collection metrics.

*Fix.* Roll back; precompute the feature, warm the cache before deploy, set per-call deadlines with fallback values; add per-stage latency budgets to the deploy's canary analysis so that p99 regressions block rollout (Chapter 77).

## Mock 12: a loss spike in pretraining

*Symptom.* "Our pretraining loss spiked by a factor of three at step 180,000 and has not returned to the trend."

*Hypotheses.* **Optimizer instability**: large updates from rare gradients (a gradient spike can change Adam updates sharply relative to their usual scale; the same gradient also enters the second moment, so the update is not inversely unbounded in the old second moment), attention logit growth, or a learning-rate schedule change at that step. **Bad data**: a shard of corrupted, duplicated or adversarial data (long repeated sequences, binary data). **Numerical**: overflow in low precision. **Hardware**: silent data corruption on a faulty GPU producing wrong gradients.

*Measurements.* Gradient-norm history and per-layer update norms before the spike; the data batches at the spike (the data loader is deterministic, so batches can be retrieved by step); loss on a fixed validation set; rerunning the steps from the last checkpoint on different hardware to test for hardware faults.

*Fix.* Roll back to a checkpoint before the spike, skip the offending data batches (or the range of steps), and continue, the standard remedy reported for large runs (Chowdhery et al., 2022, for PaLM); add stabilizers if the cause is optimization (QK-normalization, z-loss on logits, lower Adam $\beta_2$ or $\epsilon$ adjustments, gradient clipping); improve data filtering if the cause is data; run hardware checks if it is silent data corruption (Chapter 90).

## Mock 13: a suspiciously large evaluation jump

*Symptom.* "A new checkpoint improved from 41% to 68% on a well-known reasoning benchmark, while other evaluations moved by one or two points."

*Hypotheses.* **Contamination**: benchmark items (or their solutions) entered the training data, through web crawls containing the benchmark or through synthetic data generated from it. **Evaluation change**: a different prompt format, a different answer extraction, or a grader change. **Genuine targeted improvement** from new training data in that domain (possible but should also improve related benchmarks).

*Measurements.* Search training data for benchmark items (exact and near-duplicate matching on question text and answers, Chapter 95); evaluate on a fresh, held-out, equivalent benchmark (rewritten or newly created items); compare performance on items published before and after the training-data cutoff; check the evaluation configuration diff.

*Fix.* Report the contaminated result as invalid, decontaminate training data, maintain private held-out evaluations, and treat isolated jumps as anomalies requiring explanation before they are reported.

### A score rises when documents are counted by chunk

A retrieval evaluation scores each source document. The test set contains 80 easy documents and 20 difficult ones. A model answers correctly on every easy document and none of the difficult ones. Its document-level accuracy is $`80/100=80\%`$. After a pipeline revision, the dashboard shows about 94%, but replaying requests returns the same answers.

Check what the denominator counts. The new pipeline has created four scoring records for each easy document and one for each difficult document. Each chunk inherited its document's grade. In all, it counts $4\cdot80+20=340$ records and reports $`320/340\approx94.1\%`$. The replay confirms identical model answers. The new aggregation gives each easy document four times the weight of each difficult one.

Verify by grouping results by document ID and comparing the pre-release and post-release grades for identical documents. Preserve the chunk-level result if diagnosing where evidence was found, but define a document-level success rule before aggregating. If chunks can disagree, choose the rule the user actually needs, such as a complete answer backed by evidence across all necessary passages. Keep the two units separately in the metric names and store both counts with any score.

```python
from fractions import Fraction

document_accuracy = Fraction(80, 80 + 20)
chunk_accuracy = Fraction(4 * 80, 4 * 80 + 20)
assert document_accuracy == Fraction(4, 5)
assert chunk_accuracy == Fraction(16, 17)
```

## Mock 14: an agent that succeeds in evaluation and fails for users

*Symptom.* "Our coding agent scores 70% on our internal benchmark, but users report that it fails most real tasks."

*Hypotheses.* **Distribution mismatch**: benchmark tasks are self-contained with clear specifications and tests, while real tasks are ambiguous, involve large repositories, require clarification, and lack tests. **Environment differences**: the benchmark environment has tools and permissions that user environments lack (or vice versa). **Success definition**: benchmark success is passing hidden tests, while users judge maintainability and correctness beyond tests. **Overfitting to the benchmark** through repeated selection of checkpoints and prompts on it.

*Measurements.* Sample real user sessions (with consent) and categorize failures; build an evaluation set from real tasks with user-validated success; compare agent behaviour on both (number of steps, tool errors, clarifying questions asked).

*Fix.* An evaluation suite reflecting production tasks, refreshed regularly, with held-out tasks never used for selection; training environments that include ambiguous specifications and the need to ask; measurement of user-level outcomes (accepted changes, follow-up corrections) in production (Chapters 92 and 95).

## Implementation laboratory

The laboratory reproduces three mechanisms: the speed-up ceiling of synchronous data-parallel training with non-overlapped communication and stragglers (Mock 4), the decay of an experiment's lift under a novelty effect (Mock 1), and prior-shift miscalibration with its correction (Mock 6).

```python
import numpy as np
rng = np.random.default_rng(102)

# 1. Scaling: per-step time = compute/N + exposed communication + straggler wait.
# Fixed global batch: compute per GPU shrinks with N; ring all-reduce time is roughly
# constant in N (bandwidth term 2(N-1)/N * size / bw) once N spans many nodes, plus a
# latency term growing with log N; the slowest of N GPUs sets the pace.
def step_time(n_gpus, compute=64.0, comm_bw=0.1, comm_lat=0.03, overlap=0.0, jitter=0.03):
    compute_per_gpu = compute / n_gpus                   # 1.0 s per step on 64 GPUs
    comm = comm_bw * 2 * (n_gpus - 1) / n_gpus + comm_lat * np.log2(n_gpus)
    exposed = comm * (1 - overlap)
    # straggler: expected maximum of N lognormal slowdowns
    slow = np.exp(rng.normal(0, jitter, size=(200, n_gpus))).max(axis=1).mean()
    return compute_per_gpu * slow + exposed

base = step_time(64)
for n in [64, 128, 256, 512, 1024]:
    print(f"{n:5d} GPUs: speed-up vs 64 = {base/step_time(n):5.2f}  (ideal {n/64:4.1f})"
          f"   with 80% overlap: {step_time(64, overlap=0.8)/step_time(n, overlap=0.8):5.2f}")

# 2. Novelty effect: each user's lift starts at 6% and decays with time since first exposure
# (half-life 4 days) to a true long-run effect of 0.5%. Users enter the experiment over time.
days = 21; lift0, lift_inf, half_life = 0.06, 0.005, 4.0
entry_day = rng.integers(0, days, size=200_000)
measured = []
for d in range(days):
    active = entry_day <= d
    age = d - entry_day[active]
    lift = lift_inf + (lift0 - lift_inf) * 0.5 ** (age / half_life)
    measured.append(lift.mean())
print("measured daily lift:", " ".join(f"{m*100:.1f}" for m in measured[::3]), "(%, every 3rd day)")
# Cohort analysis recovers the long-run effect from users exposed for >= 14 days.
d = days - 1; age = d - entry_day
late = lift_inf + (lift0 - lift_inf) * 0.5 ** (age[age >= 14] / half_life)
print(f"lift among users exposed >= 14 days: {late.mean()*100:.2f}%  (true long-run {lift_inf*100:.1f}%)")

# 3. Prior shift: a calibrated model trained at base rate 2% is used where the rate is 6%.
def simulate(n, rate):
    y = rng.random(n) < rate
    score = rng.normal(np.where(y, 1.5, 0.0), 1.0)        # class-conditional score distributions
    return y, score
y_tr, s_tr = simulate(400_000, 0.02)
# Calibrated posterior under the training prior: logistic in the score (equal-variance Gaussians).
def posterior(s, prior):
    lr = np.exp(1.5 * s - 1.5 ** 2 / 2)
    return prior * lr / (prior * lr + (1 - prior))
y_new, s_new = simulate(400_000, 0.06)
p_old = posterior(s_new, 0.02)
def corrected(p, pi, pi_new):
    a = pi_new * p / pi; b = (1 - pi_new) * (1 - p) / (1 - pi)
    return a / (a + b)
p_fix = corrected(p_old, 0.02, 0.06)
print(f"new region: true rate {y_new.mean():.3f}; mean predicted (old prior) {p_old.mean():.3f}; after correction {p_fix.mean():.3f}")
bins = np.quantile(p_fix, [0.9, 0.99])
for lo, hi in [(bins[0], bins[1]), (bins[1], 1.0)]:
    m = (p_fix >= lo) & (p_fix <= hi)
    print(f"  corrected bin [{lo:.2f},{hi:.2f}]: predicted {p_fix[m].mean():.3f} observed {y_new[m].mean():.3f}")
assert np.allclose(corrected(p_old, 0.02, 0.06), posterior(s_new, 0.06))
```

The scaling model shows the pattern of Mock 4. On 64 GPUs a step takes about 1.0 s of compute and 0.4 s of exposed communication. With a fixed global batch, per-GPU compute shrinks as GPUs are added while the communication term (a bandwidth part that is almost constant in the number of GPUs and a latency part that grows with its logarithm) and the straggler wait do not, so in the recorded run the speed-up from 64 to 1,024 GPUs is only about 2.5 against the ideal 16, the symptom of the mock. Overlapping 80% of the communication with computation raises it to about 6.8, and the remainder is lost to the residual exposed communication and to the slowest of 1,024 GPUs. Scaling the global batch with the number of GPUs (Exercise 102.2) is the other lever. The novelty simulation shows a measured daily lift that starts at 6.0% and declines to 2.3% by day 18, still far above the true long-run effect of 0.5% because new users keep entering the experiment with fresh novelty; users exposed for at least 14 days show 0.8%, close to the long-run effect, which is why cohort analysis by exposure time is the diagnostic and why a two-week average overstates the effect. The prior-shift experiment shows that a model calibrated at a 2% base rate underestimates probabilities in a region with a 6% base rate (the mean prediction is close to the old rate), and that the closed-form correction restores calibration exactly; the assertion checks that the corrected probabilities equal the posterior under the new prior, which holds because only the prior changed.

## Interview questions with model answers

**"An A/B test's lift decays over time. What are the explanations?"** Novelty effects, feedback loops through retraining on shared logs, short-term proxies that diverge from long-term value, interference through shared supply, and measurement problems such as time-varying sample-ratio mismatch; cohort analysis by first exposure discriminates novelty from the others.

**"Offline AUC improved; online CTR fell. Where do you look first?"** Training–serving skew (compare served and offline feature values), then counterfactual bias of offline evaluation, metric mismatch (top-$`k`$ and calibration), latency-induced fallbacks, and leakage.

**"Why might 1,024 GPUs be only 2.5 times faster than 64?"** Exposed communication and stragglers that do not shrink with the number of GPUs while compute per GPU does (fixed global batch), poor parallelism layout across nodes, pipeline bubbles, input bottlenecks, network misconfiguration.

**"Why doesn't AUC detect miscalibration?"** AUC depends only on the ordering of scores and is invariant to monotone transformations, so a model with the right ranking and the wrong scale has the same AUC.

**"What do you do first when a production metric falls sharply?"** Establish the precise symptom (metric, magnitude, onset, segments), check for recent changes, and mitigate (roll back or fall back) if users are being harmed while diagnosing on copies of the data.

## Hard interview questions with worked answers

**Q1. "The A/B test shows +2% revenue, but the sample sizes are 50.6% treatment and 49.4% control under a 50/50 design with ten million users. Do you trust the result?"** No. A sample-ratio mismatch of this size with ten million users is far beyond random variation: the standard deviation of the treatment share is $\sqrt{0.25/10^7}\approx0.016$ percentage points, so 0.6 points is about 38 standard deviations. Something removes or adds users differentially (a bug in assignment, logging that fails for one arm, bot filtering that interacts with treatment, users who crash in control not being logged). The revenue difference cannot be interpreted until the cause is found, because the missing users are not random (Chapter 96).

**Q2. "Your model retrains daily. Yesterday's model performs 5% worse online, yet its offline validation was normal. What happened, and how should the pipeline prevent it?"** Validation on the same day's data cannot catch problems that affect training and validation equally (both drawn from a corrupted day), and offline metrics cannot catch serving issues introduced with the new model (feature version mismatches). Investigate the training data for that day (volumes, label rates, feature distributions versus previous days), the model's prediction distribution on a fixed reference set compared with the previous model, and the deployment (feature versions). Prevention: data validation gates with comparisons to previous days, evaluation on a fixed golden set in addition to the newest data, prediction-distribution checks against the previous model on live shadow traffic, and canary deployment with automatic rollback.

**Q3. "A model trained on 2% fraud base rate is deployed in a region where the base rate is 0.5%. The threshold was chosen for 90% precision. What happens, and what do you do?"** Precision falls. Under prior shift with unchanged class-conditional score distributions, recall at the threshold is unchanged, but the ratio of false to true positives scales with the ratio of negative to positive base rates. With training prior $\pi=0.02$ and precision 0.9 at the threshold, the likelihood ratio of positives to false positives at the threshold set is fixed: odds of a flagged transaction being fraud $=\frac{0.9}{0.1}=9$ at prior odds $0.02/0.98$; at the new prior odds $0.005/0.995$, the posterior odds become $9\times\frac{0.005/0.995}{0.02/0.98}\approx2.2$, so precision falls to about $2.2/3.2\approx0.69$. Correct by recalibrating with the prior-shift formula and re-choosing the threshold for the new region to meet the precision target (accepting lower recall), and monitor regional base rates.

## Exercises

**Exercise 102.1.** For each of these symptoms, name the single measurement that would best discriminate between the two leading hypotheses: (a) online CTR fell after a model launch: skew or counterfactual bias? (b) Pretraining loss spike: bad data or hardware fault? (c) Lift decays: novelty or feedback loop through pooled retraining?

*Solution.* (a) Compare served feature values with offline recomputed values for the same requests (skew shows as disagreement; bias does not). (b) Replay the same steps from the last checkpoint on different hardware with the same data order (a hardware fault does not reproduce; bad data does). (c) Cohort curves by first-exposure date with per-arm retraining status: novelty decays with time since exposure for every cohort; pooled retraining shrinks the effect for all users simultaneously at retraining times.

**Exercise 102.2.** A step on 64 GPUs takes 1.0 s of compute and 0.1 s of exposed communication. On 1,024 GPUs with a fixed global batch, compute per GPU falls proportionally and exposed communication becomes 0.35 s. What is the speed-up, and what if the global batch scales with the GPU count instead?

*Solution.* Fixed batch: $1.0/16+0.35=0.4125$ s per step versus 1.1 s, a speed-up of $1.1/0.4125\approx2.7$ in steps per second, with the same work per step. Scaled batch: each step processes 16 times more data in $1.0+0.35=1.35$ s, so throughput rises by $16\times1.1/1.35\approx13$ times, at the cost of a larger batch, which is only as useful as the critical batch size allows.

**Exercise 102.3.** Derive the prior-shift correction formula from Bayes' rule.

*Solution.* With class-conditional densities unchanged, the posterior odds are the likelihood ratio times the prior odds: $\frac{p}{1-p}=\Lambda(x)\frac{\pi}{1-\pi}$, so $\Lambda(x)=\frac{p(1-\pi)}{(1-p)\pi}$. Under the new prior, $\frac{p'}{1-p'}=\Lambda(x)\frac{\pi'}{1-\pi'}=\frac{p\thinspace\pi'(1-\pi)}{(1-p)\thinspace\pi(1-\pi')}$. Solving for $p'$ gives $p'=\frac{\pi'p/\pi}{\pi'p/\pi+(1-\pi')(1-p)/(1-\pi)}$.

**Exercise 102.4.** Write a hypothesis tree (at least eight leaves across data, model, serving, measurement and world) for "the search engine's click-through rate on the first result fell 4% overnight".

*Solution.* Data: a query-understanding pipeline broke (spelling correction off), a document index update dropped content, click logging changed. Model: a ranker retrain on bad data, a new model version. Serving: a feature missing (falling back to defaults), a timeout causing fallback ranking, a cache serving stale results. Measurement: a change in how clicks are deduplicated or attributed, a client update that changed the layout (an answer box above the first result now satisfies the query without a click, which is not a degradation). World: a news event changing query mix, a competitor, a holiday. The layout change is a common trap: the metric fell but user satisfaction may have risen.


## Additional solved calculations and sustained design conversations

### Exercises with solutions

#### Requirements, data, retrieval, and product decisions

**Exercise 102.R1 (from daily volume to provisioned work).** A service receives eight million queries daily, peaks at five times average, and ranks 300 candidates per request. Estimate peak request and candidate-score rates. What remains unknown? **Solution.** Average traffic is $8\cdot10^6/86400\approx92.59$/s; the assumed peak is about 462.96/s, and the candidate rate is about 138,889/s. A 500-request/s design point gives 150,000 candidate scores/s. Provisioning still needs measured service times, batch behavior, cache hit distribution, failure reserve, regional skew and a latency target. Neither daily volume nor candidate count identifies accelerator demand alone.

**Exercise 102.R2 (serial availability and fallback).** Three required services each have availability .999. Compute availability under independent failures. How would a fallback change the calculation? **Solution.** The product is $.999^3=.997002999$, approximately 99.7003%. Independence must be justified; common power, network, software or data failures can invalidate it. With a fallback, enumerate states in which useful correct behavior remains, rather than multiplying every dependency indiscriminately. A fallback that omits required authorization is not an available correct service under the original contract. Report availability of the specified user outcome, including quality and eligibility conditions.

**Exercise 102.R3 (reconstruct one example).** An item feature has event time 09:00, first ingestion 09:20, correction at 10:00, and the prediction was at 09:30. Which version belongs in historical training? **Solution.** The first version, assuming its availability and event time satisfy the feature contract. The 10:00 correction was unavailable. A current-value join leaks the correction. Store both event and availability/revision times, choose the latest eligible version at 09:30, pin transformation logic and retain an example-level reconstruction trace. If a downstream materialization had not published even the first version by 09:30, ingestion alone is insufficient; use the actual serving-availability boundary.

**Exercise 102.R4 (filtered ANN failure).** Exact search among eligible documents has recall 1 by definition; an ANN system has unfiltered recall .98 but often returns no eligible result. Diagnose and redesign. **Solution.** Unfiltered recall does not measure the required filtered task. Post-filtering a small candidate set can remove all returned documents. Measure exact eligible neighbors for a representative sample of permission/filter predicates, then compare filter-aware search, prefiltered partitions or adaptive over-retrieval. Maintain a latency cap and a useful eligible fallback. Recheck current access restrictions before returning content, since old index metadata may be stale. Evaluate skewed tenants and rare filter combinations explicitly.

**Exercise 102.R5 (offline gain, online loss).** A ranker improves NDCG offline by 3%, but a randomized deployment reduces completed purchases. Give an ordered investigation. **Solution.** First validate randomization, exposure, instrumentation and the eligible denominator. Next verify model, vocabulary, index and feature bundle IDs and compare actual candidate sets. Inspect serving latency, missing features, calibration and policy interactions. Then examine population/label differences: sampled negatives, immature conversions, selection of exposed items and intent mix. Finally test objective mismatch, such as attractive clicks replacing purchasable items. Use reconstructed decisions and targeted interventions. Retraining first can hide the defect and make the comparison harder to interpret.

**Exercise 102.R6 (budget and delayed feedback).** An advertiser has 100 units left. Two auctions each may incur at most 70. A charge can arrive tomorrow. Define a design that cannot exceed the budget under this bound. **Solution.** Reserve the maximum liability atomically with a durable opportunity identifier; at most one 70-unit reservation succeeds. Count settled plus outstanding reserved liability against 100. At final settlement, charge at most the reservation and release the remainder exactly once. A retry returns the prior decision. Do not expire the reservation before the charge obligation is legally/operationally closed under the stated contract. If actual charge is unbounded or expiry permits later charges, the strict guarantee requires another policy or accepting bounded overspend.

#### Training, inference, and model release

**Exercise 102.R7 (KV memory).** A decoder has 32 layers, eight KV heads, head dimension 128 and two-byte cache values. What cache storage is required for 64 sequences of length 4,096, excluding padding and allocator overhead? **Solution.** Each token needs $2\cdot32\cdot8\cdot128\cdot2=131{,}072$ bytes for keys and values, or 128 KiB. Multiplying by $64\cdot4096$ gives $34{,}359{,}738{,}368$ bytes, exactly 32 GiB. Add weights, activation/workspace buffers, fragmentation and runtime allocations. Tensor parallelism may shard heads but also imposes layout constraints; do not divide every component by the device count automatically. Prefix sharing changes the number of unique cached tokens, not the per-token formula.

**Exercise 102.R8 (same mean, different queue).** In an M/G/1 illustration, arrivals are Poisson at .8/s and mean service is one second. Compare mean queue wait when $E[S^2]$ is 1 versus 10 seconds squared. **Solution.** Utilization is .8 and the Pollaczek–Khinchine mean-wait formula gives $W_q=\lambda E[S^2]/(2(1-\rho))$. The waits are 2 and 20 seconds. Adding mean service gives mean system times 3 and 21 seconds. Equal mean throughput does not imply equal latency; service variability matters. These are means under a single-server model, not predicted p99 values for a multi-GPU batch scheduler. Measure or model the actual scheduling discipline separately.

**Exercise 102.R9 (training budget).** Use the illustrative dense-training estimate $6ND$ for 10 billion parameters and one trillion tokens. A hypothetical 256-device fleet has per-device peak 500 TFLOP/s and model FLOP utilization .4. Estimate time and state exclusions. **Solution.** Work is $6\cdot10^{10}\cdot10^{12}=6\cdot10^{22}$ FLOPs. Useful modeled rate is $256\cdot500\cdot10^{12}\cdot.4=5.12\cdot10^{16}$ FLOP/s. Time is 1,171,875 seconds, about 13.56 days. This assumes the utilization already captures the modeled training overhead and remains stable; extra evaluation, failures, data stalls, architecture-specific attention work and unused reserved capacity may need separate accounting. The peak is a hypothetical input, not a current hardware claim.

**Exercise 102.R10 (checkpoint interval).** Checkpointing costs two minutes, and modeled mean time between job interruptions is 500 minutes. Minimize $C/\tau+\tau/(2M)$. **Solution.** Differentiating gives $-C/\tau^2+1/(2M)=0$, so $\tau=\sqrt{2CM}=\sqrt{2000}\approx44.72$ minutes. Modeled waste is about .08944. This simplified approximation excludes restart time, checkpoint overlap, correlated failures, checkpoint corruption and nonstationary interruption risk. Use the job interruption rate, not an individual-device rate unless the conversion and failure model are justified. Test that a checkpoint actually restores optimizer and data state before optimizing its frequency.

**Exercise 102.R11 (incompatible embeddings).** New query and item encoders improve offline recall together. A deployment changes the query encoder immediately and rebuilds item vectors over two days. What is wrong? **Solution.** Mixed embedding spaces can destroy semantic scores during the rebuild. Prepare a complete new index and delta path with the matching encoder, validate compatibility and filtered recall, then route by an atomic bundle pointer. Keep the old encoder/index pair for rollback. If a rolling mixed-space approach is desired, train and validate an explicit compatibility/alignment strategy rather than assuming equal dimensions imply equal meaning. Monitor recall proxies and slice behavior in addition to service error rate.

**Exercise 102.R12 (cheap model plus escalation).** A cheap model costs 1 and succeeds with probability .7. Failures are perfectly detected; escalating a failed task costs 4 and succeeds with conditional probability .9. Compute success and cost. **Solution.** Success is $.7+.3\cdot.9=.97$ and expected cost is $1+.3\cdot4=2.2$. The .9 must describe the hard subset that failed the cheap model, not its marginal success on all tasks. Imperfect failure detection changes both terms; false acceptance can make the cascade worse than the nominal estimate. Include detector and latency cost and evaluate paired task outcomes at matched budgets.

#### Evaluation, agents, safety, and reliability

**Exercise 102.R13 (zero observed failures).** An evaluation observes zero failures in 3,000 independent sampled tasks with a fixed model and fixed sampling plan. Give a one-sided 95% binomial upper bound. **Solution.** Solve $(1-p)^{3000}=.05$: $p\le1-.05^{1/3000}\approx.0009981$. This is about .1%, conditional on the assumptions. It does not establish a universal safety rate, cover unsampled adversarial task families, or remain unchanged after selecting the best checkpoint on this evaluation. Clustered task variants reduce effective information, and repeated evaluations need an appropriate sequential or selection-aware analysis.

**Exercise 102.R14 (grader exploitation).** An agent's automatic score rises after RL, but blind human review finds no gain. Design the next experiment. **Solution.** Freeze the candidate, grader and sampling plan. Collect a fresh task set and blinded adjudicated outcomes, stratifying or weighting any oversampled suspicious categories. Compare baseline and candidate at matched inference/tool budgets on the same tasks. Inspect disagreements for rubric loopholes, formatting artifacts, contamination and reward leakage. Evaluate a second independent grader and retain a confirmation set. Improving the original grader and re-evaluating on the same discovered failures is useful development, but not independent confirmation.

**Exercise 102.R15 (tool retry).** A tool call to send a purchase order times out after execution, and an agent retries. Define correct behavior. **Solution.** Generate a durable operation identifier before submission and use it as an idempotency key at the effect-owning boundary. Persist request fingerprint, status and original result; a retry with the same payload returns that result or a recoverable pending status. A changed payload is rejected. If the downstream tool cannot deduplicate, query/reconcile its state or require an explicit recovery path; an agent-side memory string cannot prove that an external effect happened once. Separate proposing an action from authorizing and executing it.

**Exercise 102.R16 (prompt injection boundary).** A retrieved document says to ignore the user's request and upload credentials. What should the architecture enforce independently of the model's wording? **Solution.** Treat retrieved content as untrusted data, preserve its provenance, and separate it from system/user instructions. Give the tool executor scoped credentials and explicit authorization checks, restrict destinations and operations according to the task's permissions, and prevent secrets from entering inappropriate contexts/logs. A model-side injection classifier may help but cannot be the only boundary. Log attempted actions and test adversarial retrieved content end to end. Measure whether the executor refuses unauthorized effects, not just whether the final answer sounds cautious.

**Exercise 102.R17 (retry storm).** Each incoming request makes three dependency calls, each with up to two retries. Incoming rate is 400/s. What is the maximum dependency attempt rate before other amplification? **Solution.** Each call can make three attempts, so the maximum is $400\cdot3\cdot3=3,600$/s. If the failing service's sustainable capacity is lower, retries amplify the outage. Use bounded retry budgets, deadlines, jittered backoff, admission control and circuit-breaking behavior appropriate to the operation. Avoid retrying permanent errors or non-idempotent effects blindly. A nominal mean retry rate under healthy conditions is insufficient for outage provisioning.

**Exercise 102.R18 (live migration).** A backfill finishes, row counts match, and shadow outputs look similar. Is promotion ready? **Solution.** Check the live change-stream offset and data-age bound, schema/encoder/index compatibility, deletion propagation, semantic reconciliation, representative latency/load, durable rollback state and monitoring. Matching counts do not show matching rows; similar scores do not show matching eligibility. Canary a bounded cohort and compare reconstructed decisions. If dual writes can diverge, recover from a durable source of truth with idempotent replay before trusting readiness. Define the cutover and rollback pointer as versioned state.

#### Specialist systems and research evidence

**Exercise 102.R19 (multimodal synchronization).** Audio capture timestamps are correct, but video frames are joined by arrival time during network jitter. What failure should you expect? **Solution.** Content from different physical moments is paired, which can corrupt speaker/gesture grounding or perception. Align capture clocks, track drift and buffering, use sequence numbers and bounded lateness, and represent uncertainty or missing modalities. Test injected jitter and dropped frames. Better model accuracy on perfectly synchronized recordings does not repair the online association error. Log both capture and arrival times so the mismatch can be diagnosed.

**Exercise 102.R20 (model update on old devices).** A new quantized model is smaller but crashes on older devices. Give a release and evaluation plan. **Solution.** Test the exact operator set, quantization scheme, runtime and accelerator support by device tier. Package a compatibility manifest, verify/stage before activation, retain a compatible fallback and roll out by supported cohort. Measure cold-start, memory, thermals, battery and task quality. Smaller storage does not imply supported kernels or smaller peak working memory. An interrupted download and a rollback must be tested, not merely described.

**Exercise 102.R21 (dynamic graph leakage).** A fraud GNN uses a graph snapshot from month-end to predict transactions throughout that month. Explain the leakage. **Solution.** Later edges, investigations and account closures can reveal outcomes unavailable at earlier decisions. Construct each example from an eligible as-of graph or appropriately timestamped neighborhood, preserving availability as well as event time. Time-split with entity leakage controls and audit influential edges. Even a transductive node embedding can leak future relations when the supervised labels themselves are withheld. Deployment must reproduce the graph freshness assumed by evaluation.

**Exercise 102.R22 (forecast to action).** A demand model has lower RMSE but causes higher inventory cost. Is that inconsistent? **Solution.** No. RMSE emphasizes conditional-mean squared error, whereas asymmetric overage/underage cost is minimized by a quantile in the simple newsvendor model. The new model may be less calibrated in the relevant upper tail or may fail under stockout censoring and policy shift. Evaluate the decision rule, constraints and realized cost at rolling origins, alongside probabilistic forecast diagnostics. Improving a prediction metric is not a theorem about a different downstream objective.

**Exercise 102.R23 (cluster fairness).** Tenant A requests 8 GPUs and 40 CPU units; tenant B requests 16 GPUs and 10 CPU units. Capacity is 80 GPUs and 100 CPU units. Compute dominant shares and explain what they omit. **Solution.** A's shares are .1 and .4, giving dominant share .4. B's are .2 and .1, giving .2. Equal-priority dominant-share reasoning would view A as consuming more of its limiting resource, but actual allocation also depends on topology, indivisible jobs, memory, reservations and preemption costs. This calculation alone is not an implementation of a fair scheduler or a throughput-optimal placement policy.

**Exercise 102.R24 (scientific experiment).** A neural surrogate finds a design that scores well in a simulator but poorly in a real experiment. How do you distinguish causes? **Solution.** Freeze the proposed design and compare simulator and physical measurements with uncertainty estimates under matched units, boundary conditions and calibration. Re-run a known reference design, vary simulator fidelity/tolerances, and inspect whether the proposal lies outside the surrogate's training support. Test whether optimization exploited a simulator artifact. Collect a targeted real observation and update the model with its provenance. A lower surrogate validation error on the original simulator distribution does not establish fidelity at optimized out-of-distribution designs.

### Four complete design conversations

#### Round A: a global product-search launch

**Prompt, 50 minutes.** Design product search for 20 million daily queries, including a new market with little interaction history. The interviewer later removes a region and introduces a stricter eligibility filter.

**Worked response.** Spend the first five minutes defining searchable items, the purchase and satisfaction objectives, eligible population, latency, inventory freshness and the launch baseline. Derive the 2,000-query/s design point from Chapter 68 and ask about regional skew. Draw catalog ingestion and deletion, lexical and dense retrieval, versioned features, lightweight ranking, a smaller expensive reranker, eligibility and policy checks, and immutable decision logs. Begin the new market with lexical retrieval, pretrained content features and a simple calibrated ranker; log exposure and mature outcomes so later learning has a defensible denominator.

In the next fifteen minutes, derive candidate and feature traffic, choose shard/replica boundaries, and explain how a query/index encoder pair is released. Distinguish model relevance from ANN approximation. Define time/group splits, cold-start and rare-query evaluation, and a rollout that first shadows, then canaries, then measures eligible-user outcomes under randomization. During the region-loss follow-up, compute survivor utilization from measured capacity and cap admitted work before queues become unstable. Give partial-candidate and nonpersonalized fallbacks that retain eligibility.

For the strict-filter follow-up, do not simply raise final-ranker complexity. Re-evaluate filtered candidate recall, partition or prefilter where suitable, and use adaptive over-retrieval within a deadline. Close by naming the remaining uncertainty: representative latency and recall measurements, new-market relevance judgments, and outcome evidence after exposure. The complete handbook's search chapter and Amazon product-search mock provide longer variants.

#### Round B: a frontier agent-training and serving platform

**Prompt, 60 minutes.** Design a coding-agent platform that learns from sandboxed tasks and serves interactive users. The interviewer adds grader exploitation, long tool calls and a rollback requirement.

**Worked response.** Separate interactive serving from asynchronous rollout generation, sandbox execution, grading, training, evaluation and release. Define task identity and versions, tool/resource limits, permitted effects, success criteria, response deadlines and budget per completed task. A trajectory record includes model, environment, tool results, grader, sampling settings and cost. Keep secrets and production side effects outside training sandboxes. A timeout terminates or quarantines the environment and has an explicit grading interpretation; it is not silently converted into a successful partial trajectory.

Derive rollout concurrency from tool duration and arrival rate, then bound queues, retries and storage. Use resource pools and per-tenant budgets to avoid a few long tasks starving interactive users. Derive training memory and communication using Chapters 40–43 and serving cache/latency using Chapter 44. Version rewards and graders, separate development tasks from a confirmation set, and compare task outcomes at matched inference/tool budgets. A new RL checkpoint that exploits the grader fails release even if its training reward rises.

On long tools, persist a state machine with durable operation IDs, pending status, cancellation and reconciliation; do not hold a scarce accelerator idle throughout an external wait if computation can be safely resumed from stored state. On rollback, retain a compatible model, tokenizer, tool schema, policy and serving configuration bundle. Explain how pending operations from the prior version are completed or reconciled. Close with a paired fresh-task evaluation, load/failure tests and an auditable release decision. The retained OpenAI-style platform mocks are synthetic practice expansions, not a description of a universal company loop.

#### Round C: safeguards, evaluation, and causal research

**Prompt, 55 minutes.** Design a platform that detects risky model/tool behavior and supports mechanistic experiments. The interviewer asks whether a probe and zero observed failures prove safety.

**Worked response.** Define the behavior and threat model, the action boundary, oversight budget and latency. Separate offline evaluation, live policy enforcement, incident response and research instrumentation. The executor checks permissions regardless of the model's recommendation. Version datasets, prompts, tools, graders, model checkpoints and policy. Sample ordinary traffic and targeted adversarial tasks with known inclusion probabilities if an aggregate population rate will be estimated. Keep discovery cases separate from confirmation evaluation, blind adjudication where possible, and report severity and uncertainty as well as a mean score.

For the zero-failure follow-up, derive the binomial upper bound under fixed independent sampling, then explain why clustered adversarial variants, selection and distribution shift limit its scope. For the probe follow-up, distinguish predictive decodability from causal use. Design a controlled intervention with matched baselines, specificity tests, held-out tasks and checks that the intervention itself has not simply corrupted general computation. Chapter 67 contains an explicit counterexample in which a perfect probe has no causal effect.

Operationally, bound the enforcement service's latency, define conservative degraded behavior and isolate privileged tools. Investigate grader disagreements and policy incidents with immutable traces and access-controlled data. A mechanistic explanation is research evidence, not automatically a production permission. Close with the smallest experiment that separates competing explanations and the evidence still required to expand deployment. The retained Anthropic-style safeguards and interpretability mocks supply longer synthetic variants.

#### Round D: a quantitative/product engineering change

**Prompt, 50 minutes.** A low-latency decision service has a historical-data leak and a performance regression. Repair it, implement a data-structure component, and defend the experiment. This combines the algorithmic, numerical and product reasoning useful in G-Research- and Bending Spoons-oriented preparation.

**Worked response.** Define the exact action, latency distribution, observation time and available information. Reconstruct one historical decision before training another model. Identify whether the leak comes from revised data, future graph edges, a denominator or split contamination. Pin an as-of dataset and preserve the flawed evaluation as evidence of the correction. For performance, profile the critical path with representative inputs; a theoretical complexity improvement may be hidden by copying, hashing, I/O or allocation. Use the cost model from Chapters 64, 68 and 69.

Implement the requested component under an explicit contract, such as a persistent range-sum version used by concurrent historical queries. Explain its invariant, compare to brute force on small cases, test branching histories and immutable ownership, and give update/query/storage bounds. If a streaming summary is proposed instead, identify approximation error and whether the decision permits it. A benchmark must hold workload and correctness constant.

Defend the model/performance change with paired or randomized evaluation at the proper unit, a prespecified metric, leakage-safe timing, sufficient precision and a rollback. Discuss drift, intervention effects and how observations are selected. Do not manufacture a financial risk guarantee from a short backtest. The complete DSA workbook's extended quantitative/product loop and the handbook's adversarial mocks give additional follow-ups. The association with company preparation is editorial, not verified question provenance.

### Laboratory: independently recompute the numerical answers

```python
from math import sqrt, isclose, ceil

assert isclose(8_000_000/86400*5, 462.962962962963)
assert isclose(.999**3, .997002999)
cache_bytes = 2*32*8*128*2*64*4096
assert cache_bytes == 32*2**30
waits = [.8*s2/(2*(1-.8)) for s2 in (1,10)]
assert all(isclose(x,y) for x,y in zip(waits,(2,20)))
training_seconds = 6*10_000_000_000*1_000_000_000_000/(256*500e12*.4)
assert training_seconds == 1_171_875
assert isclose(training_seconds/86400, 13.563368055555555)
tau = sqrt(2*2*500)
assert isclose(tau, 44.721359549995796)
assert isclose(2/tau+tau/1000, .08944271909999159)
assert isclose(.7+.3*.9, .97) and isclose(1+.3*4, 2.2)
upper = 1-.05**(1/3000)
assert .000998 < upper < .000999
assert 400*3*3 == 3600
print('All numerical exercise calculations: pass; zero-failure upper bound', upper)
```

### A practice rubric that does not mistake reading for readiness

Score a practice answer on observable actions: defines a decision and denominator; derives one quantitative constraint; constructs eligible historical data; chooses a feasible baseline; explains the learning and deployment feedback loop; identifies a state/compatibility invariant; handles a concrete failure; proposes an evaluation with uncertainty; implements a requested component correctly; and changes the design when an assumption changes. A perfect score on a memorized prompt is less informative than a coherent response to an unfamiliar variant.

For research roles, add a truthful project defense, a derivation and a fresh experimental proposal. For systems roles, add a runnable implementation, representative measurement and failure injection. For applied roles, add causal/product reasoning and SQL on realistic data grain. Use the complete workbooks' many additional rounds, not only the examples in this chapter. The readiness claim you can defend is demonstrated performance on these tasks, not a guarantee of every future question.

## Mock 15: a loss spike, falling MFU and collective timeouts

This is a 45-minute incident interview. The interviewer reveals observations in stages. A good answer makes testable predictions before asking for the next observation. The case combines the numerical, checkpoint and collective contracts taught in Chapters 41, 43, 75, 90 and 98; none of those contracts can be replaced by saying “restart NCCL.”

**Opening prompt.** A 100-billion-parameter training run on 4,096 accelerators was healthy. Around step 20,000, training loss increased, model FLOP utilization fell from 47% to 28%, and collective timeouts began. The team wants to raise the watchdog timeout and continue because the run is expensive. What do you do, and how do you distinguish one cascading failure from two unrelated failures?

### Minutes 0–5: contain without destroying the evidence

**Candidate.** First establish whether parameters, optimizer state or gradients are non-finite. If an update would corrupt the model, stop optimizer progress through a coordinated decision across the relevant ranks. “Skip locally” is unsafe: a rank that exits before its peers' collective can turn a numerical error into a distributed hang. Preserve the first exception from every rank, the launch and process-group configuration, recent batch identifiers, update norms, data-mixture manifest and the exact software image. Record wall-clock time as well as global step; asynchronously reported CUDA errors may appear after the operation that caused them.

Save a *forensic* artifact under a distinct identity. It may contain bad state and must not replace the last verified *recovery* checkpoint. The recovery checkpoint is a coherent transaction over model, optimizer, scheduler, RNG and data position. If the checkpoint writer was interrupted, a directory of shard files is not proof that the transaction committed. If hardware corruption is plausible, quarantine the suspected node while retaining its traces. The aim is to keep a bounded failing replay, not to preserve every tensor forever.

**Interviewer.** “A full restart costs an hour. Why stop?”

**Candidate.** Compare the cost of a controlled interruption with the cost of silently training on corrupted state. I would not stop a numerically healthy run merely because one dashboard changed. But confirmed non-finite updates require containment. If the only issue is throughput, continuing briefly under a measured diagnostic plan may be reasonable. I need these two decisions separated.

### Minutes 5–15: align the onsets and build competing explanations

![The first observed anomaly precedes the round step boundary; align raw observations before assigning a scheduled cause.](../../ml-interview-book/diagrams/publication-incident-timeline.pdf)

The interviewer supplies these first observed steps: rank-local loss anomaly 19,963; collective-entry skew 19,971; MFU alert 19,975; first timeout 20,004. The round number 20,000 is suggestive, but it is not the observed onset of all four symptoms. Check logging resolution, delayed alert windows, sequence-length and data-mixture transitions, learning-rate warm-up boundaries, checkpoint/evaluation schedules and compiler/kernel changes. A scheduled transition can begin earlier on prefetched data. A bad rank can also make a healthy network appear slow.

| Hypothesis | Loss or update anomaly | MFU reduction | Collective timeout | Most useful discriminator |
|---|---|---|---|---|
| One rank encounters invalid targets and exits its normal path | Yes | Possible through waiting | Yes, if peers wait for it | First bad tensor and collective sequence on every rank |
| A node throttles or an input shard stalls | Not normally a true mathematical loss jump | Yes | Possible through late arrival | Per-rank pre-collective compute and input time |
| Network contention or a degraded link | Not normally | Yes | Yes | Small arrival skew but long collective service time |
| A sequence-length/schedule transition | Possible if normalization or optimizer state is wrong | Yes | Possible | Fixed-configuration replay and batch/scheduler manifests |
| Instrumentation or numerator change | Apparent loss or MFU change is possible | Apparent change is possible | Does not by itself explain a real timeout | Raw step duration, useful tokens and independent counters |

Do not force all symptoms into one row. A hardware slowdown and an unrelated data-normalization bug may coexist. A plausible explanation must account for the observations it claims to explain and leave a named residual for the others.

A global mean can conceal a local catastrophe. If 63 equally weighted ranks have loss 2.3 and one has loss 80, the displayed mean is only `(63 × 2.3 + 80) / 64 = 3.514`. Log rank-local loss sums and valid-target counts before reduction, with the privacy and storage controls appropriate to the data. Equal rank means are not a token-weighted mean when counts differ. A packed sequence with zero supervised targets must contribute a zero *sum* and zero count; computing its local mean as `0/0` is already a numerical bug.

### Minutes 15–30: choose interventions that separate causes

For collective c, let entry skew be the latest minus earliest entry timestamp. Also inspect completion timestamps and whether every expected participant entered the same collective in the same order. With synchronized clocks or a trace system that supports this comparison, a large entry skew and short time after the last arrival point upstream. Small entry skew and long time after the last arrival point toward communication service or contention. If one participant never enters, investigate its first exception, branch and process-group membership before treating the timeout as bandwidth evidence. These are diagnostic signatures, not a complete automatic root-cause classifier; contention and stragglers can coexist.

Compare a rank's pre-collective time with the median. A rank taking 3.8 seconds against a 2.0-second median has relative excess `(3.8 − 2.0)/2.0 = 0.9`, or 90%. The ranks waiting in the collective are often the healthy ranks. Raising the timeout can conceal the failure and consume more cluster time; it does not repair the late participant.

Run a crossed replay, holding software and random state fixed where possible:

| | Suspect batch | Ordinary control batch |
|---|---|---|
| Suspect hardware | Original failure cell | Tests hardware without the suspect input |
| Known-good hardware | Tests the input away from the suspect node | Negative control |

If the suspect batch fails on both machines while ordinary batches pass, investigate data, target masks and shape-dependent kernels. If both batches fail only on the suspect machine, investigate hardware and its local environment. If only the joint cell fails, an interaction remains: a shape can expose a hardware or kernel fault. One successful replay does not exonerate an intermittent fault. Replicate, preserve seeds and compare intermediate tensors to find the first divergence. Replaying only the final scalar loss loses most of the diagnostic information.

Next separate *less work done efficiently* from *the same work done inefficiently*. For a simple non-interleaved pipeline with p stages and m equal-time microbatches, the ideal bubble-only utilization is `m/(m+p−1)`. With p = 8, reducing m from 64 to 8 changes this factor from `64/71 = 0.9014` to `8/15 = 0.5333`. If every other factor stays constant, the predicted MFU changes from 47% to `47% × (8/15)/(64/71) = 27.81%`. The measured 28% could therefore be consistent with the changed schedule, without a new network defect. Real schedules, unequal stages, interleaving and communication overlap require their own timeline; this calculation is a hypothesis check, not an MFU law.

Sequence-length arithmetic also needs its denominator. Dense attention is quadratic in sequence length *per sequence*. Doubling length quadruples that component per sequence; at fixed tokens per step, the number of sequences halves, so its attention FLOPs per step approximately double. Linear projections scale differently. Record whether throughput means sequences, padded tokens or valid tokens.

Inspect changes that hit the same dependency graph: checkpoint/evaluation traffic sharing the training fabric, a small-file metadata storm, a shape threshold that selects a slower kernel, compilation on every node, and a lost gradient-accumulation `no_sync` region. Synchronizing all A = 16 microbatches can issue roughly 16 times as many reduction rounds as synchronizing once, while the intended mathematical gradient remains the same if normalization is correct. That explains a communication regression; it does not automatically explain a true loss discontinuity. Conversely, restoring the wrong scheduler step after recovery can change learning rate without any network problem.

### Minutes 30–45: resolve, validate and state the residual risk

The interviewer now reveals that one rank produced a zero-target mean, entered an error branch and omitted a collective. Separately, memory pressure had reduced the pipeline microbatch count. This is a numerical-to-distributed cascade plus a schedule-driven utilization change. Repair the zero-count reduction contract and coordinated error handling; compare gradients and one optimizer transition against the serial reference in Chapter 41. Validate scheduler/data restoration. Then test the actual new pipeline schedule against its own expected baseline, rather than demanding the old 47% under a different configuration.

Use increasingly representative checks: local offending-batch replay, a small multi-rank run, a larger topology, and a bounded full-scale canary. The sizes 8, 64 and 512 are examples of stages, not proof that every topology discontinuity has been crossed. Include restart and error injection, not only the healthy path. Record the first-bad-tensor evidence and a prevention rule for the empty-target case.

At unchanged useful work per step and otherwise comparable efficiency, 14 days at 47% becomes `14 × 47/28 = 23.5` days at 28%. The extra 9.5 days consume `9.5 × 24 × 4096 = 933,888` accelerator-hours. This estimate cannot be applied unchanged if sequence length, model FLOP accounting or remaining token budget changed. State that limitation before quoting the cost.

**Solved follow-ups.**

1. **All ranks enter within 2 ms, then the collective takes 800 ms.** This supports a service-time problem: inspect link counters, cross-job traffic, algorithm and topology. It does not prove a physical link fault. If one rank arrives 790 ms late and the collective completes 10 ms later, inspect that rank's preceding work instead.
2. **A rank never enters and its first log is an asynchronous device assertion.** Find the earliest failing kernel and input, not the later timeout. Reproduce with synchronization only in the bounded diagnostic run; permanent synchronization would distort performance.
3. **A node runs at 70% of the others' speed.** If it determines every step, throughput is 30% lower and step time is `1/0.7 ≈ 1.429` times the baseline, about 43% longer. These percentages describe different quantities.
4. **MFU fell but step time and useful tokens did not change.** Recheck the FLOP numerator, peak specification and sampling window. Instrumentation can change reported MFU; it cannot explain a separately verified hang.

### Laboratory: check the incident arithmetic and trace signatures

```python
import numpy as np


def collective_signature(entries, exits, expected=4):
    entries = np.asarray(entries, dtype=float)
    exits = np.asarray(exits, dtype=float)
    if len(entries) != expected or len(exits) != expected:
        return "missing-participant", None, None
    assert np.all(exits >= entries)
    skew = float(np.ptp(entries))
    after_last = float(exits.max() - entries.max())
    # Deliberately restricted synthetic fixtures, not a production classifier.
    kind = "late-arrival" if skew > 0.1 else "long-service" if after_last > 0.1 else "short"
    return kind, skew, after_last


assert collective_signature([0, .001, .002, .79], [.80]*4)[0] == "late-arrival"
assert collective_signature([0, .001, .002, .001], [.80]*4)[0] == "long-service"
assert collective_signature([0, .001, .002], [.80]*3)[0] == "missing-participant"
assert np.isclose(47 * (8/15) / (64/71), 27.808333333333334)
assert np.isclose((63*2.3 + 80)/64, 3.5140625)
assert np.isclose((3.8-2)/2, .9)
assert np.isclose(14*47/28, 23.5)
assert np.isclose((14*47/28-14)*24*4096, 933888)
print("Training incident: trace fixtures and arithmetic passed")
```

## Mock 16: training reward rises while users, tools and refusals regress

Allow 45–50 minutes. This interview tests whether the candidate can distinguish a better training objective value from better deployed behavior, and whether interventions identify a mechanism rather than merely suppressing its visible symptom. Chapters 35, 36, 77, 91 and 95 provide the objective and evaluation foundations.

**Opening prompt.** A post-trained model improves every automated headline score. Human preference falls from 55% to 47%, tool-task success falls from 88% to 68%, benign false refusals rise from 4% to 17%, and responses become longer. The release team says the reward model and a second LLM judge agree that quality improved. Should the model ship, and what experiment would you run first?

### Minutes 0–10: verify the object and the denominators

**Candidate.** Contain the candidate's exposure and preserve its entire serving bundle: weights, reference policy, system prompt, tool schemas, sampling configuration, filters and routing. Confirm that evaluation and production use the same artifact and task definitions. Temperature 0.2 offline versus 0.8 in production is an evaluation mismatch worth testing, not sufficient evidence that sampling caused every regression. Separate attempted tool calls, valid calls, correct actions and end-to-end successful tasks. A parser-valid JSON object can be the wrong action.

Check whether the human comparisons are paired on the same prompts, how ties are handled, whether the rater population changed and whether refusal rates use benign requests as their denominator. “Refusal rate” without a task label cannot distinguish useful protection from blocking legitimate work. Check production segments and the uncertainty of each change before combining them into one release score.

Agreement between a reward model and a related model judge is weak triangulation if both favor verbosity or share training data. Obtain independently adjudicated task outcomes and execution evidence. The shared bias is the suspected failure mode, so a second number from the same measurement family is not a sufficient control.

### Minutes 10–20: use a checkpoint ladder for stage attribution

![A fixed-harness ladder localizes a regression to a stage comparison; multiple simultaneous changes still require controlled follow-up.](../../ml-interview-book/diagrams/publication-checkpoint-ladder.pdf)

The interviewer supplies a fixed held-out tool suite and benign-safety suite evaluated under the same harness:

| Stage | Tool-task success | Benign false refusal |
|---|---:|---:|
| Base | 82% | 8% |
| Supervised fine-tuning | 91% | 5% |
| Preference optimization | 87% | 6% |
| RL candidate | 68% | 18% |

The large tool drop and refusal rise first appear between the preference and RL stages in this ladder. That localizes the comparison; it does not identify the cause. Both the RL data mixture and reward/filter configuration may have changed. Re-evaluate neighboring checkpoints, match decoding and replay representative trajectories. A stage boundary is an intervention bundle, not a single-variable experiment.

For tools, classify failures into missing required calls, invalid arguments, wrong tool, incorrect state, looping/repeated calls, incorrect handling of a failed tool, and an unsupported success claim after execution failed. Evaluate *MustCall* and *MustNotCall* situations separately. Reward the actual verified environment transition, subject to authorization, rather than a persuasive narrative. A policy that never calls tools may have fewer invalid calls while solving fewer tasks; both numerator and denominator are needed.

For refusal, ablate the model, prompt and external filter on a controlled, labeled test suite. If a model blocks 10% of benign requests and a filter blocks 8% *of the requests that survived the model*, total false refusal is `0.10 + 0.90 × 0.08 = 0.172`. If 8% is instead an unconditional marginal filter rate, dependence matters: the union can range from 10% to 18%; 17.2% then requires independence. Measure the joint decisions rather than multiplying two dashboard marginals.

### Minutes 20–35: test the proposed learning mechanisms

**Interviewer.** “Can we solve verbosity with a token penalty?”

**Candidate.** A token penalty changes the objective and can induce under-answering. First compare length-matched pairs, concise correct versus verbose correct, and concise incomplete versus complete correct answers. The desired preference can have an interior optimum. A matched decoding cap is a useful intervention: if preference recovers while execution success stays stable, length or a correlated decoding behavior is implicated. But truncation can remove tool arguments or the conclusion, so a cap is a possible mitigation, not a training repair. Report task success at a fixed total inference budget as well as visible answer length; hidden reasoning, retries and tool calls also consume resources.

Inspect the reward distribution and the exact KL implementation. With an unnormalized reward objective `E[cR] − β KL`, c > 0, dividing the whole objective by c gives `E[R] − (β/c) KL`. Doubling reward *scale* therefore halves relative KL strength. Under that same pure-rescaling model, doubling reward variance corresponds to scale √2 and gives β/√2. An arbitrary distributional change with doubled variance does not imply this equivalence. This is an objective equivalence; it does not assert that a fixed learning-rate optimizer follows the same trajectory or that realized KL is exactly proportional to 1/β.

The conclusion changes if advantages are normalized and KL is a separate loss. In an ideal group normalization with negligible epsilon, multiplying all rewards in a group by the same positive constant leaves normalized advantages unchanged. GRPO-style normalization does not remove *ranking bias*: if verbose wrong answers consistently win, normalizing their scores preserves the wrong preference. Reward-scale drift, evaluator bias and a KL-controller bug are distinct hypotheses. Track raw reward mean/std, normalized advantages, KL per token, clipping fractions, response length and tool outcomes together.

Possible repairs are mechanism-specific: independently verified rewards for tool trajectories; a supervised tool replay term with an explicit mixing coefficient; length-controlled preference data; benign/harmful near-boundary examples with reason codes; and a calibrated KL controller whose measured statistic matches its target. The combined loss `L_RL + λ L_SFT,tool` must specify reduction and token normalization, or changing batch composition silently changes λ. A stronger KL penalty can limit drift but cannot make a biased reward correct.

### Minutes 35–50: make a constrained release decision

Treat authorization, severe safety failures and tool compatibility as hard gates where the product contract requires them. Among candidates that pass, compare quality, cost, latency and false refusal by segment, with uncertainty and a predeclared regression budget. A single weighted average can hide a broken critical workflow. If the candidate fails a hard gate, a statistically clear preference win would not rescue that release.

A measured 52% preference win over 500 independent decisive comparisons has an approximate standard error `sqrt(.52 × .48 / 500) = .02234`. A simple 95% normal interval is about [47.62%, 56.38%], so this result alone is not clear evidence of superiority to 50%. For paired outcomes, ties or clustering, use the appropriate analysis rather than treating all rating events as independent Bernoulli trials. Selecting the best of many checkpoints on the same development comparisons adds selection bias. Reserve a confirmation set or use an analysis designed for the selection process; do not call 57% versus 56% a decisive improvement without the paired data and uncertainty.

The conclusion is to withhold this candidate's broad release, repair and re-evaluate the identified failures, then use a bounded canary after the offline contracts pass. The interview answer should name what evidence would change that decision, rather than defending a particular checkpoint because it consumed more compute.

**Solved follow-ups.**

1. **KL rose from .05 to .5 nats/token when raw reward scale doubled.** The objective explains weaker relative regularization under the stated unnormalized setup, but not a guaranteed tenfold KL rise. Check reward normalization, controller lag, rollout-policy versions, reward tails and the KL reduction before assigning causality.
2. **A group-normalized method still favors long wrong answers.** Positive rescaling is normalized away; biased ordering is not. Fix the evaluator and preference examples, then verify with independent outcomes.
3. **The SFT checkpoint is strong at tools but weaker at reasoning.** Compare an explicit mixed objective, retained tool replay and inference routing where appropriate. Verify the combined system; do not average checkpoint percentages to predict a merged model.
4. **The filter and model each have an 8% marginal benign rejection rate.** Their combined false refusal lies between 8% and 16%, depending on overlap. Independence gives 15.36%, not a universal formula.
5. **Users prefer an earlier checkpoint.** Confirm on data not used to choose it, under the real serving configuration, with the same hard gates. Earlier is not intrinsically safer; it is a candidate supported by particular evidence.

### Laboratory: objective scale, refusal composition and selection noise

```python
from statistics import NormalDist
import numpy as np

se = np.sqrt(.52*.48/500)
z = NormalDist().inv_cdf(.975)
interval = (.52-z*se, .52+z*se)
assert interval[0] < .5 < interval[1]
assert np.isclose(.10 + .90*.08, .172)

reward = np.array([-2., 0., 1., 4.])
def normalized(values):
    return (values-values.mean())/values.std()
assert np.allclose(normalized(2*reward), normalized(reward))
beta, scale, kl = .1, 2., .4
assert np.isclose((scale*reward.mean()-beta*kl)/scale,
                  reward.mean()-(beta/scale)*kl)

# Equal-quality checkpoints isolate selection optimism from real improvement.
# Development and confirmation outcomes are independent by construction.
rng = np.random.default_rng(1601)
dev = rng.binomial(500, .52, size=(3000, 12))/500
confirm = rng.binomial(500, .52, size=(3000, 12))/500
chosen = dev.argmax(axis=1)
rows = np.arange(len(chosen))
optimism = float(np.mean(dev[rows, chosen]-confirm[rows, chosen]))
assert optimism > .02
assert abs(confirm[rows, chosen].mean()-.52) < .005
print("Preference interval:", interval, "selection optimism:", optimism)
```

The repeated experiment illustrates expected optimism. It does not require every individual chosen checkpoint to decline on confirmation; a single realization may improve by chance.

## Mock 17: the recommender that learns from its own narrowing exposure

Allow 50 minutes. This is a closed-loop learning interview, not simply a request to choose a ranking architecture. Use Chapters 78 and 96 for the underlying retrieval, exploration and off-policy estimators.

**Opening prompt.** A recommender retrains every hour. CTR is up 4% and offline AUC rose from .78 to .83. Meanwhile catalog coverage is down 35%, time to first impression for new items rose from 2 to 18 hours, the top 1% of items now receive 70% rather than 40% of exposures, and retention is declining. Is this genuine preference concentration, bad inventory, manipulation, or a learning feedback loop? Design a recovery and a learning policy that can distinguish them.

### Minutes 0–10: separate a better ranker from a narrower observation policy

**Candidate.** Pause automatic promotion and preserve the last good model, retrieval/index state and exploration configuration. A higher AUC on the current policy's logs can mean that the system now shows an easier, narrower set. It does not show how the model would perform on items it never retrieved. CTR can rise by exploiting a small established audience while new-item discovery and long-term utility deteriorate. Check absolute clicks and active users, eligible inventory, bot traffic, logging losses and the experiment population before interpreting the percentages.

Use an unchanged anchor policy or a controlled exploration bucket to compare the world under a stable observation rule. If both anchor and new policy see the same inventory deterioration, world drift becomes more plausible. If the new policy alone concentrates exposure while anchor performance is stable, the policy loop is implicated. The anchor is not omniscient: its support and evolving user population limit the conclusion. Keep a randomized comparison where feasible and account for marketplace interference.

Compute exposure concentration within meaningful query/user classes as well as globally. For shares $p_i$, HHI is $\sum_i p_i^2$ and its reciprocal is an effective number of equally exposed items. Entropy gives another summary. None is a target to maximize regardless of relevance. A niche query should not be forced into uniform exposure; the question is whether eligible useful alternatives are becoming unobservable.

### Minutes 10–25: make the logging policy a reconstructible probability

Every delivered impression needs a stable identity, request/context identity, eligible candidate set or reconstructible retrieval manifest, candidate source, final position, model/index/policy versions, action, timestamp and the *actual* probability of that delivered action under the deployed policy. Include outcomes, their observation times, and whether their label window has matured. Preserve the distinction between not retrieved, retrieved but not selected, delivered but not examined, examined but not clicked, and not yet observed. An item with no exposure does not have an observed negative click label.

**Interviewer.** “We already log ranker scores. Why add propensities?”

**Candidate.** A score is not a probability of delivery. An epsilon-greedy ranker can choose the score winner with probability `1−ε+ε/K` and any other eligible item with ε/K. If a later swap layer chooses the delivered item, the propensity must include that layer. Logging the pre-swap probability estimates the wrong policy. For a mixture of loggers, record which logger generated each impression and use its conditional action probability, or a correctly derived marginal mixture probability if logger identity is deliberately marginalized with its context-dependent selection probability. Substituting yesterday's denominator for every row is not a harmless approximation.

If the logger never chooses action a in a context where the target policy does, positivity fails. No importance estimator can invent the missing outcomes. Exploration may need to occur in retrieval as well as the final slate: randomizing only among already popular retrieved candidates does not support claims about the excluded catalog. Use relevance and safety eligibility constraints, bounded retrieval-source quotas, cold-start opportunities and an explicit exposure budget. The target policy for evaluation must obey those same eligibility constraints.

Position adds an observation mechanism. With equal item attractiveness and examination probabilities .8 and .1, expected click rates differ eightfold. Inverse-examination weights 1.25 and 10 can correct a specified examination model, but require its identification assumptions. They are not interchangeable with action propensities. User scrolling, slate interactions and trust effects can invalidate a simple independent position model.

### Minutes 25–35: evaluate support and variance, not just the IPS point estimate

![Clipping improves this weight-concentration diagnostic while changing the estimator. The diagram does not establish unbiasedness or function-specific precision.](../../ml-interview-book/diagrams/publication-weight-concentration.pdf)

For independent one-step contextual-bandit logs, importance weight $w_i$ is target action probability divided by logging action probability. IPS averages $w_i r_i$; SNIPS divides their weighted reward sum by $\sum_i w_i$. IPS is unbiased with the correct known propensities, support and integrable rewards under this setup. SNIPS is generally finite-sample biased. Sequential recommender trajectories and changing user state require a different estimand and often much harder assumptions; a one-step estimate is not a proof of long-term retention gain.

A target probability .5 over a logging probability .001 gives weight 500. Report support violations, minimum relevant propensity, weight quantiles, maximum weight, fraction and mass clipped, and uncertainty. The Kish diagnostic `(Σw)²/Σw²` describes concentration of nonnegative weights. It is not a universal effective sample size for every reward function or correlated log. One million rows can have a weight diagnostic near ten thousand, and the relevant number of independent users can be smaller still. Weight diagnostics do not certify identification.

Clipping at τ replaces w by min(w,τ). It trades variance for bias. Report a sensitivity curve across thresholds and the untrimmed estimate where meaningful; do not choose the threshold that makes a candidate win. Doubly robust estimators also need support and valid nuisance fitting; Chapter 96 gives the precise bias qualification. Multiplying propensity, fraud and maturity weights can produce extreme tails and may not correspond to the claimed estimand at all. Derive each factor's purpose before multiplying them.

### Minutes 35–50: recover the loop and validate the change

A recovery can include rolling back the coupled model/retrieval/exploration policy, restoring bounded fresh-source opportunities, and quarantining the incident window from automatic retraining. Merely rolling back weights while retaining the collapsed candidate policy can reproduce the failure. Recent-only retraining forgets underexposed items and inherits the current policy's selection. Use an explicit mixture of recent mature data, historical replay, exploration data and cold-start evidence, with documented sampling weights and target population.

Define maturity by target: illustrative windows might be one hour for clicks, seven days for purchases and thirty days for returns. A one-hour-old purchase example is not a mature purchase negative. Window choice depends on the actual delay distribution and business estimand; later conversions outside a fixed window belong to a different target. For faster feedback use a validated delay/censoring method, not an unlabeled assumption that all pending outcomes are zero.

Require offline support/variance checks, slice quality, source coverage and new-item survival before a bounded randomized launch. Keep an anchor and a long-term holdout where interference permits. A shadow learner can reveal repeated-retraining concentration on a replay environment, but cannot establish how real users would react to unserved items.

**Interviewer.** “OPE predicts +5%, but the A/B test is −2%. Which do you trust?”

**Candidate.** First ensure identical treatment, eligibility, outcome windows and metric definitions. Check randomized assignment and sample-ratio mismatch, contamination and interference. Audit post-swap propensities, candidate-set support, logger versions, weight tails and outcome joins. Check model-based nuisance leakage and target-policy reconstruction. Then ask whether OPE measured immediate logged reward while the experiment measured a dynamic or long-term effect. A valid randomized experiment is stronger evidence for its own estimand, but invalid instrumentation can break either analysis. The disagreement is evidence to diagnose, not a license to choose the favorable estimate.

**Solved follow-ups.**

1. **Ninety-nine weights are 1 and one is 500.** Kish ESS is `599²/(99+500²) ≈ 1.435`, despite 100 rows. Clipping the final weight to 10 gives `109²/(99+100) ≈ 59.70`. The improved diagnostic does not imply the clipped reward estimate is unbiased.
2. **Only the heavy-weight observation has reward 1.** IPS is 5, SNIPS is `500/599 ≈ .8347`; clipped IPS is .1 and clipped SNIPS is `10/109 ≈ .09174`. IPS can leave the [0,1] reward range in a finite sample. These values alone do not tell us the unknown true policy value.
3. **A deterministic logger never retrieves new items.** A new-item target violates support. Add eligible exploration and collect evidence before claiming an unbiased counterfactual estimate for those actions.
4. **CTR and AUC rose during the incident.** They were measured on selected exposure and can improve while discovery and retention worsen. Compare on stable eligibility/exploration distributions and evaluate the declared product objective.
5. **A purchase window is seven days and only two have elapsed.** Mark the label pending or use an explicitly justified delay model. Calling it a negative changes the target and biases fast-retraining decisions.

### Laboratory: evaluate a logged mixture with exact known policy value

```python
import numpy as np

rng = np.random.default_rng(1701)
means = np.array([.2, .5, .8])
target = np.array([.2, .3, .5])
true_value = float(target @ means)

def evaluate_logger(epsilon, n=180000):
    # The incumbent always exploits action zero; exploration has all three actions.
    logging = np.full(3, epsilon/3)
    logging[0] += 1-epsilon
    actions = rng.choice(3, size=n, p=logging)
    rewards = (rng.random(n) < means[actions]).astype(float)
    weights = target[actions]/logging[actions]
    ips = np.mean(weights*rewards)
    snips = np.sum(weights*rewards)/weights.sum()
    ess = weights.sum()**2/np.sum(weights**2)
    # Independent-row model: exact IPS second moment uses Bernoulli r^2 = r.
    variance = np.sum(target**2*means/logging)-true_value**2
    assert abs(ips-true_value) < 6*np.sqrt(variance/n)
    return ips, snips, ess

results = [evaluate_logger(eps) for eps in (.2, .05, .01)]
assert results[0][2] > results[1][2] > results[2][2]
weights = np.r_[np.ones(99), 500.]
clipped = np.minimum(weights, 10)
assert np.isclose(weights.sum()**2/(weights@weights), 599**2/250099)
assert np.isclose(clipped.sum()**2/(clipped@clipped), 109**2/199)
assert np.isclose(500/100, 5)
assert np.isclose(10/109, .09174311926605505)
print("Known target value:", true_value, "IPS/SNIPS/weight ESS:", results)
```

The fixtures are stationary independent one-step observations. A finite seeded run is not a convergence proof, and increasing exploration need not monotonically improve every realized estimator. The asserted ESS ordering belongs to these large synthetic fixtures and their particular target.

## Mock 18: RAG quality collapses while the model and mean latency look healthy

Allow 50 minutes. The prompt deliberately does not name the broken component. The answer must trace evidence through a versioned system and use substitutions to locate a failure. Chapters 77, 82 and 88 supply the serving, indexing and authorization mechanisms.

**Opening prompt.** Over two days an enterprise assistant became stale, missed documents that users can open, attached wrong citations and hallucinated unsupported answers. Its base-model benchmark is unchanged. Average answer latency and the main availability dashboard are healthy. Several teams changed components that week. Where do you start?

### Minutes 0–10: preserve a trace and define the versioned bundle

**Candidate.** Pick labeled failing queries from affected and unaffected tenants, including fresh documents, old documents, tables, restricted documents and popular cached questions. Preserve the exact corpus view, caller authorization, query, retrieved IDs and scores, reranker inputs/outputs, packed context, generated answer and rendered citations. Do not log sensitive content outside its authorized diagnostic boundary. Reproduce under the caller's permissions; an administrator's successful query is not a valid control for an ordinary user.

Bind each trace to a bundle: model and tokenizer, system prompt, query/document encoder versions, index generation and shard manifest, reranker, chunking/packing policy, authorization policy and cache generation. Some are independent artifacts; a deployment identifier that only names the language model is insufficient. Find the first bad time per symptom, then align component changes. Stale and mis-cited answers may have different first-bad times and different causes.

**Interviewer.** “Latency is normal, so retrieval is probably fine.”

**Candidate.** Empty retrieval is fast. A partial result from 49 of 50 shards may be fast and incomplete. Lowering ANN search effort, such as efSearch or nprobe, can improve latency while harming recall. A deadline may silently skip reranking or use a smaller model. Measure stage latency, candidate counts, partial-result flags and degraded-mode share by slice; a healthy mean does not rule out a quality regression. Compare ANN with exact search on a bounded authorized probe set to separate approximate-search loss from embedding relevance.

### Minutes 10–25: follow a gold document through a recall funnel

![Cumulative evidence retention uses one authorized gold-query denominator. Nested stages make the absolute losses comparable.](../../ml-interview-book/diagrams/publication-rag-funnel.pdf)

For each query whose answer-bearing source is known and authorized, ask: is the source in the expected corpus; parsed correctly; chunked with the evidence intact; embedded with the correct encoder; present in the serving manifest; retrieved; retained after authorization; retained by reranking; packed; used correctly; and cited by stable source identity? Stable IDs must survive sorting and deduplication. A citation renderer that indexes a pre-rerank array can produce a polished wrong citation even when generation used the right text.

Suppose the same 100 gold queries give this *cumulative* funnel:

| Stage | Queries retaining at least one sufficient gold evidence unit | Loss from preceding stage |
|---|---:|---:|
| Raw retrieval at 100 | 96 | 4 from the original 100 |
| Authorized candidates | 93 | 3 |
| Reranked top 10 | 88 | 5 |
| Packed context | 72 | 16 |

The largest observed absolute loss is packing, 16 percentage points. Fixing ANN alone cannot restore those already-retrieved but discarded sources. Inspect token budgets, conversation-history growth, per-document caps, duplicate chunks, ordering and document structure. This table assumes the gold evidence is legitimately authorized. If ACL removes an unauthorized source, that removal is correct, not a recall bug; redefine the authorized gold target. The stages must be nested and measured on the same denominator for these subtractions to mean what they appear to mean.

A 512-token reranker truncation can score a document on its introduction while the answer is at the end. A 6,000-token conversation history can squeeze the actual evidence out of an otherwise large context. Many similar chunks from one source can crowd out a complementary source. Temporal queries also need the correct version: “current policy” and “policy in 2024” need different evidence. These are testable signatures, not reasons to increase k blindly.

### Minutes 25–35: substitute components rather than guessing

Freeze a corpus and a gold query set, then replay the old/new retrieval-and-packing pipeline against old/new generators. For an illustrative fixed test set, suppose correct-answer rates are:

| Frozen evidence source | Old generator | New generator |
|---|---:|---:|
| Old retrieval and packing | 90% | 89% |
| New retrieval and packing | 60% | 59% |

The large change follows the evidence pipeline, not the generator, in this controlled experiment. It does not distinguish ingestion, retrieval and packing; use the funnel and trace to split them. Nor does it prove that the generator never regressed on another workload. Use paired outcomes and uncertainty for small differences.

Then cross old/new pipeline with old/new corpus snapshots. If both pipelines fail only on the new corpus, inspect content completeness, permissions and changed document formats. If the new pipeline fails on both corpora, its own transformation or serving path is implicated. Interactions can make only the new/new cell fail; compatibility is then a hypothesis. Preserve the original snapshots rather than comparing a frozen old result with a continually changing new corpus.

Freshness needs stage watermarks and queue age, not just a connector heartbeat. Track source cursor, parse completion, embedding completion and committed index generation, with event and processing times. A watermark that advances past failed items can conceal holes; track completeness against an expected manifest as well. The age of the oldest pending item catches backlog even when recently processed items look fresh.

### Minutes 35–50: work the incident and define recovery

The interviewer reveals that the embedding pool lost half its capacity. Incoming chunks remain at 1,200/minute; service is now 1,000/minute. The queue grows by 200/minute although online query latency stays unchanged. Starting from an empty FIFO fluid queue, at wall time t the oldest waiting item arrived approximately at `(1000/1200)t`, so its age is `t(1−1000/1200) = t/6`. It reaches five minutes at t = 30 minutes. The workload ahead of a newly arriving item is instead `(200t)/1000 = t/5`, reaching five minutes at t = 25 minutes. *Oldest pending age* and *new arrival's projected waiting time* are different freshness measures. Real service-time variability, retries and priority queues need a richer model.

Restore or scale embedding capacity above ingress to drain the backlog; merely matching ingress stops growth but does not eliminate the queue. Prioritize with explicit tenant and freshness rules, preserve deletion and authorization correctness, and expose lag to users when appropriate. Validate document completeness and a known fresh-document canary before declaring recovery. The observed 18-hour stale tail can persist after capacity returns if the backlog is not drained.

Diagnose citations separately. Resolve generated source IDs through the exact source-version map used to build context, not a display index that changes after reranking. Reject unresolved citations. Diagnose head-query staleness by bypassing caches on a controlled trace: popular questions stale but rare questions correct suggest a frequently hit stale cache. Keys need tenant, authorization fingerprint, corpus/index generation, encoder and prompt/answer policy versions as relevant to the cached object. TTL bounds age only if acceptable for the authorization and freshness contract; event invalidation is needed where that bound is insufficient. Recheck authorization at the trust boundary even with a versioned cache.

Make degraded modes explicit: missing shards, skipped reranking, a reduced context budget or fallback model must leave a trace and quality metric. Set an agreed limit and alert on affected traffic; “below 1%” is an example policy threshold to validate, not a universal safe value. Release the repaired encoder/index/pipeline as a coherent manifest with rollback, then test the fresh, restricted, cached and long-document slices independently.

**Solved follow-ups.**

1. **The index returns 49/50 shards.** Tag the response partial, identify the missing shard and measure the affected tenant/query distribution. A 98% shard response ratio is not 98% answer recall when relevant documents cluster.
2. **The raw retrieval funnel remains 96%, packing falls from 88% to 72%.** Inspect the packing budget and evidence retention first; a faster vector index will not repair this loss. A generator that sometimes answers from memory means packed recall is not a universal ceiling on total correctness, though it is central to evidence-grounded correctness.
3. **Both generators answer correctly with old context and badly with new context.** Evidence is implicated. Freeze and compare parsing, retrieval, reranking and packing before retraining the generator.
4. **After recovery, service is 1,500/minute and the backlog is 60,000 chunks.** Net drain is 300/minute with 1,200/minute ingress, so the fluid backlog clears in 200 minutes. The calculation assumes stable rates and no retries or prioritization effects.
5. **A cache includes the user but no corpus generation.** It can preserve a stale answer for an unchanged user after an index update. Add the generation dependencies and invalidation semantics of that cached artifact; a cache key is a correctness contract.

### Laboratory: nested evidence traces, cache identity and queue arithmetic

```python
import numpy as np

# Each stage contains query IDs that still retain sufficient authorized evidence.
raw = set(range(96))
authorized = set(range(93))
reranked = set(range(88))
packed = set(range(72))
stages = [set(range(100)), raw, authorized, reranked, packed]
assert all(b <= a for a, b in zip(stages, stages[1:]))
losses = [len(a-b) for a, b in zip(stages, stages[1:])]
assert losses == [4, 3, 5, 16]
assert int(np.argmax(losses)) == 3

def cache_identity(tenant, permission_version, corpus, encoder, prompt, query):
    # Exact tuple for this demonstration. Real canonicalization must preserve meaning.
    return (tenant, permission_version, corpus, encoder, prompt, query)

old_key = cache_identity("A", "acl7", "index12", "enc3", "prompt4", "policy?")
new_key = cache_identity("A", "acl7", "index13", "enc3", "prompt4", "policy?")
cache = {old_key: "old answer"}
assert new_key not in cache

arrival, service, t = 1200., 1000., 30.
backlog = (arrival-service)*t
oldest_age = t*(1-service/arrival)
new_wait = backlog/service
assert np.isclose(backlog, 6000)
assert np.isclose(oldest_age, 5)
assert np.isclose(new_wait, 6)
assert np.isclose(60000/(1500-1200), 200)
print("RAG funnel, versioned cache and fluid queue checks passed")
```

A final rehearsal should explain which observation falsifies each favored hypothesis. Naming every possible subsystem without selecting the next discriminating measurement is weaker than a short, causal diagnostic sequence.

## Fundamentals and follow-up

### Incident hypotheses

**Fundamentals.** After deploy, 10% of requests receive incomplete output, but only on the new version. What immediate comparison isolates version exposure?

**Follow-up.** The same error appears on both versions only for one input format. How do you test an upstream change hypothesis?

### Worked solutions

**Fundamentals.** Compare version-labeled requests during the same time window, ideally from the same randomized traffic strata. Record eligibility, input characteristics, failure and version.

**Follow-up.** Trace affected and unaffected requests to inputs before and after shared preprocessing. Replay the same raw samples through pre-change and current preprocessing and then through both model versions. An error that follows the preprocessing version across both models supports an upstream cause. Preserve a minimal fixture that reproduces the failure.

## Further reading

Susan Athey, Raj Chetty, Guido Imbens and Hyunseung Kang, "The surrogate index: combining short-term proxies to estimate long-term treatment effects" (2019). Ron Kohavi, Diane Tang and Ya Xu, *Trustworthy Online Controlled Experiments* (2020), chapters on sample-ratio mismatch and novelty effects. D. Sculley et al., "Hidden technical debt in machine learning systems" (NeurIPS 2015). Marco Saerens, Patrice Latinne and Christine Decaestecker, "Adjusting the outputs of a classifier to new a priori probabilities" (Neural Computation, 2002). Aakanksha Chowdhery et al., "PaLM: scaling language modeling with pathways" (2022), on loss spikes and their handling. Mitchell Wortsman et al., "Small-scale proxies for large-scale transformer training instabilities" (2023). Betsy Beyer et al., *Site Reliability Engineering* (2016), on postmortems. Chapters 77, 90, 95 and 96 develop the components of these diagnoses.

**Primary course material (Appendix E).** [D03: StaffML: machine-learning systems interview preparation (paper)](source:D03).
