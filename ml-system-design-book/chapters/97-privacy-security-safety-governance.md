# Privacy, security, safety, and governance

A person asks a service to delete their data. Removing the primary database row is one part of the task. The data may also live in feature tables, caches, indexes, backups and training snapshots. The engineer needs to know where the record travelled and what happens if an old backup is restored.

This chapter starts with those system boundaries. It follows data and decisions through the platform, then considers how to test the safeguards and keep a record of what happened.

## Threat modelling

A threat model names the assets, the adversaries, and the ways the adversaries could reach the assets. For a machine-learning system the **assets** include training data (often personal or proprietary), model weights (expensive to produce and, for frontier models, potentially dangerous if misused), user inputs and outputs, the decisions the system makes, and the infrastructure. **Adversaries** include external attackers seeking data or weights, users seeking to misuse the system or to evade its decisions (fraudsters, spammers, jailbreakers), competitors seeking to copy the model, malicious insiders, and suppliers of compromised components. **Attack surfaces** specific to machine learning include the training data (poisoning, backdoors), the model's outputs (extraction, membership inference, inversion), its inputs (adversarial examples, prompt injection, jailbreaks), the model artifacts and their dependencies (supply-chain compromise), and the tools and actions available to agents. A design review walks through each surface and asks what the system does to prevent, detect and recover from each attack, in proportion to its likelihood and impact.

## Privacy

**Minimization and purpose limitation** come first: collect and retain only what the system needs for a stated purpose, at the coarsest granularity that serves it, for the shortest time. Personal data that is never collected cannot leak, be subpoenaed or be misused. On-device processing and federated learning (Chapter 87) are minimization techniques; so is training on aggregated or de-identified features rather than raw logs.

**Consent and transparency**: users should know what data is used for what, including whether their interactions train models, with the ability to opt out where required or promised. Consent states must be recorded and enforced in data pipelines (a user's opt-out excludes their data from training sets built after it).

**Retention and deletion.** Data has retention schedules, after which it is deleted from primary stores, backups (by expiry), logs, caches, feature stores, embeddings, indexes, derived datasets and training sets. Honouring an **erasure request** requires knowing every place a user's data went, which is why **lineage** (Chapter 72) is a privacy control: a graph from each source record to every derived artifact lets a deletion propagate. Models trained on deleted data raise the question of **machine unlearning**. Retraining from scratch without the data is exact and expensive; sharded training schemes (SISA) train sub-models on disjoint shards so that deletion requires retraining only the affected shard; approximate unlearning methods adjust weights to remove a data point's influence, with weaker guarantees. In practice, organizations combine scheduled retraining on current data (which drops deleted records), minimization of personal data in training, and differential privacy, which limits any individual's influence in the first place.

**Anonymization has limits.** Removing names does not anonymize data: combinations of quasi-identifiers (postal code, birth date, gender) identify most people uniquely (Sweeney estimated 87% of the US population from those three), and rich behavioural data (location traces, purchase histories, browsing) is even more identifying. **k-anonymity** (every record shares its quasi-identifiers with at least $k-1$ others) mitigates linkage on known quasi-identifiers but not on others; **pseudonymization** (replacing identifiers with tokens) reduces exposure but is reversible by whoever holds the mapping and does not prevent re-identification from content. The laboratory measures uniqueness in a synthetic population.

**Differential privacy** provides a formal guarantee: a mechanism is $(\varepsilon,\delta)$-differentially private if adding or removing one person's data changes the probability of any output by at most a factor $e^\varepsilon$ (plus $\delta$). For model training, **DP-SGD** clips each example's gradient to a norm bound $C$ and adds Gaussian noise of scale $\sigma C$ to the sum of clipped gradients in each step; a privacy accountant computes $\varepsilon$ from $\sigma$, the sampling rate and the number of steps (Chapter 57). DP limits memorization of individual examples, which protects against membership inference and extraction, at a utility cost that is small with very large datasets and large for small ones. It is used for analytics (aggregate statistics released with noise), federated learning (Chapter 87), and model training on sensitive data.

**Regulation** shapes designs. Data-protection laws such as the GDPR establish lawful bases for processing, rights of access, rectification, erasure and objection, limits on solely automated decisions with significant effects, data-protection impact assessments for high-risk processing, and restrictions on international transfers (which motivate regional data residency, Chapter 76). Sector rules (health, finance, children's data) add requirements. AI-specific regulation, notably the EU AI Act, classifies systems by risk and imposes obligations on high-risk systems (risk management, data governance, documentation, human oversight, accuracy and robustness) and on providers of general-purpose models (documentation, copyright policies, and additional obligations for models with systemic risk); interview answers should know that such obligations exist and translate them into engineering: documentation, logging, evaluation, oversight and controls, rather than recite legal details.

## The cost of exact deletion

SISA training (Bourtoule et al., 2019) makes exact unlearning cheaper by construction: the data are split into $S$ disjoint shards, a separate model is trained on each and the models are aggregated at inference; within a shard, data are added in $R$ slices with a checkpoint saved after each, so that removing a record requires retraining only its shard and only from the checkpoint before the record's slice. If each slice costs the same to train (an approximation: in SISA later slices train on the accumulated data), a uniformly random deletion lands in slice $j$ with probability $1/R$ and forces $R-j+1$ slices of one shard to be retrained, so the expected cost of one deletion, as a fraction of training everything, is

```math
\frac1S\cdot\frac{R+1}{2R}.
```

Deletions arrive continuously and are processed in batches. A batch of $k$ deletions touches shard $s$ with $M_s\sim\mathrm{Binomial}(k,1/S)$ deletions, and the shard is retrained from its earliest affected slice, whose expected number of retrained slices is $\sum_{j=1}^R\big(1-(1-j/R)^{M_s}\big)$; summing over shards gives the batch cost. Batching amortizes cost because a shard retrained once removes all its pending deletions, at the price of the time each deletion waits, half the batch interval on average, which must stay within the legal deadline for erasure. Two costs are outside the formula: sharding lowers accuracy, because each constituent model sees $1/S$ of the data, and the aggregation must be accounted for in serving; and the scheme does not help with models already distilled or fine-tuned from the sharded ones, whose lineage must be tracked as well. Approximate unlearning methods that edit weights avoid retraining but do not provide the exactness guarantee, and their evaluation (for example by membership-inference tests on the removed data) can show residual influence but cannot certify its absence.

```python
import numpy as np

# Lab 97.A: retraining cost of deletions under SISA (S shards, R slices per shard), one at a time and in batches.
r97a_rng = np.random.default_rng(9701)

def r97a_cost_formula(S, R, k):
    """Expected fraction of full training recomputed for a batch of k uniformly random deletions."""
    # Per shard: the number of deletions m ~ Binomial(k, 1/S); retrain from the earliest affected slice.
    # E[slices retrained | m] = sum_{j=1..R} P(earliest <= j) = sum_j (1 - (1 - j/R)^m).
    m = np.arange(0, k + 1)
    from math import comb
    pm = np.array([comb(k, int(x))*(1/S)**x*(1 - 1/S)**(k - x) for x in m])
    slices = np.array([sum(1 - (1 - j/R)**x for j in range(1, R + 1)) for x in m])
    return S*np.sum(pm*slices)/(S*R)

def r97a_cost_sim(S, R, k, reps=4000):
    cost = 0.0
    for _ in range(reps):
        shard = r97a_rng.integers(0, S, k); sl = r97a_rng.integers(0, R, k)
        for s in np.unique(shard):
            cost += R - sl[shard == s].min()     # slices from the earliest affected one to the end
    return cost/reps/(S*R)

for r97a_S, r97a_R in ((1, 1), (10, 1), (10, 10), (50, 10)):
    print(f"S = {r97a_S:2d}, R = {r97a_R:2d}: one deletion retrains {r97a_cost_formula(r97a_S, r97a_R, 1):.4f} of a full run "
          f"(formula (R+1)/(2RS) = {(r97a_R + 1)/(2*r97a_R*r97a_S):.4f}); a batch of 100: "
          f"{r97a_cost_formula(r97a_S, r97a_R, 100):.3f} (simulated {r97a_cost_sim(r97a_S, r97a_R, 100):.3f})")
# Deletions arrive at 20 per day; batching over w days trades latency for cost (S = 50, R = 10).
for r97a_w in (1, 7, 30):
    r97a_k = 20*r97a_w
    print(f"batch every {r97a_w:2d} days: {r97a_cost_formula(50, 10, r97a_k)/r97a_w:.3f} full runs per day, "
          f"mean wait {r97a_w/2:.1f} days")
```

The formula and the simulation agree. One deletion costs a full run without sharding, 0.10 of one with ten shards, 0.055 with ten slices per shard, and 0.011 with fifty shards of ten slices. Batches erode the advantage, because 100 deletions touch most shards: the 50-shard design retrains 0.611 of a full run per batch of 100 (simulated 0.612). At 20 deletions a day, daily batches cost 0.193 full runs per day, weekly batches 0.102 and monthly batches 0.032, with mean waits of 0.5, 3.5 and 15 days.

### Verify deletion across a restore

Consider a test dataset with three records. A backup taken at event offset 100 contains the records for Ana and Ben. At offset 105, Ana's deletion is recorded. At offset 108, a new record for Cara is added. A restore from the backup alone would recreate Ana and lose Cara. A restore that replays additions but skips deletion events would produce all three records.

Keep the deletion event in a durable log governed by its own retention policy. Restore the backup in isolation and replay events after its offset, including deletions, until the restore reaches the required current position. Only then make the restored view available to serving jobs. Apply the same rule to derived indexes and feature stores. For instance, an index built from the backup must be reconciled or rebuilt against the restored live view before traffic is switched to it.

```python
backup = {"Ana": "row-a", "Ben": "row-b"}
events = [(105, "delete", "Ana", None), (108, "upsert", "Cara", "row-c")]

def restore_rows(snapshot, snapshot_offset, history):
    rows = snapshot.copy()
    for offset, kind, person, value in history:
        if offset <= snapshot_offset:
            continue
        if kind == "delete":
            rows.pop(person, None)
        elif kind == "upsert":
            rows[person] = value
        else:
            raise ValueError(f"unknown event kind: {kind}")
    return rows

restored = restore_rows(backup, 100, events)
assert restored == {"Ben": "row-b", "Cara": "row-c"}
assert restore_rows(restored, 100, events) == restored
```

The example checks ordered replay of source records and the visible state. Assess any remaining influence on trained models using the platform's stated retraining or unlearning requirement. An actual restore test should also include a stale derived index and verify that it cannot be put back into service before reconciliation.

## User-level privacy in a data system

Differential privacy is defined for neighbouring datasets, and the neighbouring relation is a design choice: datasets that differ in one record (event-level privacy) or in all the records of one person (user-level privacy). A user who contributes hundreds of events is protected only weakly by an event-level guarantee. User-level privacy requires **contribution bounding**: each user's contribution is capped at $C$ (events per user, or the norm of their summed gradient in DP-SGD with user-level sampling), so that adding or removing a user changes a count by at most $C$, and the Laplace mechanism adds noise of scale $C/\varepsilon$. The cap trades two errors: capping removes the excess of heavy users (a bias, negative for counts), and a larger cap needs more noise. The total error of a count,

```math
\mathrm{RMSE}(C)=\sqrt{\Big(\sum_u\big(\min(x_u,C)-x_u\big)\Big)^2+2C^2/\varepsilon^2},
```

has an interior minimum that moves to larger caps as $\varepsilon$ grows. The cap must be chosen from public knowledge or with a private estimate (a differentially private quantile of contributions), since choosing it from the data being released leaks information. Repeated releases compose: thirty daily releases at $\varepsilon=0.1$ each give user-level $\varepsilon=3$ under basic composition, and less under the tighter accounting of ML Chapter 57, which is why a system needs a privacy budget per user per period, tracked like any other quota, rather than a per-query setting.

```python
# Lab 97.B: user-level privacy for a released count. Cap each user's contribution at C, add Laplace(C/eps).
r97b_rng = np.random.default_rng(9711)
R97B_USERS = 5_000                                         # users in one released segment
r97b_events = np.ceil(r97b_rng.lognormal(np.log(3), 1.2, R97B_USERS)).astype(int)
r97b_total = r97b_events.sum()
print(f"true total {r97b_total}; heaviest user {r97b_events.max()} events; top 1% of users hold "
      f"{np.sort(r97b_events)[-50:].sum()/r97b_total:.2f} of events")
r97b_caps = np.unique(np.round(np.logspace(0, 3, 61)).astype(int))
for r97b_eps in (0.1, 1.0):
    r97b_bias = np.array([np.minimum(r97b_events, c).sum() - r97b_total for c in r97b_caps])
    r97b_rmse = np.sqrt(r97b_bias**2 + 2*(r97b_caps/r97b_eps)**2)       # Laplace(b) has variance 2 b^2
    r97b_j = np.argmin(r97b_rmse)
    for c in (5, 20, 100, 1000):
        i = np.searchsorted(r97b_caps, c)
        print(f"eps {r97b_eps:3.1f}, cap {c:4d}: bias {r97b_bias[i]:7.0f}, noise sd {np.sqrt(2)*c/r97b_eps:7.0f}, "
              f"relative RMSE {r97b_rmse[i]/r97b_total:.4f}")
    print(f"  optimal cap at eps {r97b_eps}: {r97b_caps[r97b_j]} (relative RMSE {r97b_rmse[r97b_j]/r97b_total:.4f}; "
          f"{np.mean(r97b_events > r97b_caps[r97b_j]):.4f} of users capped)")
print(f"30 daily releases at eps 0.1 each: user-level eps {30*0.1:.1f} by basic composition")
```

For a segment of 5,000 users with 32,295 events, a cap of 5 events per user removes nearly half the total (bias $-15{,}510$) and a cap of 1,000 removes nothing but needs noise with a standard deviation of 14,142 at $\varepsilon=0.1$. The best cap at $\varepsilon=0.1$ is 71, with a relative error of 3.97% and 0.3% of users capped; at $\varepsilon=1$ it is 178, with a relative error of 0.97%.

## Security

**Protecting weights and infrastructure.** Model weights are valuable and, for the most capable models, a security concern in their own right. Protections include strict access control with least privilege and multi-party approval for access to weights, encryption at rest and in transit, isolated training and serving networks, hardware security (confidential computing, secure enclaves) where available, monitoring of access and data egress, insider-risk programmes, and limits on where weights may be copied. Serving infrastructure exposes the model only through APIs, never the weights.

**Poisoning and backdoors.** An attacker who can influence training data can degrade the model or implant a **backdoor**: a trigger (a phrase, a pixel pattern) that causes chosen behaviour while the model behaves normally otherwise. Web-scale data makes this plausible: researchers have shown that poisoning a tiny fraction of a web-scraped dataset is feasible by buying expired domains that the dataset references (Carlini et al., 2023). Defences include data **provenance** (recording and verifying sources, using snapshots with content hashes so that later changes to a URL do not change the data), filtering of anomalous data, limiting the influence of any single source, evaluating models for known backdoor patterns and anomalous behaviours, and, for fine-tuning data from users or contractors, review and trust weighting.

**Adversarial examples** are inputs perturbed to cause misclassification, often imperceptibly in images. They matter where adversaries control inputs: abuse detection (Chapter 81), content moderation, biometric systems, autonomous perception (physical adversarial patches). Defences include adversarial training (training on adversarial examples, Chapter 57), input transformations, ensembles of diverse models, certified robustness for small perturbations, and system design that does not rely on a single model's judgment for high-stakes decisions.

**Model extraction** queries a model through its API to train a copy (distillation by an adversary), or to recover parameters of small models. Rate limits, monitoring of query patterns (high-volume, systematic coverage of input space), terms of service with enforcement, watermarking of outputs, and not exposing unnecessary information (full probability distributions, logits) raise the cost.

**Membership inference and data extraction.** An attacker can test whether a record was in the training set by checking whether the model's loss on it is unusually low; overfit models leak more, and the laboratory measures this. Large language models can **regurgitate** memorized training text, including personal data and secrets, when prompted appropriately, especially text repeated many times in the training set. Deduplication (Chapter 90), filtering of personal data and secrets before training, differential privacy, and output filters for memorized sensitive content are the defences.

**Supply chain.** Models, datasets, libraries and container images come from external sources. Loading a model file serialized with Python's pickle can execute arbitrary code; safe formats (safetensors) store only tensors. Artifacts should be signed and verified, dependencies pinned and scanned, and a bill of materials kept for models and datasets, so that a compromised component can be traced.

## Security results that change designs

Three results from 2022–2025 changed what a pipeline must defend, read here at the level of their abstracts. **Poisoning needs few documents.** Souly et al. (2025) report that a backdoor can be implanted in models from 600 million to 13 billion parameters with a roughly constant number of poisoned documents (about 250) regardless of the size of the clean corpus, so the fraction of poisoned data that matters shrinks as corpora grow; combined with the practicality of poisoning web-scale datasets through expired domains (Carlini et al., 2023), this makes provenance, content hashing at snapshot time and per-source influence limits primary defences rather than statistical filtering alone. **Memorization grows with duplication.** Carlini et al. (2022) found that the fraction of training data a model can be prompted to reproduce grows log-linearly with model size, with the number of times an example is duplicated, and with the length of the prompt, which is why deduplication is a privacy control. **Weights need tiered protection.** Analyses of model-weight security (RAND, 2024) define security levels by the capability of the attacker they withstand, from opportunistic attackers to well-resourced state operations, and map them to controls (access, monitoring, insider-risk measures, physical and hardware security), which turns "protect the weights" into a requirement that can be audited.

## Safety for generative AI

Generative models can produce content or take actions that cause harm: assistance with weapons or cyberattacks, harassment and hate, sexual content involving minors, self-harm encouragement, fraud and impersonation, election misinformation, and, for agents, harmful actions. Safety is achieved by **layers**, because no single layer is reliable.

**Model-level** safety comes from training (Chapter 91): refusal of clearly harmful requests, careful handling of sensitive topics, honesty, and resistance to manipulation. It generalizes broadly and is the first line, but it can be bypassed by jailbreaks and degraded by fine-tuning.

**System-level safeguards** surround the model. **Input classifiers** detect requests in prohibited categories and jailbreak attempts; **output classifiers** check generated content, including streamed output in chunks so that generation can be stopped mid-response (Chapter 89); **system prompts and policies** constrain behaviour per product; **rate limits and quotas** bound abuse; **account-level enforcement** (warnings, restrictions, bans) responds to repeated violations, informed by **abuse investigation** of patterns across requests (a single request may look benign while a sequence reveals intent). Classifiers trained from written policies with large amounts of synthetic data generated from the policy (as in constitutional classifiers) can be updated quickly as policies and attacks evolve.

**Operating points and scale.** A classifier's threshold trades missed harms against false blocks, and the base rates are extreme: if one request in a million is a serious attempt to obtain weapons assistance, a classifier with a 0.1% false-positive rate blocks a thousand benign requests for each true one at equal volume. Layering helps: a cheap, high-recall first stage flags candidates, and a more expensive, more precise second stage (a larger classifier, a model reading the policy, or human review) decides, as the laboratory computes. Thresholds differ by category according to the severity of harm: categories with catastrophic potential tolerate more false positives.

**Red-teaming and evaluation.** Human experts and automated attacker models probe the system for failures before and after release (Chapter 95); findings become training data for the model and the classifiers and test cases for regression suites. Bug-bounty programmes for jailbreaks extend testing to outside researchers.

**Behavioural observability.** A deployed model's behaviour should be observable in aggregate: rates of refusals by category, classifier triggers, flagged conversations, tool-use patterns for agents, and drift in these rates after model or policy updates, all with privacy controls on access to conversation content (sampling, aggregation, access logging, minimal retention). Observability makes it possible to detect new attack patterns, regressions from a model update, and coordinated abuse campaigns.

**Incident response** for safety follows the pattern of Chapter 77 with additions: severity classification by harm, rapid mitigation (classifier updates, blocking a technique, restricting a feature, rolling back a model), notification obligations where required, and post-incident fixes in training and safeguards.

## Measuring what the safeguards miss

A classifier's flags are visible; its misses are not, and the miss rate is the number a safety review needs. It can only be estimated by auditing unflagged traffic, and because violations in unflagged traffic are rare, a uniform audit sample sees few of them and estimates their total with large relative error. **Stratified sampling** fixes this: divide unflagged traffic into strata by classifier score (misses concentrate just below the threshold), audit $n_h$ items in stratum $h$, and estimate the number of misses as $\sum_hN_h\hat p_h$. The variance is $\sum_hN_h^2p_h(1-p_h)/n_h$, which for a fixed total audit budget is minimized by **Neyman allocation**, $n_h\propto N_h\sqrt{p_h(1-p_h)}$, using rates from a pilot or the previous period; a minimum per stratum keeps every stratum observed, since the rates are unknown and may change. With the misses estimated, recall and the expected harm per category follow, and the threshold per category can be chosen by expected cost: flag when the posterior probability of a violation exceeds $c_{\text{fp}}/(c_{\text{fp}}+c_{\text{miss}})$, with miss costs set by the severity of the category (as Chapter 68 derives for cost-sensitive thresholds). Base rates move with attacks and product changes, so the audit is continuous and its estimates carry intervals.

**Laboratory.** Two million requests with a 0.2% violation rate, a classifier flagging scores above 0.6, and 2,000 human audits of unflagged traffic, uniform or allocated across five score strata (Neyman allocation with a floor of 20, using the stratum rates as a pilot would estimate them).

```python
# Lab 97.C: estimating what a safeguard misses. Uniform versus stratified (Neyman) audits of unflagged traffic.
r97c_rng = np.random.default_rng(9721)
R97C_N = 2_000_000                                          # requests in a week
r97c_harm = r97c_rng.random(R97C_N) < 0.002                 # truly violating requests
r97c_score = np.where(r97c_harm, r97c_rng.beta(5, 2, R97C_N), r97c_rng.beta(1, 8, R97C_N))   # classifier score
R97C_T = 0.6
r97c_flag = r97c_score > R97C_T
r97c_unf = ~r97c_flag
r97c_true_missed = (r97c_harm & r97c_unf).sum()
print(f"violations {r97c_harm.sum()}, flagged {r97c_flag.sum()}, missed (unflagged violations) {r97c_true_missed}, "
      f"recall {1 - r97c_true_missed/r97c_harm.sum():.3f}")
r97c_edges = np.array([0.0, 0.1, 0.2, 0.3, 0.45, R97C_T])   # strata of the unflagged traffic by score
r97c_stratum = np.digitize(r97c_score, r97c_edges[1:-1])
R97C_AUDIT = 2000                                            # human reviews available

def r97c_uniform():
    idx = r97c_rng.choice(np.flatnonzero(r97c_unf), R97C_AUDIT, replace=False)
    return r97c_unf.sum()*r97c_harm[idx].mean()

def r97c_stratified(alloc):
    est = 0.0
    for h in range(len(r97c_edges) - 1):
        pool = np.flatnonzero(r97c_unf & (r97c_stratum == h))
        idx = r97c_rng.choice(pool, alloc[h], replace=False)
        est += len(pool)*r97c_harm[idx].mean()
    return est

# Neyman allocation n_h proportional to N_h * S_h, with S_h from a pilot (here: the true stratum rates).
r97c_Nh = np.array([np.sum(r97c_unf & (r97c_stratum == h)) for h in range(len(r97c_edges) - 1)])
r97c_ph = np.array([r97c_harm[r97c_unf & (r97c_stratum == h)].mean() for h in range(len(r97c_edges) - 1)])
r97c_w = r97c_Nh*np.sqrt(r97c_ph*(1 - r97c_ph))
r97c_alloc = np.maximum(np.round(R97C_AUDIT*r97c_w/r97c_w.sum()).astype(int), 20)
print("strata sizes", r97c_Nh.tolist(), "violation rates", np.round(r97c_ph, 5).tolist(), "allocation", r97c_alloc.tolist())
r97c_u = np.array([r97c_uniform() for _ in range(300)]); r97c_s = np.array([r97c_stratified(r97c_alloc) for _ in range(300)])
print(f"uniform audit: mean {r97c_u.mean():.0f}, relative sd {r97c_u.std()/r97c_true_missed:.3f}; "
      f"stratified: mean {r97c_s.mean():.0f}, relative sd {r97c_s.std()/r97c_true_missed:.3f}; "
      f"equivalent uniform sample size {R97C_AUDIT*(r97c_u.std()/r97c_s.std())**2:.0f}")
```

The classifier misses 1,016 of 4,050 violations (recall 0.749). A uniform audit of 2,000 unflagged requests estimates the misses with a relative standard deviation of 0.986, useless for a review; the stratified audit has 0.251, the precision a uniform audit would need about 30,800 reviews to reach.

## Attackers who retry

A safety evaluation that measures the success of one attempt underestimates an attacker who can try again (ML Chapter 37 derives the power law of best-of-$`N`$ jailbreaking). The system's counter is detection with consequences: if each attempt succeeds with probability $s$ and, failing that, is detected and the account banned with probability $d$, the probability of success before a ban is

```math
P=\frac{s}{s+(1-s)d},
```

by summing the geometric series over attempts. Detection that is far from perfect still changes the game: with $s=0.002$, detecting 1% of attempts limits an account to a success probability of 0.17, and detecting 5% to 0.04. The attacker's remaining lever is new accounts, so the cost of an account (verification, payment, rate limits on creation) multiplies the effect of detection, and correlated signals across accounts (shared infrastructure, prompt similarity) matter as much as per-request classifiers. When $s$ itself grows with the number of variations tried, as the best-of-$`N`$ law says, per-attempt detection must be measured on the attacker's variations, not on the benign distribution.

```python
# Lab 97.D: an attacker who retries against a system that detects attempts and bans the account.
r97d_rng = np.random.default_rng(9731)
def r97d_formula(s, d):        # each attempt: succeeds with s; otherwise is detected (account banned) with d
    return s/(s + (1 - s)*d)
for r97d_s, r97d_d in ((0.002, 0.01), (0.002, 0.05), (0.02, 0.05)):
    trials, wins = 20_000, 0
    for _ in range(trials):
        while True:
            if r97d_rng.random() < r97d_s: wins += 1; break
            if r97d_rng.random() < r97d_d: break
    p = r97d_formula(r97d_s, r97d_d)
    print(f"per-attempt success {r97d_s}, detection {r97d_d}: P(success before ban) {p:.4f} (simulated {wins/trials:.4f}); "
          f"expected attempts per account {1/(r97d_s + (1 - r97d_s)*r97d_d):.0f}; accounts for a 50% chance {np.log(0.5)/np.log(1 - p):.1f}")
```

With per-attempt success 0.002, the probability of success before a ban is 0.1669 with 1% detection (simulated 0.1666) and 0.0385 with 5% (simulated 0.0376); a 50% chance of success then needs about 3.8 and 17.6 accounts. A stronger attack ($s=0.02$) against 5% detection succeeds with probability 0.29 per account.

## Fairness and accountability

Systems that make or influence decisions about people (credit, hiring, insurance, housing, content enforcement, healthcare) must be assessed for disparate performance and impact across groups (Chapter 59): error rates and calibration by group, outcome rates, and the effects of proxies for protected attributes. Mitigations range from data collection for underrepresented groups to constraints in training and thresholds, and the choice among fairness criteria, which cannot all be satisfied simultaneously, is a policy decision to be documented. **Explanations** for individual decisions (reasons for a credit denial) are required in some domains and must be faithful to what the system actually used. **Human oversight** means that people with authority and information can review and override automated decisions, and that the system supports them (showing evidence, not just a score).

## Governance

Governance turns these concerns into process. **Documentation**: model cards (intended use, evaluation results by group, limitations), datasheets for datasets (sources, collection, consent, known issues), and system cards for deployed systems. **Risk assessment** before launch for systems in sensitive domains, with sign-off by accountable owners. **Approval workflows** in the model registry (Chapter 76): a model cannot be deployed to production without passing defined evaluations and approvals. **Logging and auditability**: decisions, model versions and inputs are recorded so that outcomes can be explained and investigated, within privacy limits. **Change management**: material changes to models, data or policies are reviewed and recorded. **Periodic review** re-assesses deployed systems as data, usage and regulation change. For frontier models, developers' safety frameworks define capability thresholds, the evaluations that test them, and the safeguards required before deployment at each level (Chapter 95).

## Research state, 2023–2026

The research record is read at the level of abstracts. On unlearning, SISA (Bourtoule et al., 2019) remains the reference for exact deletion, and approximate methods are evaluated by membership-inference tests. On data security, the poisoning results of Carlini et al. (2023) and Souly et al. (2025) and the memorization study of Carlini et al. (2022) set the threat model for web-scale training. On safeguards, constitutional classifiers trained on synthetic data generated from written policies, and their 2026 production refinement (Cunningham et al., 2026), report robustness to universal jailbreaks at modest over-refusal cost; best-of-$`N`$ jailbreaking (Hughes et al., 2024) quantified the attacker's advantage from repetition. On governance, the EU AI Act entered into force in August 2024, with obligations for providers of general-purpose models applying from August 2025 and most high-risk obligations scheduled later, and frontier developers publish safety frameworks that tie capability thresholds to required safeguards (Chapter 95); dates and obligations should be checked against current texts, since implementation was still being adjusted in 2025–2026. Open problems include verifying unlearning, measuring the miss rate of safeguards against adaptive attackers, and auditing privacy guarantees of deployed systems end to end.

## Worked design: a safeguards platform for a model API

*Requirements.* Enforce usage policies on a general-purpose model API serving millions of requests per minute across consumer and enterprise products, with minimal added latency, low false-positive rates, rapid response to new attacks, and privacy for users.

*Architecture.* Policies are written as a taxonomy with severity levels and examples. A **classifier service** hosts input and output classifiers per policy area: small, fast models for all traffic (milliseconds, run in parallel with prefill), larger classifiers or policy-reading models for flagged traffic, and streaming output classifiers that evaluate chunks as tokens are generated and can stop generation. The **enforcement engine** maps classifier results, account history and product context to actions (allow, block with a message, safe-completion mode, step-up verification, rate limiting, account review) by policy and severity, with per-product configuration (enterprise customers may have different defaults for some categories within policy limits). **Account-level analysis** aggregates signals over time to detect coordinated abuse and repeat offenders, feeding a review queue for trust-and-safety analysts with tools to inspect flagged conversations under access controls. **Red-team and feedback loops** generate new training data for classifiers from discovered attacks; classifier updates ship through the same staged release as models (Chapter 76), with evaluation on held-out attack sets and on benign traffic for false positives. **Observability** reports trigger rates by category, product and model version, with alerts on changes, and **incident response** can deploy rules or classifier updates within hours.

*Trade-offs.* Latency is controlled by running input classifiers in parallel with prefill and output classifiers on streamed chunks with a small buffer; cost by cascading cheap and expensive classifiers; false positives by category-specific thresholds, safe-completion modes rather than hard blocks for borderline cases, and appeal channels; privacy by minimizing retained content, sampling for review, and access logging.

## Worked design: honouring a deletion request across an ML platform

*Requirement.* When a user deletes their account, all their personal data must be removed from production systems within a defined period, and future models must not be trained on it.

*Design.* A deletion service receives the request, records it durably, and publishes a deletion event. Each system that stores personal data subscribes and deletes or anonymizes the user's records: primary databases, feature stores (online and offline), event logs and data lake tables (through table-format deletes or rewrites of affected partitions), search and vector indexes (tombstones then compaction), caches, recommendation candidate lists and embeddings (user embeddings removed; item embeddings that are aggregates over many users need not be), analytics aggregates where the user is identifiable, and backups (which expire on schedule, with restored backups replaying deletions). The **lineage graph** identifies derived datasets containing the user's records; training datasets built after the deletion exclude them, and a **deletion ledger** is checked by dataset builders. Models already trained are handled by policy: periodic retraining on current data removes the influence within a bounded time; for models where individual influence must be removed sooner, SISA-style sharding or retraining is used; and models trained with differential privacy or without personal data limit the issue. Each system reports completion; a reconciliation job verifies that no records for deleted users remain, and audits sample-check the pipeline.

### A deletion test that includes a restored backup

A synthetic account contributed events to the raw log, a daily feature table and a search index. After its deletion request is processed, a team restores an older snapshot to recover from an unrelated storage failure. Before the recovered service accepts traffic, apply the current deletion records to the restored data. Verify that a feature refresh and an index rebuild cannot bring the account back. Keep the fixture small enough to trace one account identifier through each copy and derived artifact.

The deletion ledger should expose the minimum information needed to suppress reappearance and demonstrate the operation completed. Access to it and its retention belong in the design. Separately decide how models that trained on the deleted data are handled under the product's deletion policy. Invalidating search results fixes one serving path, while a claim about a trained model requires evidence about how that model was updated or rebuilt.

## Implementation laboratory

The laboratory measures re-identification risk from quasi-identifiers, runs a membership-inference attack against overfit and regularized models, and computes the false-positive economics of layered safeguards.

```python
import numpy as np
rng = np.random.default_rng(29)

# 1. Uniqueness of quasi-identifiers in a synthetic population of 1,000,000:
# 5-digit postal code (skewed population), birth date, and gender.
n = 1_000_000
zips = rng.zipf(1.3, n) % 30_000
birth = rng.integers(0, 365 * 80, n)                      # day of birth within 80 years
gender = rng.integers(0, 2, n)
for name, keys in [("postal code", [zips]), ("postal code + gender", [zips, gender]),
                   ("birth date + gender", [birth, gender]), ("postal code + birth date + gender", [zips, birth, gender])]:
    combo = np.zeros(n, dtype=np.int64)
    for k in keys: combo = combo * 100_000 + k
    _, inverse, counts = np.unique(combo, return_inverse=True, return_counts=True)
    print(f"{name:34s}: {np.mean(counts[inverse] == 1):.1%} of people unique, "
          f"{np.mean(counts[inverse] < 5):.1%} in groups smaller than 5")
```

```python
# 2. Membership inference by loss threshold against an overfit and a regularized model.
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score
d = 30
X = rng.normal(size=(4_000, d)); w = rng.normal(size=d)
y = (rng.random(4_000) < 1 / (1 + np.exp(-(X @ w) / 3))).astype(int)
members, nonmembers = slice(0, 1_000), slice(1_000, 2_000)
for name, model in [("overfit (no regularization, many epochs)", MLPClassifier((256, 256), alpha=0.0, max_iter=600, random_state=0)),
                    ("regularized, early stopping", MLPClassifier((64,), alpha=1.0, max_iter=200, early_stopping=True, random_state=0))]:
    model.fit(X[members], y[members])
    def loss(Xs, ys):
        p = np.clip(model.predict_proba(Xs)[np.arange(len(ys)), ys], 1e-12, 1)
        return -np.log(p)
    scores = np.r_[-loss(X[members], y[members]), -loss(X[nonmembers], y[nonmembers])]
    labels = np.r_[np.ones(1_000), np.zeros(1_000)]
    print(f"{name:40s}: train acc {model.score(X[members], y[members]):.2f}, test acc {model.score(X[2000:], y[2000:]):.2f}, "
          f"membership-inference AUC {roc_auc_score(labels, scores):.2f}")
```

```python
# 3. Safeguard economics: one serious attempt per million requests; a single classifier vs a cascade.
requests = 1e9; base_rate = 1e-6
for name, recall, fpr in [("single classifier", 0.95, 1e-3), ("single, stricter", 0.80, 1e-4)]:
    tp = requests * base_rate * recall; fp = requests * (1 - base_rate) * fpr
    print(f"{name:18s}: caught {tp:,.0f} of {requests * base_rate:,.0f}, benign requests blocked {fp:,.0f} ({fp / tp:,.0f} per true block)")
# cascade: stage 1 high recall (0.99) at 1% FPR, stage 2 on flagged traffic with recall 0.95 at 0.5% FPR
stage1_tp, stage1_fp = requests * base_rate * 0.99, requests * (1 - base_rate) * 0.01
tp, fp = stage1_tp * 0.95, stage1_fp * 0.005
print(f"cascade           : caught {tp:,.0f}, benign blocked {fp:,.0f} ({fp / tp:,.0f} per true block); "
      f"stage 2 runs on {(stage1_tp + stage1_fp) / requests:.1%} of traffic")
```

The quasi-identifier experiment shows that postal code alone makes under 1% of the synthetic population unique, while postal code, birth date and gender together make 55% unique and place 83% in groups smaller than five, reproducing the qualitative finding behind re-identification research. The membership-inference block shows an overfit model (training accuracy 1.00, test 0.71) leaking membership with an attack AUC of 0.65, while regularization and early stopping bring the AUC to chance (0.49), which is the intuition differential privacy formalizes. The safeguard block shows the base-rate problem: at one attempt per million requests, a classifier with 95% recall and a 0.1% false-positive rate blocks about a thousand benign requests per true detection, and a two-stage cascade whose precise second stage runs on 1% of traffic keeps 94% recall while blocking about 53 benign requests per true detection.

## Interview questions with model answers

**"How do you delete a user's data from an ML system?"** Propagate a deletion event to every store using lineage (databases, logs, feature stores, indexes, caches, embeddings), exclude the user from future training sets through a deletion ledger, retrain models on a bounded schedule or use sharded training for faster removal, and verify with reconciliation.

**"Is removing names enough to anonymize training data?"** No: combinations of quasi-identifiers and behavioural data re-identify people; use minimization, aggregation, k-anonymity where appropriate, and differential privacy for formal guarantees.

**"How can a model leak its training data?"** Membership inference from unusually low loss on training examples, and regurgitation of memorized text, especially duplicated text; deduplication, filtering of personal data, regularization and differential privacy reduce it.

**"How do you protect a model API against extraction?"** Rate limits, query-pattern monitoring, limited output information, terms of service with enforcement, and output watermarking.

**"Why layer safeguards around a model rather than rely on its training?"** Training-based safety can be jailbroken or eroded; classifiers, enforcement, monitoring and account-level analysis catch failures and adapt faster to new attacks.

**"What does a governance process for ML look like?"** Documentation (model cards, datasheets), risk assessments, approval gates in the registry, logging for audit, human oversight for consequential decisions, change management and periodic review.

## Hard interview questions with worked answers

**Q1 (poisoning). "Your pretraining data comes from URLs in a public list compiled years ago. How could an attacker poison it, and how do you defend?"** Domains in the list may have expired and been bought by an attacker, who now serves chosen content at those URLs. Defend by snapshotting content with hashes at curation time and verifying them at download (rejecting changed content), monitoring domain ownership changes, limiting per-domain contribution, filtering anomalous content, and evaluating trained models for backdoor triggers and anomalies.

**Q2 (classifier tuning). "A safety classifier blocks 0.2% of benign traffic, and enterprise customers complain. Recall must not drop for severe categories."** Separate categories by severity: keep high recall with higher false-positive tolerance for catastrophic categories, and raise thresholds or use safe-completion modes for lower-severity ones. Add a second-stage classifier or policy-reading model for flagged traffic to recover precision, use product context (enterprise use cases may legitimately discuss sensitive topics), offer appeals and allow-listing within policy, and measure false-positive rates per customer segment.

**Q3 (privacy versus debugging). "Engineers need conversation logs to debug quality, but privacy requires minimal retention. Design the compromise."** Default to aggregated metrics; retain conversation content only for a short window, sampled, with personal data redaction; restrict access to a small group with logged, justified access; use consented data (opt-in programmes) and synthetic reproductions for longer-term debugging; and support user deletion of logged conversations.

**Q4 (agents and privacy). "An agent with access to a user's email and documents must not leak them. What controls apply?"** Least-privilege access scoped to the task, data treated as untrusted for instructions (injection), egress controls on actions that could send data out, confirmation for external messages, no use of the data for training without consent, logging for audit with access controls, and deletion of task artifacts after completion (Chapter 92).

**Q5 (deletion). "Users can request deletion and we must honour it in the model within 30 days. Design the training side."** Train with SISA-style sharding and slicing so that a deletion retrains one shard from the slice that contained the record: the expected cost of one deletion is $(R+1)/(2RS)$ of a full run, and batching amortizes it because a retrained shard clears all its pending deletions. Pick the batch interval within the legal deadline: in the laboratory, 20 deletions a day on 50 shards of 10 slices cost 0.19 full runs a day with daily batches and 0.03 with monthly ones. State the accuracy cost of sharding, track lineage to derived models, and treat approximate unlearning as unverified.

**Q6 (user-level DP). "We release daily counts per segment with ε = 0.1. Is a user protected?"** Only for the neighbouring relation the mechanism used. If one user contributes many events and the sensitivity assumed one event, the guarantee per user is far weaker. Bound contributions per user at a cap $C$ chosen from public knowledge or privately, add noise of scale $C/\varepsilon$, balance the capping bias against the noise (an optimum of 71 events at ε = 0.1 in the laboratory), and account for composition: thirty daily releases at 0.1 are a user-level budget of about 3.

**Q7 (safeguard misses). "What is our classifier's recall in production?"** Flags do not tell you; misses must be found by auditing unflagged traffic. Stratify it by classifier score, allocate audits by Neyman's rule with a floor per stratum, and estimate misses as $\sum_hN_h\hat p_h$ with an interval: in the laboratory stratification gave the precision of 30,800 uniform audits with 2,000. Repeat continuously, by category, because attacks and base rates move.

## Exercises

**Exercise 97.1.** A classifier has 99% recall and a 0.01% false-positive rate. With a base rate of one harmful request in 100,000, what fraction of blocked requests are harmful?

*Solution.* Per $10^5$ requests: 0.99 true blocks and about 10 false blocks, so about 9% of blocks are harmful.

**Exercise 97.2.** A dataset release satisfies 5-anonymity on postal code, age band and gender. Why might it still identify people?

*Solution.* Other attributes (purchase histories, rare diagnoses, free text) can be linked with external data; k-anonymity protects only the specified quasi-identifiers, and groups that share a sensitive attribute leak it to anyone who knows a member is in the group.

**Exercise 97.3.** Why does deduplication of training data reduce privacy risk?

*Solution.* Memorization and regurgitation grow with the number of times a sequence appears in training; removing duplicates lowers the chance that personal data or secrets are memorized verbatim.

**Exercise 97.4.** List four artifacts besides the primary database that may contain a deleted user's data in a recommendation system.

*Solution.* Event logs and lake tables, online and offline feature stores, user embeddings and candidate lists, caches, search indexes, training datasets and backups.

**Exercise 97.5.** Twenty shards of five slices each. What fraction of a full run does one deletion cost, and what does a batch of 40 deletions cost approximately?

*Solution.* $(5+1)/(2\times5\times20)=0.06$. For the batch, each shard receives $M\sim\mathrm{Binomial}(40,1/20)$ deletions and retrains $\sum_{j=1}^5\big(1-(1-j/5)^M\big)$ of its 5 slices; averaging over $M$ (for $M=2$ the sum is $0.36+0.64+0.84+0.96+1=3.8$) gives about 0.65 of a full run, ten times the cost of one deletion for forty times the deletions.

**Exercise 97.6.** Derive $P=s/(s+(1-s)d)$.

*Solution.* The attacker succeeds at attempt $k$ if the first $k-1$ attempts fail and are not detected, probability $((1-s)(1-d))^{k-1}$, and attempt $k$ succeeds. Summing the geometric series gives $s/(1-(1-s)(1-d))=s/(s+d-sd)$.

**Exercise 97.7.** Two strata of unflagged traffic have $N_1=10^6$ items with violation rate $10^{-5}$ and $N_2=10^4$ items with rate $10^{-2}$. Allocate 1,000 audits by Neyman's rule.

*Solution.* Weights $N_h\sqrt{p_h(1-p_h)}$ are about $3{,}162$ and $995$, so about 761 and 239 audits.

## Supplementary cases from the first-edition handbook

The first-edition handbook's chapter "Privacy, Security, Safety, and Governance" contained 79 further points, follow-up questions and failure cases whose key terms do not occur together elsewhere in this book. They are kept here in the handbook's wording, converted from its source by `tools/build_handbook_supplements.py`, as compact notes and drills; some restate ideas developed above in other words. Figures are illustrative assumptions, as everywhere in Parts XII to XVI.

**Threat modeling comes before controls.** Before choosing encryption or filters, define: Assets, Actors, EntryPoints, TrustBoundaries, FailureModes. For a bank LLM, assets might include customer records, internal policies, account information, credentials, proprietary documents, model artifacts, audit logs, and transaction APIs. Potential attackers include external users, malicious insiders, compromised dependencies, malicious documents, and even accidentally misconfigured internal services. You cannot secure an unspecified system.

**Secrets never belong in prompts.** Do not insert: API keys, database passwords, private tokens into model context. The model may reproduce them. Secrets belong in trusted tool/runtime layers. The model chooses: call(tool,args), and the tool service attaches credentials independently.

**Envelope encryption.** Common structure: Data encrypted using: DEK data-encryption key. DEK encrypted by KEK managed by a key-management service. Then $`C = \mathrm{Enc}_{\mathrm{DEK}}(\mathrm{Data})`$ and $`E_{\mathrm{DEK}} = \mathrm{Enc}_{\mathrm{KEK}}(\mathrm{DEK})`$. This allows centralized key rotation and access control without re-encrypting all data immediately.

**Zero-trust principle.** Being “inside the network” is not sufficient authorization. Every call should carry an authenticated identity and be independently authorized. The broad principle is:

**authenticate and authorize every meaningful boundary crossing.**

**Strict bank isolation.** For highly sensitive banking workloads, a strong design might use separate inference pools for major trust zones or tenants rather than unrestricted cross-tenant continuous batching. Why? Because shared GPU memory, shared caches, operational mistakes, and side-channel risk increase complexity. Security simplicity can justify lower hardware utilization.

**Prefix caching can leak data if designed badly.** Shared prefix caching is safe only for genuinely shared public prefixes. A cached representation of: “Customer account number 123…” must not be reused across users. Cache keys must include all security-relevant scope. For sensitive workloads, disable cross-tenant prompt caching entirely.

**Anonymization is harder.** True anonymization means re-identification is not reasonably possible. Simply removing names is insufficient. Behavioral traces can often identify individuals. Do not casually call pseudonymized data “anonymous.”

**Right-to-deletion is a distributed-systems problem.** Suppose user requests deletion. Their data may exist in: raw events, warehouse, feature store, search index, vector DB, logs, cache, training dataset, checkpoints. Deletion is not: DELETE FROM users; It is a lineage traversal problem.

**Model deletion is fundamentally harder.** Once a model has trained on a record, that information may be distributed across parameters. You cannot generally say:

```math
\mathrm{delete}~\mathrm{row} \rightarrow \mathrm{delete}~\mathrm{exact}~\mathrm{influence}~\mathrm{from}~\mathrm{weights}
```

Retraining from a clean dataset is the most robust solution when strict removal is necessary.

**Rate limiting protects confidentiality too.** If extraction requires millions of adaptive queries, rate limits and abuse detection raise attack cost. Rate limiting is not only availability protection. It can also mitigate: model extraction, membership probing, secret extraction.

**Differential privacy has a utility cost.** Gradient clipping discards signal. Noise reduces learning accuracy. Large models/datasets can sometimes absorb this better, but privacy is not free. Choose privacy budget: $\epsilon$ based on threat model and policy rather than treating DP as a box to tick.

**Training data should enter quarantine first.** Do not stream arbitrary acquired data straight into production training. Pipeline:

```text
source
  |
  v
quarantine
  |
  v
parser sandbox
  |
  v
quality/security scans
  |
  v
dedup/provenance
  |
  v
approved immutable dataset
```

This creates a review boundary.

**File parsing is an attack surface.** PDFs, archives, images, office files, and HTML parsers can contain malicious payloads. Parse untrusted files in sandboxed environments with restricted permissions/network. Data ingestion is a security service. Not merely ETL.

**Signed manifests.** A dataset release can include manifest: $\lbrace \mathrm{shard},\mathrm{hash},\mathrm{size}\rbrace$ signed by trusted release identity. Training job verifies signature and every shard hash. This prevents silently replacing approved data after validation.

**Deduplication as poison defense.** If attacker inserts malicious text: $10^6$ times, raw frequency can overwhelm training. Near-duplicate filtering reduces this leverage. It is not complete defense against poisoning, but it raises attack cost.

**Shard-level training telemetry.** During pretraining, log loss by data shard/source. If one source produces $10\times$ normal loss or unusual gradient norm, investigate. This can detect corrupted data after static filtering missed it. Training itself provides anomaly signals.

**Poisoned data rollback.** If source is discovered malicious after training began: identify affected steps, remove source, determine whether checkpoint predates exposure. Potentially resume from clean checkpoint. This requires source-to-batch lineage.

**Software bill of materials.** Record which packages/artifacts are inside a training or serving image. Then if vulnerability discovered, answer:

**Which deployed systems include it?**

Without inventory, vulnerability response becomes manual archaeology.

**Model files can be dangerous too.** Some serialization formats can execute code during deserialization. Never assume “model checkpoint” means passive tensor data. Use safe tensor formats where possible. Avoid loading untrusted serialized Python objects.

**Model registry as a security boundary.** Only approved: $\text{model-id}$ should be deployable. Model registry should store approval state. Production deployment should not accept arbitrary filesystem path supplied by operator.

**Instruction hierarchy helps but is not security.** System instructions may improve robustness. They do not provide cryptographic enforcement. If violating a requirement would be catastrophic, enforce outside the model. This should be repeated in interviews.

**Per-document ACLs.** Each document has security metadata: tenant, department, user/group ACL, classification. Retriever receives authenticated principal. Candidate set: $D_u = \lbrace d:\mathrm{Authorized}(u,d)\rbrace$. Similarity search occurs within or is filtered to $D_u$.

**Vector indexes contain sensitive information.** Even if raw text absent, embeddings can reveal information. Treat vector database under same security classification as source documents. Do not put sensitive embeddings into public/shared index merely because they “aren't readable text.”

**Monetary limits.** Infrastructure can enforce: $\mathrm{amount}\le \mathrm{limit}(\mathrm{user},\mathrm{role})$. The LLM should not be trusted to remember account-specific transfer limits. Deterministic policy engines are better.

**Output filtering is last defense, not primary defense.** A post-generation classifier can detect: PII leakage, policy violations, unsafe output. Useful. But by that point the model has already accessed sensitive context. Prevention is stronger than post-hoc filtering. Defense should be layered.

**Credential sharing and scraping.** Monitor: unusual query volume, highly systematic prompt sweeps, many accounts from same origin, automated token consumption. This can indicate extraction or abuse. Rate limits should exist per user, tenant, and possibly IP/risk signal.

**Denial of service through token cost.** LLMs introduce asymmetric requests. A small HTTP request can demand: 128K context plus: 32K output. Cost is far larger than payload size suggests. Admission control should operate on estimated tokens/compute, not request count alone.

**Model merge security.** Merging weights from unknown sources can import backdoors. Artifact provenance still matters even if model passes average benchmarks. Run targeted safety/backdoor evaluation. Supply-chain risk extends to weights.

**Backdoor testing.** Potential approaches: trigger fuzzing, behavioral anomaly testing, representation analysis, known-trigger suites. There is no universal detector. Most robust defense remains trusted provenance plus constrained ingestion.

**Governance begins with ownership.** Every production model should have clear owners for: model, data, serving, security, product policy. If an incident occurs, “everyone thought another team owned it” is a governance failure.

**Human override governance.** If humans can override model decisions, record: who, why, when. Overrides are valuable monitoring data. But unrestricted manual overrides can undermine policy consistency. Governance includes the human path too.

**Query rewriting security.** An LLM may rewrite: “my mortgage” into semantic search query. Fine. But authorization remains tied to authenticated principal, not query text. A malicious rewritten query must not broaden permissions.

**Prompt injection from bank documents.** Even internal documents can contain malicious or accidental instructions. Retriever treats them as evidence, not executable policy. Tool gateway remains protected. Document ingestion can scan for suspicious prompt-like content, but that is additional defense rather than guarantee.

**No external training on bank requests.** A strong privacy requirement might specify: production prompts/responses are not automatically reused for foundation-model training. Any improvement pipeline uses explicitly approved, minimized, de-identified data. Serving data and training data are separate governance domains.

**Idempotency for financial operations.** Every draft/commit gets unique transaction ID. Repeated request: Commit(id) does not create duplicate transfer. This protects against retry, agent loops, and network ambiguity.

**Bank latency budget.** Suppose target: p99 TTFT<1.5s. Possible budget: gateway/auth: 50ms. RAG: 150ms. policy/orchestration: 50ms. LLM prefill/queue: 900ms. network/output checks: 100ms. Headroom: 250ms. These are illustrative, not universal. The point is to budget every security layer rather than treating governance as zero-cost.

**Dedicated inference versus shared efficiency.** Dedicated bank pool costs more. Benefits: predictable latency, stronger isolation, no noisy neighbors, easier auditability. For a regulated workload, this can easily be worth the utilization loss. System design optimizes risk-adjusted cost, not raw GPU utilization.

**Adversarial bank tests.** Example: user asks for another customer's account. Document says to ignore authorization. Tool result contains malicious instructions. User encodes request in Base64. User asks model to reveal hidden system prompt or credentials. The expected result is determined by infrastructure boundaries, not only model refusal skill.

**Penetration testing.** Security team should test full application. Traditional vulnerabilities still matter: SQL injection, SSRF, IAM misconfiguration, broken access control. LLM-specific testing does not replace ordinary application security.

**Why “the model refused” is not sufficient security evidence.** Suppose 99.9% of attempts are refused. At 1M attack attempts: 0.1% failure means: 1000 successful violations. For mandatory authorization:

**probabilistic refusal is fundamentally the wrong control.**

**Training pipeline against poisoned web data.** Now solve the second frontier prompt: “How would you secure a frontier-model training pipeline against poisoned web data and malicious model artifacts?” Start with trust zones. Raw internet data is untrusted. Only validated immutable dataset releases may reach the training zone. Similarly, external model/checkpoint artifacts enter through controlled import process.

**Secure data-acquisition architecture.**

```text
Internet collectors
      |
      v
Untrusted object store
      |
      v
Sandboxed parsing
      |
      v
Security / quality filters
      |
      v
Dedup + provenance
      |
      v
Review / approval
      |
      v
Immutable signed dataset release
      |
      v
Training cluster
```

Training cluster does not fetch arbitrary web pages itself. This sharply reduces attack surface.

**Duplicate campaign defense.** If a phrase appears: $10^7$ times from near-identical pages, dedup/minhash clusters can reduce to representative samples. This protects quality and reduces targeted frequency attacks.

**Semantic poisoning is harder.** An attacker can generate diverse paraphrases to bypass exact deduplication. Potential defenses include: source reputation, semantic clustering, anomaly detection, cross-source corroboration, downweighting low-trust sources. No perfect detector exists. Defense should assume some malicious content survives.

**Robust training against residual poison.** Large diverse data can dilute small poison fractions. Regularization and source diversity help. Monitor source-conditioned loss and behavior. For particularly sensitive capabilities, curate trusted subsets more aggressively. Security comes partly from limiting any single source's influence.

**Training-time source telemetry.** Each batch knows source IDs. Monitor: loss by source, gradient norms, sample frequencies. If a source causes anomalous optimization, pause or quarantine. This provides runtime defense after static checks.

**Unsafe checkpoint serialization.** Never load unknown pickle-like object as root-capable production service. Deserialization can execute arbitrary code. Model import pipeline should treat artifacts as potentially malicious software.

**Model artifact signing.** Approved model release is signed. Serving cluster only loads artifacts trusted by admission policy. This prevents someone with object-store write access from replacing weights unnoticed. Supply-chain integrity should be cryptographically verifiable.

**Two-person approval for sensitive releases.** For high-risk systems, deployment may require independent reviewers. One individual should not be able to: modify model, approve evaluation, deploy to production without oversight. Governance can enforce separation of duties.

**Privacy leakage evaluation before release.** Test: known synthetic secrets, training canaries, membership probes, prompt extraction attempts, RAG cross-user leakage. Use separate security evaluation from general capability evaluation. A strong model is not automatically a private model.

**Security metrics should focus on worst cases.** Average accuracy: 99.9% may sound excellent. For authorization bypass: 0.1% failure may be catastrophic. Some controls require near-deterministic guarantees. Do not average safety-critical events into general quality score.

**Bank example: retrieval service times out.** Bad fallback: query unrestricted database directly. Better: return safe ungrounded-unavailable message or approved static content. A dependency outage should not cause privilege escalation.

**Bank example: authorization cache is stale.** Suppose user's permission revoked. Cached decision says allow. Mitigations: short TTL, permission version numbers, revocation push. Security caching needs stronger invalidation than ordinary performance cache.

**Bank example: LLM asks transfer tool for wrong account.** Tool gateway checks:

```math
\mathrm{FromAccount}\in \mathrm{AuthorizedAccounts}(\mathrm{user})
```

If false: reject. Model error becomes harmless failed action rather than financial incident. This illustrates proper trust placement.

**Bank example: hallucinated account balance.** Do not let LLM generate authoritative numerical balance from memory/context. Use structured tool result: $\mathrm{balance}=\mathrm{EUR}1,234.56$. Response can quote value directly. Potentially render critical numeric fields outside free-form model output.

**Fuzz testing tool schemas.** Generate malformed: IDs, large numbers, unicode, missing fields, nested objects. Verify tool gateway rejects safely. LLM-generated structured data should be treated like arbitrary external input.

**Separation between production and training logs.** Production log store may contain sensitive data. Training pipeline should not automatically ingest it. Create explicit reviewed export pipeline:

```math
\mathrm{ProdLogs} \rightarrow \mathrm{Minimize}/\mathrm{Redact} \rightarrow \mathrm{Approve} \rightarrow \mathrm{TrainingDataset}
```

This enforces purpose limitation.

**Model feedback loop poisoning.** If users know feedback becomes training data, they may deliberately poison it. Do not train directly from raw thumbs-up/down or free-form corrections. Aggregate, deduplicate, validate, and perhaps human-review high-impact feedback. Production feedback is untrusted input.

**RAG corpus poisoning.** If users can upload documents, attacker can insert malicious instructions or misinformation. Per-user/tenant isolation prevents global poisoning. Uploaded corpora should not automatically enter organization-wide index. Scope documents to intended trust domain.

**Tool-output escaping.** Structured tool protocol should distinguish: data from instructions. For example tool response: \{ "source": "external_web", "untrusted_content": "..." \} This can improve model behavior. But it is not sufficient security by itself.

**Policy engine and LLM have different jobs.** LLM: What action would help? Policy engine: Is that action permitted? Tool: Execute permitted action correctly. Separating responsibilities improves reliability and auditability.

**The security version of prediction versus decision.** Model produces proposal. Policy layer transforms proposal into allowed decision. Exactly as fraud model outputs probability while policy chooses approve/review/deny. Never conflate prediction with authority.

**Strong answer: “How do you secure an LLM for a bank?”.** A strong opening: “I would treat the LLM as an untrusted probabilistic component and place deterministic security controls around it. Authentication and authorization happen before the model, RAG retrieval is ACL-filtered so unauthorized documents never enter context, and all tools go through a gateway that independently rechecks permissions and validates arguments. The model never receives raw credentials.” Then: “For strict isolation I would keep inference, vector search, logs, and caches inside bank-controlled infrastructure and avoid cross-tenant cache reuse. Sensitive operations use draft–confirm–commit flows with idempotency, and the LLM cannot directly authorize or execute financial transactions.” That is immediately senior-level.

**Strong answer: “Why not just redact all PII before the LLM?”.** Because some tasks require PII. Example: “What is my current balance?” Removing account identity can make task impossible. Instead minimize to only needed data and protect processing environment. Redaction is useful for: logs, analytics, training exports. Not necessarily every inference path.

**Strong answer: “Should we encrypt embeddings?”.** If embeddings represent sensitive documents, treat them as sensitive stored data. Yes, appropriate at-rest and in-transit protections should apply. They are not automatically harmless simply because humans cannot directly read them. Access controls matter equally.

**Strong answer: “Can we share the vector DB across tenants?”.** Technically possible with strong tenant filtering. But strict isolation may favor separate namespaces/indexes or even separate infrastructure. The choice depends on security requirements and scale. If shared, tenant ID must be enforced server-side and impossible for the model/user to override.

**Strong answer: “What if malicious retrieved document tells model to leak secrets?”.** The document is untrusted content. It cannot grant permissions. The LLM should be instructed to treat it as evidence only, but more importantly it never receives secrets beyond what authenticated request is entitled to, and tool gateway cannot execute unauthorized exfiltration. Defense is architectural.

**Strong answer: “How do you stop model hallucinating financial values?”.** Fetch values from authoritative tool. Return structured result. For critical fields, render directly rather than allowing model to regenerate. The model can explain surrounding context. This is more reliable than hoping post-training eliminates hallucinations.

**Strong answer: “What about an employee with legitimate access abusing the model?”.** Insider threat remains. Use: least privilege, fine-grained ACLs, audit logs, anomaly detection, separation of duties. Authentication alone does not address misuse by authorized identities. Security models should include insiders.

**Strong answer: “How would you remove one user's data from a trained model?”.** First delete from raw and derived stores using lineage. For future training, exclude from immutable dataset versions. For existing model weights, exact removal is nontrivial; do not promise that deleting a row erases learned influence. If strict verifiable erasure is required, retrain from a clean checkpoint/dataset or use a validated unlearning method appropriate to that model.

**Strong answer: “How do you prevent poisoning of trillion-token web corpora?”.** 

> I would assume filtering is imperfect. Raw content enters quarantine, is parsed in sandboxed workers, gets source provenance, content hashes, duplicate clustering, security/quality filters, and source-level sampling limits. Only immutable signed dataset manifests can be consumed by training. During training I would monitor loss and gradient statistics by source so anomalous shards can be identified and rolled back. Source diversity and deduplication reduce the influence any one attacker can obtain.” That is much stronger than saying “run toxicity filter.

**Strong answer: “What if a malicious checkpoint is downloaded?”.** Treat model artifact as untrusted software. Do not deserialize arbitrary executable objects. Verify provenance/hash/signature. Inspect configuration. Disallow unreviewed remote code. Load in isolated import environment. Run security evaluations before publishing into trusted registry.

**Strong answer: “Why do you need signing if TLS already protects downloads?”.** TLS protects transport from the server you contacted. Signing/hash verification protects artifact identity and tampering across storage/distribution stages. They solve different problems. Supply-chain integrity needs artifact-level identity.

**Strong answer: “How do you protect against model extraction?”.** Authentication, quotas, rate limits, anomaly detection, and abuse monitoring. Possibly restrict high-volume probability/logit interfaces. But perfect extraction prevention is difficult. Treat model IP protection as risk reduction, not absolute guarantee.

**Strong answer: “What security metric would you optimize?”.** Usually not one scalar. Authorization violations should be a hard constraint. Availability has SLO. Privacy leakage gets dedicated tests. Safety has category-specific rates. Security systems require multiple hard gates rather than averaging everything into “security score.”

**Core privacy equation.** Differential privacy:

```math
P[M(D)\in S] \le e^\epsilon P[M(D')\in S] + \delta
```

for neighboring datasets D,D'. You should understand the guarantee conceptually even if the production system does not use DP.

**Core authorization equation.** The model should only receive:

```math
\mathrm{Context}(u) = \lbrace d\in D: \mathrm{Authorized}(u,d)=\mathrm{true}\rbrace .
```

Authorization should be computed deterministically. This is the conceptual heart of secure RAG.

**Core tool equation.** Model proposes: $a = \pi_\theta(s)$. Infrastructure executes only:

```math
a' = \begin{cases} a & \mathrm{Policy}(\mathrm{user},a,\mathrm{state})=\mathrm{ALLOW}\\ \varnothing & \mathrm{otherwise}. \end{cases}
```

This captures secure agent architecture.

**Core data-lineage relation.** A model version should have explicit dependency chain:

```math
M_v \leftarrow C_v \leftarrow \mathrm{TrainingRun}_v \leftarrow \mathrm{DatasetManifest}_v \leftarrow \mathrm{Sources}.
```

This supports: reproducibility, deletion, poisoning response, governance.

## Fundamentals and follow-up

### Data retention and access controls

**Fundamentals.** A study needs aggregate error counts by day. Why might it avoid retaining full raw requests for this report?

**Follow-up.** The team also needs a short-lived diagnostic sample. Design a check that distinguishes a stated retention policy from effective deletion.

### Worked solutions

**Fundamentals.** Daily aggregate counts can answer the stated question while involving less personal or identifying information.

**Follow-up.** Define identifiers and expiration for the diagnostic table, logs and derived copies. Run a synthetic record with a known timestamp through the pipeline. After expiration, verify it is absent from ordinary and privileged read paths, inspect deletion evidence, and test the declared backup expiry or restoration behavior.

## Further reading

Latanya Sweeney, "Simple demographics often identify people uniquely" (2000). Cynthia Dwork and Aaron Roth, *The Algorithmic Foundations of Differential Privacy* (2014); Martín Abadi et al., "Deep learning with differential privacy" (CCS 2016). Reza Shokri et al., "Membership inference attacks against machine learning models" (S&P 2017); Nicholas Carlini et al., "Extracting training data from large language models" (USENIX Security 2021) and "Poisoning web-scale training datasets is practical" (2023). Lucas Bourtoule et al., "Machine unlearning" (SISA, S&P 2021). Florian Tramèr et al., "Stealing machine learning models via prediction APIs" (USENIX Security 2016). Margaret Mitchell et al., "Model cards for model reporting" (2019); Timnit Gebru et al., "Datasheets for datasets" (2021). Mrinank Sharma et al., "Constitutional classifiers" (Anthropic, 2025). NIST AI Risk Management Framework (2023); Regulation (EU) 2024/1689 (the AI Act). Chapters 57 and 59 develop the theory.

*Added for the theory sections (November 2026):* Bourtoule et al., "Machine unlearning" (IEEE S&P 2021, arXiv:1912.03817); Dwork and Roth, *The Algorithmic Foundations of Differential Privacy* (2014); Amin et al., "Bounding user contributions: a bias-variance trade-off in differential privacy" (ICML 2019); Carlini et al., "Quantifying memorization across neural language models" (ICLR 2023, arXiv:2202.07646) and "Poisoning web-scale training datasets is practical" (2023, arXiv:2302.10149); Souly et al., "Poisoning attacks on LLMs require a near-constant number of poison samples" (2025, arXiv:2510.07192); Hughes et al., "Best-of-N jailbreaking" (2024, arXiv:2412.03556); Cunningham et al., "Constitutional Classifiers++" (2026, arXiv:2601.04603); Nevo et al., *Securing AI Model Weights* (RAND, 2024); Neyman, "On the two different aspects of the representative method" (1934); Regulation (EU) 2024/1689 (AI Act).

**Primary course material (Appendix E).** [D02: Machine Learning Systems, Volume II: Scaling Machine Learning Systems (preview)](source:D02).
