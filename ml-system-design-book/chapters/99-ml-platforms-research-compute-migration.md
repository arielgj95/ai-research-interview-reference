# Shared ML platforms, research compute, and zero-downtime migration

A team moves a feature store while the old one is still serving requests. Copying the stored data finishes at noon, but the live log keeps receiving clicks, corrections and deletions. A safe handover has to say which changes the new store has applied and what would happen if the team switched back.

The same need for explicit state runs through platform design. Decide who owns a dataset, job, model or release. Then give each handoff a condition you can test with a real request and recover after an interrupted operation.

## Designing a shared ML platform

**Start from personas and workloads.** A platform serves applied scientists iterating on models, ML engineers operating production systems, data engineers maintaining pipelines, analysts, and researchers running large experiments. Workloads include batch feature computation, streaming features, notebook exploration, hyperparameter sweeps, large distributed training, batch inference, low-latency online serving, LLM serving, evaluation, and monitoring. Their requirements conflict: low-latency serving needs isolation and reserved capacity, research needs flexibility and burst capacity, production pipelines need stability and reproducibility. A good platform standardizes the **control plane** (identity, metadata, scheduling, lineage, governance, observability) and specializes the **execution planes** (separate runtimes for online serving, batch, training), rather than forcing one runtime on everything.

**Layers.** The platform's layers mirror the lifecycle of earlier chapters: an event and data platform (logs, schemas, quality checks, Chapter 72), a feature platform (Chapter 73), training orchestration and experiment tracking (Chapter 75), an evaluation service (Chapter 95), a model and artifact registry, serving (Chapters 76 and 89), monitoring (Chapter 77), and experimentation (Chapter 96). Each layer exposes stable interfaces so that teams can use some layers and not others: a team with an unusual model should be able to bring its own training code while still using the registry, serving and monitoring.

**A common object model** ties the layers together. A **project** (or workspace) is the unit of ownership, access control and cost attribution. A **dataset** is a versioned **manifest**, a list of immutable files or a table snapshot with its schema and lineage, rather than a copy, so that datasets are cheap to create and exactly reproducible. A **feature** is a definition with owner, freshness tier and versions. A **job** is a specification of code (a container image and entry point), resources, data inputs and configuration. An **artifact** is an immutable, content-addressed output (a model, an index, a calibration map) with lineage to the job, data and code that produced it. An **evaluation** links an artifact to results on versioned suites. A **release** is a compatible bundle of artifacts with approvals (Chapter 76). Uniform objects make lineage queries possible ("which production models were trained on data from this source?") and enable governance.

**Multi-tenancy and isolation.** Teams share infrastructure, so the platform must isolate them in several senses: **security** (a team can access only data and artifacts it is authorized for, with short-lived credentials, Chapter 97), **performance** (one team's job cannot starve another's serving traffic: resource quotas, separate serving pools, priority classes, noisy-neighbour detection), **failure** (one team's bad deployment or runaway job cannot take down shared components: bulkheads, rate limits on shared services, Chapter 70), and **cost** (resource use is attributed to projects). The platform's own **control plane** (scheduler, metadata database, registry) must be highly available, because its failure stops every team.

**Governance** is built into the platform rather than added by each team: data-use policies attached to datasets (purpose limitations, regional constraints, sensitivity labels that propagate to derived features), deletion lineage (Chapter 97), approval workflows for production promotion, audit logs of access and changes, and standard documentation.

## The research-compute platform

A frontier research organization runs a fleet of tens of thousands of accelerators shared by thousands of researchers, with workloads ranging from a single-GPU notebook to a multi-thousand-GPU pretraining run (Chapter 90). Its success metrics are research throughput (useful experiments completed), **goodput** (the fraction of allocated accelerator time doing useful work that survives), fairness, predictability (researchers can plan), and cost.

**Job specification.** A job declares its resources (accelerator type and count, CPU, memory, storage), topology requirements (whole servers, a single network pod), priority class, preemptibility, maximum runtime, checkpointing behaviour, data dependencies, and an immutable environment (container image digest, code commit, configuration). **Immutable experiment identity**, a hash of these inputs, makes results reproducible and allows the platform to deduplicate identical runs.

**Scheduling.** Distributed jobs need **gang scheduling** (all workers start together, Chapter 71) and **topology-aware placement** (tensor-parallel groups within servers, data-parallel groups under few switches, Chapter 98). **Fragmentation**, free accelerators scattered across partially used servers, makes large jobs wait despite enough total free capacity; bin-packing small jobs onto the same servers, and reserving whole servers or pods for large jobs, reduce it. **Backfilling** lets smaller jobs run while a large job waits for its reservation, provided they finish before the reservation starts (EASY backfilling), which requires runtime estimates; estimates are often wrong, so the platform enforces declared maximum runtimes or preempts backfilled jobs at the reservation time. The laboratory compares first-in-first-out scheduling with backfilling. **Reservations** for frontier-scale jobs are planned in advance, with capacity set aside and prepared (health-checked, network validated).

**Quotas and fairness.** Teams receive quotas (guaranteed shares) and may **borrow** idle capacity beyond them, which is reclaimed by preemption when the owner needs it. Fairness across teams with different resource mixes can follow **dominant resource fairness**, which equalizes each team's share of its most demanded resource (Ghodsi et al., 2011). Pure fairness can conflict with research priorities (a critical run should not wait for fairness), so priority classes and explicit reservations coexist with fair sharing. **Hoarding** (reserving accelerators "just in case") and idle interactive sessions are reclaimed automatically after inactivity.

**Preemption** is essential for borrowing and priorities, and costs the preempted job its progress since the last checkpoint plus restart time. The platform defines a **checkpoint contract**: preemptible jobs must checkpoint on a signal within a grace period, and the scheduler sends the signal before preempting, so preemption costs only seconds of work (Chapter 75). Simultaneous checkpointing by many jobs can overwhelm storage (**checkpoint storms**), so preemptions are staggered and checkpoint writes asynchronous.

**Interactive work.** Researchers develop in notebooks and interactive sessions on accelerators, which are often idle; the platform offers small interactive allocations, reclaims idle ones, and makes it easy to turn a notebook into a reproducible batch job.

**Health and failures.** An **accelerator health service** runs pre-flight checks before allocating nodes (GPU diagnostics, interconnect bandwidth tests, NCCL tests across the job's nodes) and scores node health from error counters, so that failing nodes are drained before they fail jobs. A **failure taxonomy** distinguishes user errors (code exceptions, out-of-memory), infrastructure failures (hardware, network, storage), and preemptions, with automatic retries for infrastructure failures (on different nodes) but not for user errors; the platform extracts the **earliest error** from thousands of rank logs, because the first failing rank explains the job's failure while the others report only consequences. **Startup time** (pulling large container images, loading data, compiling kernels) is reduced with image caching, compilation caches keyed by model and shape, and data locality.

**Cost attribution.** Usage is attributed to projects in a normalized unit (accelerator-hours weighted by accelerator type), reported as **showback** (visibility) or **chargeback** (budgets), with goodput reported alongside allocation so that waste is visible.

## The cost of making room for a large job

A frontier run that needs hundreds of GPUs at once cannot start until they are free together, and in a busy cluster the scheduler must create that room. Two policies are available, and their costs follow from renewal theory. **Draining** stops placing new work on the GPUs reserved for the large job and waits for the jobs running there to finish. A job found running at a random moment is a length-biased sample (long jobs are more likely to be running, the inspection paradox), and its remaining runtime has mean

```math
\mathbb E[R]=\frac{\mathbb E[T^2]}{2\thinspace\mathbb E[T]},
```

larger than the mean runtime when runtimes are variable. The reservation starts when the *last* of the $m$ jobs on the reserved GPUs finishes, at the maximum of $m$ residuals, and every GPU freed earlier idles until then: the idle cost is $g\sum_j(\max_iR_i-R_j)$ GPU-hours for jobs of $g$ GPUs. With heavy-tailed runtimes the maximum is close to the runtime limit, which is why clusters enforce maximum runtimes and why **backfilling** (running short jobs with declared runtimes on the idle GPUs, provided they end before the reservation starts, as in EASY backfilling) matters during drains. **Preemption with checkpoints** instead signals the running jobs to save state and stops them: the reservation starts within minutes, and the cost is the work since each job's last checkpoint (half an interval on average) plus the time to save and restart, multiplied by the GPUs involved. The comparison favours preemption by orders of magnitude whenever jobs honour a checkpoint contract, which is why research clusters make the contract a condition of using preemptible capacity.

```python
import numpy as np

# Lab 99.A: freeing 512 GPUs for a large job in a busy cluster: drain or preempt with checkpoints.
r99a_rng = np.random.default_rng(9901)
R99A_JOBS, R99A_G = 64, 8                         # jobs occupying the 512 GPUs to be freed, 8 GPUs each
r99a_T = np.minimum(r99a_rng.lognormal(np.log(6.0), 1.2, 400_000), 72.0)   # runtimes (h), median 6 h, 72 h limit
r99a_p = r99a_T/r99a_T.sum()                       # a running job is found with probability proportional to its length
print(f"mean runtime {r99a_T.mean():.2f} h; mean residual of a running job E[T^2]/(2E[T]) = "
      f"{np.mean(r99a_T**2)/(2*r99a_T.mean()):.2f} h")
R = r99a_rng.choice(r99a_T, size=(2000, R99A_JOBS), p=r99a_p)*r99a_rng.random((2000, R99A_JOBS))   # residual runtimes
r99a_start = R.max(axis=1)                         # the reservation starts when the last job finishes
r99a_idle = R99A_G*np.sum(r99a_start[:, None] - R, axis=1)   # GPU-hours left idle while waiting
print(f"drain: reservation starts after {r99a_start.mean():.1f} h on average (p90 {np.quantile(r99a_start, .9):.1f} h); "
      f"{r99a_idle.mean():.0f} GPU-hours idle unless backfilled")
for r99a_ckpt in (0.5, 2.0):
    r99a_lost = R99A_JOBS*R99A_G*(r99a_ckpt/2 + 1/6)    # half an interval of work plus 10 min to stop and restart
    print(f"preempt with checkpoints every {r99a_ckpt} h: starts within minutes, {r99a_lost:.0f} GPU-hours of work lost")
```

With runtimes of median 6 hours capped at 72 (mean 11.33 h), a running job has 14.88 hours left on average, and draining 64 eight-GPU jobs makes the large job wait 64.5 hours on average (p90 71.0 h) while 25,429 GPU-hours sit idle unless backfilled. Preempting jobs that checkpoint every 30 minutes costs 213 GPU-hours of lost work, every two hours 597, and the reservation starts within minutes.

## Fair sharing of several resources

Fairness over one resource is a simple share; ML jobs consume several (GPUs, CPU cores, host memory, network, storage bandwidth) in different proportions, and dividing each resource equally wastes capacity and can be gamed. **Dominant resource fairness** (Ghodsi et al., 2011) defines a user's **dominant share** as the largest of its shares of the resources, $\max_r a_{ur}/C_r$, and equalizes dominant shares. With divisible tasks it is computed by **progressive filling**: repeatedly give a task to the user with the smallest dominant share whose next task still fits. DRF has four properties that make it the standard answer: **sharing incentive** (each of $n$ users is at least as well off as with a $1/n$ slice of every resource), **strategy-proofness** (no user gains by misreporting its demands), **envy-freeness** (no user prefers another's allocation), and **Pareto efficiency** (no user can get more without another getting less). Asset fairness (equalizing the sum of shares across resources) and per-resource equal division each violate at least one of these. Practical schedulers add weights for contracted shares, indivisibility of tasks (a job gets eight GPUs or none), topology constraints, and heterogeneity: a job that runs three times faster on newer GPUs should have its share measured in effective throughput, as heterogeneity-aware policies such as Gavel do (Narayanan et al., 2020), and a job whose throughput depends on its allocation can be co-scheduled with its batch size, as Pollux does (Qiao et al., 2020).

```python
# Lab 99.B: dominant resource fairness by progressive filling, and why per-resource fairness is not enough.
def r99b_drf(capacity, demands, max_tasks=10_000):
    """Repeatedly give one task to the user with the smallest dominant share whose next task still fits."""
    cap = np.array(capacity, float); used = np.zeros_like(cap)
    tasks = {u: 0 for u in demands}
    for _ in range(max_tasks):
        shares = {u: max(tasks[u]*np.array(d)/cap) for u, d in demands.items()}
        fits = [u for u, d in demands.items() if np.all(used + np.array(d) <= cap + 1e-9)]
        if not fits:
            break
        u = min(fits, key=lambda v: shares[v])
        tasks[u] += 1; used += np.array(demands[u])
    return tasks, used/cap

# The example of Ghodsi et al.: 9 CPUs and 18 GB; A needs <1 CPU, 4 GB> per task, B needs <3 CPU, 1 GB>.
r99b_t, r99b_util = r99b_drf([9, 18], {'A': [1, 4], 'B': [3, 1]})
print(f"DRF on <9 CPU, 18 GB>: tasks {r99b_t}, utilization {np.round(r99b_util, 2).tolist()}")
# A cluster of 64 GPUs, 1,024 CPU cores and 8 TB of host memory shared by three teams.
r99b_cap = [64, 1024, 8192]
r99b_dem = {'training (8 GPU, 64 CPU, 512 GB)': [8, 64, 512], 'preprocessing (0 GPU, 32 CPU, 64 GB)': [0, 32, 64],
            'serving (1 GPU, 8 CPU, 256 GB)': [1, 8, 256]}
r99b_t, r99b_util = r99b_drf(r99b_cap, r99b_dem)
for u, n in r99b_t.items():
    d = np.array(r99b_dem[u])*n/np.array(r99b_cap)
    print(f"  {u:38s} {n:3d} tasks, shares GPU {d[0]:.2f} CPU {d[1]:.2f} memory {d[2]:.2f} (dominant {d.max():.2f})")
print(f"  utilization GPU {r99b_util[0]:.2f}, CPU {r99b_util[1]:.2f}, memory {r99b_util[2]:.2f}")
# Strategy-proofness: serving inflates its CPU demand to 64 per task. Does it gain tasks?
r99b_lie = dict(r99b_dem); r99b_lie['serving (1 GPU, 8 CPU, 256 GB)'] = [1, 64, 256]
print(f"  serving claims 64 CPU per task: {r99b_drf(r99b_cap, r99b_lie)[0]['serving (1 GPU, 8 CPU, 256 GB)']} tasks "
      f"(truthful: {r99b_t['serving (1 GPU, 8 CPU, 256 GB)']})")
```

In Ghodsi et al.'s example, A receives three tasks and B two, giving both a dominant share of two thirds, with CPUs fully used. In the three-team cluster, preprocessing and serving end with dominant shares of 0.53 (CPU and memory respectively) and training with 0.62 of the GPUs: once CPUs and memory are exhausted, training's next GPU task still fits, and giving it to training harms no one, as Pareto efficiency requires; GPUs are 89% used and CPU and memory 98%. When serving inflates its CPU demand from 8 to 64 cores per task, it receives 6 tasks instead of 17: misreporting does not pay.

## The release architecture: from checkpoint to production

A trained checkpoint is not a deployable model. The **release pipeline** converts it into a deployment artifact and moves it to production. It selects a candidate checkpoint by evaluation (Chapter 95); **converts** it for serving (weights reshaped for the serving engine's tensor-parallel layout, quantized with calibration and validated for quality, tokenizer and chat template bundled); runs **evaluation gates** on the converted artifact, not only on the training checkpoint, because conversion and quantization can change behaviour; runs **safety evaluations** and attaches safeguard configurations (Chapter 97); reserves **capacity** in each region (the new model may need more or different hardware); **distributes** the artifact to serving regions (Chapter 76); and rolls out through shadow, canary and staged ramps by region and product, with dashboards comparing the new model with the old on quality, safety signals, latency, cost and output length (Chapter 89). The **release object** records every component (weights hash, conversion recipe, serving configuration, safeguards, evaluation results, approvals), and rollback switches the release pointer back. Model routers and dependent products are updated in coordination, since a new model may change tool-calling behaviour or output formats that integrations rely on.

## Zero-downtime migration

Migrating a live machine-learning system, for example moving a recommender from an old feature store and serving stack to a new one, is risky because the old system's behaviour is defined implicitly by its code, data and state, and small semantic differences change predictions silently. A disciplined migration follows a sequence.

**Define invariants.** What must not change (or may change only within tolerances): feature values, prediction distributions, rankings, latency, availability, business metrics. Decide explicitly whether the migration should preserve semantics exactly (a pure infrastructure change) or deliberately change them (a new feature definition); mixing the two makes verification impossible, so semantic changes are separated into their own later step.

**A migration control plane and state machine.** The migration proceeds through states (new system built, dual-writing, backfilled, verified in shadow, serving a canary, ramping, fully migrated, old system decommissioned), with the current state recorded durably and transitions gated by checks. The old system stays intact until the end; destroying it early removes the ability to roll back.

**Dual writes anchored in a canonical log.** Writing every update to both the old and the new store from application code is fragile: one write can fail, ordering can differ, and the stores diverge silently. A better pattern makes a **canonical event log** the source of truth: both systems consume the same log (with event identifiers for idempotency, Chapter 70), so they process the same events in the same order, and divergence can be detected by comparing their outputs for the same event time. **Schema evolution** follows **expand and contract**: add new fields alongside old ones, migrate readers, then remove old fields only after no reader depends on them.

**State bootstrap.** The new system needs historical state (counters over 30 days, user histories). It is built from a **snapshot plus log** replay: load a consistent snapshot, then replay the log from the snapshot's position, switching to live consumption without gaps or duplicates. Whether to recompute state from raw events or transform the old system's state depends on whether the old state's semantics are well understood; recomputation from events is cleaner but must reproduce windowing, late-event handling and default values exactly.

**Verify equivalence.** Compare the two systems' outputs on the same inputs: **feature by feature** (exact equality for discrete values, tolerances for floating point, with attention to null and default semantics, which differ subtly between systems), then **complete feature vectors**, then **predictions** of the same model fed by each (distribution comparisons, rank overlap of top-$`k`$ results, Chapter 77), with **factorial isolation** when several components change (swap one component at a time to attribute differences). **Dual reads** or **shadow reads** query the new system alongside the old on live traffic without affecting responses, which must not add latency to the live path (asynchronous, sampled). The laboratory implements a parity report.

**Embedding and index migrations** are special (Chapters 73 and 82): the new index is built before cutover, kept fresh by dual-writing new items and tombstoning deletions during the build, published atomically with its query encoder, and verified by shadow queries comparing candidate sets and by candidate-support analysis (which items each system can retrieve).

**Feedback-loop contamination.** If the new system changes what users are shown, it changes the training data of every model trained on logs (Chapter 72). During migration experiments, models should be frozen or trained per arm, logs should record which system served each request (logging-policy provenance), and items the new system did not show must not be treated as negatives for it.

**Canary, ramp and rollback.** Traffic moves to the new system in deterministic, sticky assignments (so users do not flip between systems within a session), in stages, with **durable ramp state** and **automatic rollback** on guardrail breaches. Stateful services complicate rollback: if the new system wrote state that the old one cannot read, rollback loses it, so new-only state changes are avoided until the old system is decommissioned, or are written in both formats. **Capacity** for the new system is provisioned before ramping, and **cold caches** in the new system are warmed before traffic arrives. **Compatibility adapters** (translating old feature formats or APIs) carry an expiry date so they do not become permanent debt. Finally, the old system is decommissioned only after the new one has run at full traffic for a defined period.

### Check both log partitions before cutover

The current feature store has applied events through offset 120 in partition A and 45 in partition B. At a proposed handover, the new store reports offsets 122 and 43. Adding the numbers gives 165 for both stores. That sum hides the lag in partition B. Offsets count positions in separate ordered streams, so being ahead on A cannot make up for missing B's updates.

Record the required cutover position as a pair, $(120,45)$. Check both coordinates. The new store must show that it has applied every event through each required position. If event 44 arrives before event 43, record the gap and advance the applied position once both are in the derived state. After catching up, compare the two stores at a common read point. A store that has already processed additional events can legitimately give different values, so use a snapshot or replayable trace for the comparison.

In the interview follow-up, ask what happened at offsets 44 and 45 on B. One may be a deletion. A row-count comparison might pass if another user was inserted at the same time. Compare stable keys, value units, missing values and deleted records in the changed partition. Keep rollback current by continuing to consume the same canonical stream until the old path can safely be retired.

```python
required = {"A": 120, "B": 45}

def reached_cutover(applied_through, required_through):
    return all(applied_through.get(partition, -1) >= offset
               for partition, offset in required_through.items())

unready = {"A": 122, "B": 43}
assert sum(unready.values()) == sum(required.values())
assert not reached_cutover(unready, required)
assert not reached_cutover({"A": 122}, required)
assert reached_cutover({"A": 122, "B": 45}, required)
```

## How much shadow traffic proves parity

The parity report of a migration is a statistical claim, and its strength depends on how the comparisons are sampled. **Zero mismatches bound a rate, not prove its absence**: if $n$ independent comparisons show no mismatch, the one-sided 95% upper bound on the mismatch rate is about $3/n$ (the rule of three of Chapter 94), so 500 clean comparisons bound a segment's rate below 0.6%, not at zero. **Uniform samples miss segment-specific bugs**: semantic differences are usually confined to a cell (one country's currency rounding, one platform's default value, one event type's late-arrival handling). If a bug affects a fraction $m$ of the requests in a segment that carries a share $q$ of traffic, a uniform sample of $n$ comparisons detects it with probability $1-(1-qm)^n$, small when $q$ is small. **Stratified sampling** by segment, with a minimum number of comparisons per cell, gives each cell its own bound and detects such bugs with probability $1-(1-m)^{n_h}$. **Multiplicity**: comparing hundreds of features and segments with statistical tests at a fixed level produces false alarms (Chapter 95's union alarms), so parity checks use exact equality for discrete values and tolerances derived from numerics for floating-point values, not significance tests. **Tolerances from rounding analysis**: two correct implementations of the same floating-point feature differ when they sum in different orders; recursive summation of $n$ terms has a relative error bound of about $nu$ for positive terms ($u$ the unit roundoff, $2^{-24}$ in single precision), and typical errors are far smaller, of order $\sqrt nu$. A tolerance set at the bound passes reorderings and still catches semantic changes larger than the bound; a change smaller than the bound (a 0.01% scaling, say) needs a tighter, empirically calibrated tolerance or an exact reference computation.

**Laboratory.** Forty segments with Zipf-like traffic shares; a bug changes features in 10% of the requests of the smallest segment; 20,000 shadow comparisons a day, uniform or 500 per segment. Then 2,000 features, each a sum of 4,096 positive float32 terms, computed in two orders.

```python
# Lab 99.C: parity testing for a migration. Detecting a segment-specific bug, and floating-point tolerances.
r99c_rng = np.random.default_rng(9921)
R99C_SEGMENTS = 40                                   # e.g. country x platform cells
r99c_share = 1/np.arange(1, R99C_SEGMENTS + 1)**2; r99c_share /= r99c_share.sum()   # Zipf-like traffic shares
r99c_bad = int(np.argmin(r99c_share))                # the bug hits the smallest segment
R99C_RATE = 0.1                                      # share of that segment's requests whose features differ
R99C_BUDGET = 20_000                                 # shadow comparisons per day
print(f"buggy segment carries {100*r99c_share[r99c_bad]:.3f}% of traffic")
r99c_uniform = 1 - (1 - r99c_share[r99c_bad]*R99C_RATE)**R99C_BUDGET
r99c_strat = 1 - (1 - R99C_RATE)**(R99C_BUDGET//R99C_SEGMENTS)
print(f"P(detect) with uniform sampling {r99c_uniform:.3f}; with {R99C_BUDGET//R99C_SEGMENTS} samples per segment {r99c_strat:.3f}")
r99c_sim = np.mean([np.any(r99c_rng.random(r99c_rng.binomial(R99C_BUDGET, r99c_share[r99c_bad])) < R99C_RATE)
                    for _ in range(4000)])
print(f"simulated uniform detection {r99c_sim:.3f}; zero mismatches in 500 samples of a segment bound its rate below {3/500:.3f}")

# Floating point: the same 4,096-term feature sum computed in two orders in float32.
r99c_x = r99c_rng.lognormal(0, 1, (2000, 4096)).astype(np.float32)
r99c_a = r99c_x.sum(axis=1, dtype=np.float32)
r99c_b = r99c_x[:, ::-1].cumsum(axis=1, dtype=np.float32)[:, -1]          # sequential sum in reverse order
r99c_rel = np.abs(r99c_a - r99c_b)/np.abs(r99c_a)
r99c_u = np.finfo(np.float32).eps/2
r99c_tol = 4096*r99c_u                                # worst-case bound n*u for a recursive sum of positive terms
print(f"reordering: {np.mean(r99c_a != r99c_b):.3f} of features differ bitwise; max relative difference {r99c_rel.max():.2e}; "
      f"bound n*u = {r99c_tol:.2e}")
r99c_bugged = r99c_b*(1 + 1e-3)                       # a real semantic change of 0.1%
print(f"tolerance n*u flags reorderings in {np.mean(r99c_rel > r99c_tol):.3f} of features and the 0.1% change in "
      f"{np.mean(np.abs(r99c_a - r99c_bugged)/np.abs(r99c_a) > r99c_tol):.3f}")
```

The buggy segment carries 0.039% of traffic, so a day of uniform sampling detects the bug with probability 0.538 (simulated 0.553), while 500 comparisons per segment detect it with probability 1.000. Reordering the sums makes 97.2% of the features differ bitwise, with a maximum relative difference of $3.09\times10^{-6}$, far inside the $nu$ bound of $2.44\times10^{-4}$; a tolerance at the bound flags none of the reorderings and all of the 0.1% changes.

### Practice finding a rare migration error

A new feature pipeline differs from the old pipeline on 10% of requests in a locale that accounts for 0.1% of traffic. Assume sampled comparisons are independent and traffic proportions stay fixed. A uniform comparison has probability $0.001\cdot0.10=0.0001$ of showing the difference. With 1,000 such comparisons, the chance of seeing at least one is $`1-(1-0.0001)^{1000}\approx9.5\%`$. Taking 30 independent requests from the locale itself raises that chance to $`1-0.9^{30}\approx95.8\%`$. The second sample is better for diagnosing that locale. To estimate the fleetwide mismatch fraction, combine estimates from separate locales using their traffic proportions. A clean replay cannot cover time-dependent failures that never occur in its sampled period.

## Research state, 2023–2026

Characterizations of large ML clusters, read at the level of their abstracts, supply the numbers behind platform design: Jeon et al. (2019) on multi-tenant GPU clusters (gang scheduling delays, locality, failures), Hu et al. (2024) on LLM development workloads in a datacentre (job size and duration mixes, failure causes, evaluation jobs as a large share of the workload), and Kokolis et al. (2024) on failure rates and their effect on large jobs in research clusters. Scheduling research covers heterogeneity-aware policies (Gavel), goodput-optimized co-adaptive scheduling (Pollux), and global scheduling of training across datacentres (MAST, Choudhury et al., 2024); Kubernetes-based batch schedulers with gang and quota support (Kueue, Volcano) and Slurm remain the deployed substrates. Migration practice is documented mostly in engineering writing rather than research papers; the statistics above are standard sampling theory and rounding-error analysis (Higham, 2002). Open problems are fair sharing when job value depends on completion time, preemption policies for jobs whose checkpoints take minutes, and parity testing for systems whose outputs are generated text rather than numbers.

## Worked design: a shared ML platform for search, recommendations, ads, fraud, and fulfilment

*Requirements.* Five product organizations with different workloads: search and recommendations (high-QPS ranking, embeddings, indexes), ads (calibrated CTR models, auctions), fraud (low-latency decisions, streaming features, delayed labels), fulfilment (forecasting with optimization). Consistency where it helps (features, lineage, governance, monitoring) without forcing one runtime.

*Design.* A shared control plane (identity and projects, dataset manifests with lineage, feature registry, job scheduler, artifact registry, evaluation service, release objects with approvals, observability with unified trace identifiers, cost attribution). Shared data foundations (event platform with schema registry and quality checks, lakehouse tables with time travel, feature platform with batch and streaming materialization and an online store with freshness tiers). Specialized execution: CPU and accelerator serving pools with isolation for latency-critical services (fraud and ads get dedicated capacity), a batch inference service, a GPU training cluster with gang scheduling, an embedding and index pipeline with base-plus-delta indexes, and an optimization service for fulfilment. Governance: sensitivity labels propagating through lineage, deletion propagation, regional constraints enforced by the scheduler and stores. Each organization may bring its own model code, but registers artifacts, releases through the shared pipeline, and reports to shared monitoring.

## Worked design: migrating a live recommender's feature stack

*Situation.* A recommender reads 400 features from a legacy online store fed by legacy streaming jobs; the organization is moving to the new feature platform.

*Plan.* Freeze semantic changes. Re-implement features on the new platform consuming the same canonical event log; bootstrap state by snapshot and replay; run both pipelines in parallel; produce daily parity reports per feature (mismatch rates, distribution distances, null and default handling) and fix differences until all features meet tolerances; shadow-read complete feature vectors at serving time on a sample of requests, scoring the same model with both and comparing prediction distributions and rank overlap; then canary 1% of users with sticky assignment, ramping by stages with automatic rollback on latency, error or engagement guardrails, while models remain trained on legacy-served logs until full cutover (to avoid mixing training distributions); finally switch training data generation to the new store, run the old pipelines for two more weeks as a fallback, and decommission.

## Implementation laboratory

The laboratory compares FIFO and backfilling schedulers, computes dominant-resource-fair allocations, and produces a migration parity report.

```python
import numpy as np
rng = np.random.default_rng(30)

# 1. Scheduling on 64 GPUs: a stream of small jobs and occasional 64-GPU jobs.
# FIFO blocks small jobs behind a waiting large job; EASY backfilling runs small jobs
# that finish before the large job's reservation.
def make_jobs(n=400):
    jobs, t = [], 0.0
    for i in range(n):
        t += rng.exponential(0.4)
        big = rng.random() < 0.05
        jobs.append(dict(arrive=t, gpus=64 if big else int(rng.choice([1, 2, 4, 8])),
                         runtime=rng.uniform(8, 16) if big else rng.exponential(2.0) + 0.1))
    return jobs
def simulate(jobs, backfill, capacity=64):
    t, queue, running, waits, busy = 0.0, [], [], {"big": [], "small": []}, 0.0
    events = sorted(jobs, key=lambda j: j["arrive"]); i = 0
    while i < len(events) or queue or running:
        next_arrival = events[i]["arrive"] if i < len(events) else np.inf
        next_finish = min((r["end"] for r in running), default=np.inf)
        t_new = min(next_arrival, next_finish)
        busy += sum(r["gpus"] for r in running) * (t_new - t); t = t_new
        if t == next_arrival: queue.append(dict(events[i])); i += 1
        running = [r for r in running if r["end"] > t]
        free = capacity - sum(r["gpus"] for r in running)
        while queue and queue[0]["gpus"] <= free:                       # start jobs in order
            j = queue.pop(0); j["end"] = t + j["runtime"]; running.append(j); free -= j["gpus"]
            waits["big" if j["gpus"] == 64 else "small"].append(t - j["arrive"])
        if backfill and queue:
            head = queue[0]                                             # reservation time for the head job
            ends = sorted(r["end"] for r in running); need = head["gpus"] - free; acc = 0; reserve_at = t
            for r_end, r in sorted(((r["end"], r) for r in running), key=lambda x: x[0]):
                acc += r["gpus"]; reserve_at = r_end
                if acc >= need: break
            for j in list(queue[1:]):
                if j["gpus"] <= free and t + j["runtime"] <= reserve_at:
                    queue.remove(j); j["end"] = t + j["runtime"]; running.append(j); free -= j["gpus"]
                    waits["small"].append(t - j["arrive"])
    return busy / (capacity * t), np.mean(waits["small"]), np.mean(waits["big"])
jobs = make_jobs()
for name, bf in [("FIFO", False), ("EASY backfilling", True)]:
    util, ws, wb = simulate(jobs, bf)
    print(f"{name:17s}: utilization {util:.2f}, mean wait small jobs {ws:6.2f}, big jobs {wb:6.2f}")
```

```python
# 2. Dominant resource fairness: two teams, cluster of 64 GPUs and 512 CPUs (progressive filling).
cap = np.array([64.0, 512.0])
demand = {"A (GPU-heavy)": np.array([1.0, 2.0]), "B (CPU-heavy)": np.array([0.25, 16.0])}   # per task
tasks = {k: 0 for k in demand}; used = np.zeros(2)
while True:
    shares = {k: max(tasks[k] * demand[k] / cap) for k in demand}
    k = min(shares, key=shares.get)
    if np.any(used + demand[k] > cap): break
    tasks[k] += 1; used += demand[k]
for k in demand:
    alloc = tasks[k] * demand[k]
    print(f"{k}: {tasks[k]} tasks, {alloc[0]:.0f} GPUs, {alloc[1]:.0f} CPUs, dominant share {max(alloc / cap):.2f}")
```

```python
# 3. Migration parity report: old vs new pipeline features for the same 50,000 requests.
n = 50_000
old = {"clicks_7d": rng.poisson(5, n).astype(float), "price": rng.lognormal(3, 0.5, n),
       "last_category": rng.integers(0, 50, n).astype(float), "session_len": rng.exponential(30, n)}
new = {k: v.copy() for k, v in old.items()}
new["price"] = np.round(new["price"], 2)                                   # rounding: within tolerance
missing = rng.random(n) < 0.04
new["last_category"][missing] = -1                                         # null handled as -1 instead of 0
new["session_len"] = old["session_len"] * np.where(rng.random(n) < 0.02, 60, 1)   # minutes vs seconds bug
print(f"{'feature':14s} {'mismatch':>9s} {'within tol':>11s}")
for f in old:
    exact = np.mean(old[f] != new[f])
    tol = np.mean(~np.isclose(old[f], new[f], rtol=1e-3, atol=1e-2))
    print(f"{f:14s} {exact:9.3f} {tol:11.3f}")
w = rng.normal(size=4)
def score(feats): return np.column_stack([np.log1p(np.maximum(feats[k], 0)) for k in old]) @ w
top_old, top_new = np.argsort(-score(old))[:1000], np.argsort(-score(new))[:1000]
print(f"top-1000 overlap of model scores: {len(set(top_old) & set(top_new)) / 1000:.3f}")
```

The scheduling simulation shows backfilling raising utilization from 0.76 to 0.89 and cutting small jobs' mean wait by about two-thirds, while large jobs also waited less in this run (they are never delayed beyond their reservations), because idle accelerators held for a waiting large job are used by small jobs that finish in time. The DRF allocation gives each team a similar share of its dominant resource (GPUs for team A, CPUs for team B). The parity report separates acceptable differences (price rounding, invisible within tolerance) from real bugs (a different null encoding in 4% of rows and a unit error in 2%), and shows that the bugs perturb the model's top results; such a report blocks the migration until the bugs are fixed.

## Interview questions with model answers

**"What should a shared ML platform standardize, and what should it leave flexible?"** Standardize the control plane (identity, metadata, lineage, scheduling, registry, governance, observability, cost) and shared data foundations; leave model code and specialized execution runtimes flexible, behind stable interfaces.

**"How do you schedule a 2,048-GPU job on a busy cluster?"** Plan a reservation, drain and health-check the target pod in advance, backfill shorter jobs that finish before the reservation, place topology-aware, and preempt lower-priority preemptible jobs under the checkpoint contract if needed.

**"How do you make research experiments reproducible?"** Immutable experiment identity: container digest, code commit, configuration, dataset manifests and seeds; artifacts content-addressed with lineage; environments rebuilt from the recorded identity.

**"How do you migrate a feature store without changing model behaviour?"** Freeze semantics, feed both stores from a canonical log, bootstrap state by snapshot and replay, verify parity feature by feature and on predictions, shadow-read, canary and ramp with automatic rollback, and keep the old system until the new one has run at full traffic.

**"Why is naive dual writing dangerous?"** Writes to two stores can partially fail or be applied in different orders, so the stores diverge silently; a canonical log consumed by both makes divergence detectable and repairable.

## Hard interview questions with worked answers

**Q1 (goodput). "The research cluster reports 92% allocation, yet researchers complain about slow progress. What do you measure and change?"** Allocation is not useful work. Measure goodput per job (time lost to failures and restarts, checkpoint stalls, startup, idle interactive sessions, preemption losses, low MFU), queue wait times by job size, and fragmentation. Likely fixes: reclaim idle sessions, reserve and backfill for large jobs, improve checkpoint and restart speed, pre-flight health checks to avoid failures, compilation caches for startup, topology-aware placement to raise MFU, and reporting goodput per team so waste is visible.

**Q2 (migration rollback). "Halfway through a migration, the new serving stack started writing user embeddings in a new format, and now you need to roll back."** The old stack cannot read the new embeddings, so a naive rollback serves stale or missing embeddings. Prevention is to write both formats (or keep the old format authoritative) until decommissioning. Recovery: regenerate old-format embeddings from the canonical log or from the new ones with a converter, roll back traffic to the old stack once they are in place, and treat the incident window's data carefully in training.

**Q3 (fairness versus priority). "A team uses its quota to run long, low-value sweeps while a critical evaluation waits. What policy fixes this?"** Combine quotas with priority classes (release-critical work above routine sweeps), preemptible sweeps that yield under the checkpoint contract, and borrowing rules that let critical jobs reclaim idle quota; make queue waits and goodput visible, and review quota allocations periodically against research priorities.

**Q4 (reservations). "A 512-GPU run needs to start tomorrow on a full cluster. Drain or preempt?"** Draining waits for the maximum of the residual runtimes of the jobs on those GPUs; running jobs are length-biased, with mean residual $\mathbb E[T^2]/(2\mathbb E[T])$, so with a 72-hour runtime limit the drain takes most of three days and idles about 25,000 GPU-hours unless backfilled. Preempting jobs that honour a checkpoint contract costs half a checkpoint interval of work plus restart time per GPU, a few hundred GPU-hours, and starts within minutes. Preempt checkpointing jobs, drain only non-preemptible ones, backfill short jobs during any drain, and stagger checkpoint writes to avoid a storm.

**Q5 (fairness). "Team A uses few GPUs but huge CPU preprocessing; team B the opposite. How do you share the cluster fairly?"** Dominant resource fairness: compute each team's dominant share, its largest share of any resource, and equalize those by progressive filling. It gives each team at least what a $1/n$ slice of every resource would, cannot be gamed by inflating demands (in the laboratory a team that inflated its stated CPU need eightfold received 6 tasks instead of 17), and leaves no team envying another. Add weights for contracts, measure GPU shares in effective throughput across generations, and handle gang constraints and topology separately.

**Q6 (parity). "The shadow comparison found zero mismatches in 20,000 requests. Can we cut over?"** Zero mismatches bound the overall rate below about $3/20{,}000$, but a bug confined to a small segment can hide: a cell with 0.04% of traffic and a 10% mismatch rate was detected only about half the time by a uniform day of shadow traffic, and always by 500 comparisons per segment. Stratify by the cells where semantics can differ, compare discrete values exactly and floating-point values against tolerances derived from rounding analysis, and state the bound per cell in the report.

## Exercises

**Exercise 99.1.** Team A's tasks need 2 GPUs and 4 CPUs; team B's need 1 GPU and 32 CPUs, on a cluster with 100 GPUs and 800 CPUs. What are their dominant resources, and what equal dominant share fills the cluster?

*Solution.* A's per-task shares are 2% of GPUs and 0.5% of CPUs (dominant GPUs); B's are 1% and 4% (dominant CPUs). With $x$ tasks for A and $y$ for B and equal dominant shares $0.02x=0.04y$, so $x=2y$; GPUs: $2x+y=5y\le100$, CPUs: $4x+32y=40y\le800$, so $y=20$, $x=40$: dominant share 80% each.

**Exercise 99.2.** A job's checkpoint takes 30 s; it is preempted on average every 4 hours with a 60 s warning. What does preemption cost if the job checkpoints on warning versus every hour without warning handling?

*Solution.* On warning: about 30 s of checkpoint plus restart time per preemption. Hourly without warning: on average 30 minutes of lost work plus restart per preemption, about 60 times more.

**Exercise 99.3.** List four sources of feature mismatch between two pipelines that implement the same definition.

*Solution.* Null and default handling; time-window boundaries and late-event policies; units and rounding; deduplication of events; time zones; and join semantics for missing entities.


**Exercise 99.4.** Job runtimes are exponential with mean 10 hours. What is the mean residual runtime of a job found running, and why?

*Solution.* $\mathbb E[T^2]/(2\mathbb E[T])=2\times100/20=10$ hours: the exponential distribution is memoryless, so the length bias exactly offsets the elapsed age. For a job observed by sampling at a stationary random time in a renewal process, the residual exceeds the unweighted mean runtime when the variance of $T$ exceeds $\mathbb E[T]^2$. The variance identity follows from $\mathbb E[T^2]=\mathop{\mathrm{Var}}\nolimits (T)+\mathbb E[T]^2$. A scheduler that selects jobs by known age, deadline or priority samples a different population and must use its conditional residual distribution.

**Exercise 99.5.** A cluster has 12 GPUs and 96 CPUs. User A's tasks need ⟨2 GPU, 4 CPU⟩ and B's ⟨0 GPU, 12 CPU⟩. Find the DRF allocation.

*Solution.* A's dominant resource is GPUs (1/6 per task), B's is CPUs (1/8 per task). Progressive filling alternates toward the smaller dominant share: after A has 4 tasks (2/3) and B 6 (3/4), A's fifth and sixth tasks still fit (20 and then 24 CPUs with B's 72), while a seventh B task would need 108 CPUs. The allocation is A 6 tasks (all 12 GPUs, 24 CPUs) and B 6 tasks (72 CPUs): both resources are fully used, A's dominant share is 1 and B's 0.75, and neither user can gain without taking from the other.

**Exercise 99.6.** How many comparisons per segment bound a segment's mismatch rate below 0.1% at 95% confidence if none are observed?

*Solution.* About $3/0.001=3{,}000$.

## Specialist platform failure contracts

### ANN index engineering is a lifecycle problem

For $N$ vectors of dimension $d$, float32 storage alone is $4Nd$ bytes. At $N=10^8,d=768$, this is 307.2 GB in decimal units, before IDs, graph links, metadata, allocator overhead, replicas and working memory. An exact flat index is an important small-scale reference, but exhaustive comparison may exceed a latency or bandwidth budget. Compression reduces memory at the cost of approximation and sometimes extra training or lookup work. Product quantization splits dimensions into subspaces, encodes each subvector by a codeword index and evaluates approximate distances from lookup tables. Its distortion must be assessed on the actual query and corpus distributions.

Graph-based indexes such as HNSW search a neighborhood structure, trading graph memory and exploration effort for recall. Inverted-file methods partition vectors into coarse cells and search selected cells; `nprobe` trades work for missed cells. Neither family dominates all dimensions, update rates, filters, hardware and latency targets. Benchmark recall at a specified $k$, candidate budget and query distribution, together with memory, build time, update cost, throughput and tail latency. A headline single-query latency with the entire index hot in RAM does not predict a concurrent production workload.

Filtering is part of the query. Post-filtering an approximate top-100 can return zero items even when thousands of eligible items exist further down the global ordering. Options include filter-aware indexes, partitioning by selected stable fields, prefiltering an eligible subset, or adaptive over-retrieval. Each has a cost and skew problem: a tenant partition can be too small for efficient batches or too large for one shard. Evaluate filtered recall against exact eligible-neighbor search, not against an unfiltered reference. Permissions must also be rechecked against current authorization where stale index metadata is insufficient.

For fresh content, a large immutable base plus a small mutable delta can separate efficient search from frequent updates. Query both, deduplicate by stable ID, apply tombstones and choose the latest eligible version. Periodically compact into a new base at a defined log offset, catch up subsequent delta updates, and atomically publish the new bundle. Deletions must suppress hits from both base and delta. A deleted item should not reappear when an old compaction job finishes. Retain encoder/index compatibility and validate the whole new bundle before routing traffic. Chapter 68 explains the version contract.

### On-device inference and federated learning

An edge design begins with the offline behavior and hardware envelope: peak memory, sustained energy, thermals, available accelerators, storage, network and cold-start time. Test low-end devices, not only a development workstation. Quantization, distillation, pruning and architecture changes affect different bottlenecks; a smaller file does not always yield a faster kernel on the target runtime. Evaluate accuracy and calibration by device and user population, plus time to first usable result, battery cost and performance after thermal throttling. A cloud fallback needs a deadline, privacy policy, network-failure behavior and a local degraded mode.

The model package includes preprocessing and tokenizer or vocabulary, supported runtime capabilities, signatures or integrity checks, schema version and rollback metadata. Stage a package before activation; verify completeness and compatibility; retain a prior compatible package; use resumable downloads; and avoid making a partially downloaded model visible. If the feature schema or local state changes, downgrade may need a backward-compatible representation or a migration. Update rate, available storage and cache eviction interact. A model roll-forward that works on newer devices may fail to load on the older devices most likely to be offline during staging.

Federated learning changes data placement, not automatically the privacy guarantee. In a round, the server distributes model state, selected clients perform local work, and updates are aggregated. Weighting by client example count targets a different objective than weighting each client equally. Clients available on fast networks at charging time need not represent the user population. Dropout, variable local steps and non-IID data can bias the update or cause client drift. State whether the objective is an example average, a user average or a fairness-constrained objective, and how client sampling relates to it.

Secure aggregation protects individual updates from direct server inspection under the protocol's threat and threshold assumptions; differential privacy bounds an individual's influence under a specified adjacency definition and privacy accounting. They solve different problems. Local raw data can remain on-device while an unprotected update leaks information. Client-level DP differs from example-level DP; clipping, sampling, noise and composition must match the claimed unit. Poisoning resistance and debugging become harder when individual updates cannot be inspected. Measure eligibility, participation, dropout and quality by client cohort without quietly conditioning all metrics on successful completion.

### Real-time speech, audio, and perception

Define latency from the user's action to a useful, interruptible output. Audio acquisition window, model lookahead, transport, recognition, reasoning, synthesis and playback all contribute. A hypothetical budget of 20 ms acquisition, 80 ms lookahead, 15 ms encoding, 40 ms transport, 100 ms first response computation, 60 ms synthesis and 20 ms playback buffering sums to 335 ms if those stages are serial for the first result. Streaming can overlap later work, but cannot eliminate causal lookahead. Endpoint detection or waiting for the speaker's turn can dominate the total and must be included if that is the latency being promised.

Incremental recognition emits partial hypotheses that may be revised. Separate provisional text from committed segments. Downstream UI can revise a transcript, but an irreversible tool action should require a sufficiently confirmed intent and its own authorization/confirmation policy. Every stream needs a session ID, sequence numbers, timestamps, an epoch or generation for restarts, and a bounded state cache. If the connection resets, old chunks must not be appended to a new session merely because they arrived late.

Barge-in, where the user interrupts synthesized speech, is a cancellation contract. Cancel queued synthesis, stop playback, cancel unnecessary model work, and mark the turn epoch so late outputs are discarded. Cancellation of a local coroutine does not necessarily stop an already executing remote request. Account for the residual work and any side effects. Backpressure should specify whether to drop old frames, reduce quality, reject new work or terminate the session. Dropping arbitrary frames can invalidate a stateful model's assumptions; a resynchronization or reset may be required.

For multimodal synchronization, align sensor timestamps and distinguish capture time from arrival time. Clock drift, video frame drops and variable network delay can pair the wrong audio and image. Track alignment uncertainty. Evaluation includes word error rate or task success, first-result and steady-state latency, interruption recovery, noisy inputs, accents/languages, silent segments and long sessions. A benchmark with fully recorded utterances and unrestricted future context does not validate a causal streaming deployment.

### Forecasting coupled to optimization

The decision usually depends on a distribution, not just a point prediction. For inventory quantity $q$ and random demand $D$, a simple newsvendor loss is $`C_o(q-D)_+ + C_u(D-q)_+`$. Where the demand CDF $F$ is continuous, differentiating expected loss gives $C_oF(q)-C_u(1-F(q))$. Setting it to zero yields $F(q)=C_u/(C_o+C_u)$. With underage cost 9 and overage cost 1, the optimal decision is the 90th percentile, not the mean. Discrete demand uses the smallest quantity whose CDF reaches the critical fraction. Constraints, substitution and multiple periods change the optimization.

Prediction intervals must be evaluated at the intended horizon and population. Use rolling-origin splits; all features, future covariates and revisions must be available at the forecast origin. Stockouts censor sales, prices and promotions affect demand, and the existing replenishment policy changes what can be observed. Historical realized sales are not an unqualified demand target. For hierarchical forecasts, category totals and child forecasts should be coherent where the accounting identities require it. Reconciliation projects base forecasts onto the aggregation constraints, often with an estimated error covariance; a poor covariance estimate can negate the gain. Evaluate both forecast accuracy/calibration and actual decision cost under realistic constraints.

An optimizer also needs a fallback when its inputs are missing, stale or inconsistent. Bound the permissible decision change, validate feasibility independently, and retain a prior feasible plan or conservative policy. A solver timeout must have a defined incumbent or fallback. A highly accurate forecast that produces infeasible transport or staffing actions is not a successful decision system.

### Dynamic graphs, robotics, and scientific ML

Graph design starts with node and edge semantics, direction, multiplicity, timestamps and the prediction unit. A social link, payment edge and shared device express different relations. Random edge splits can leak future structure or near-duplicate entities. Snapshot the graph as of decision time, including availability and deletions. Large-scale GNN training uses sampled neighborhoods or partitions; high-degree nodes can dominate sampling and communication. An online request that recursively fetches multi-hop neighborhoods can violate a latency budget even when the neural network itself is small. Precompute bounded-freshness embeddings and combine them with cheap current features when appropriate, with explicit cold-start handling.

A robot closes a feedback loop. Sensor fusion, state estimation, planner or policy, safety constraints and actuator commands operate on different timescales. Define coordinate frames, units, observation/action latency, control frequency and behavior when an observation is stale. An open-loop imitation metric cannot certify stability under compounding policy errors. A POMDP formulation captures hidden state, but does not remove the engineering obligation to estimate it. Simulation is valuable for broad coverage and failure injection; sim-to-real evaluation must account for dynamics, visual domain shift, contact, actuation and sensor noise. Separate simulator seeds and task families between training and confirmation evaluation.

Safety constraints in a physical system need an execution layer with bounded response time and a recoverable fallback, rather than relying on the statistical policy to discover every forbidden state. In a design interview, specify what a supervisor can detect, which actions it can override, and what happens when it loses communication. Log synchronized observations, model/policy versions, interventions and outcomes so a failure can be reconstructed. Human teleoperation and demonstration collection have their own delay, coverage and selection biases.

Scientific ML couples expensive experiments or simulators with a model. A surrogate can propose the next experiment through Bayesian optimization or active learning, but acquisition value must be balanced against cost, constraints and uncertainty miscalibration. Different simulator fidelities are not interchangeable labels. Track simulator version, boundary conditions, mesh or numerical tolerances, random seeds, units and data lineage. Validate physical invariants and out-of-domain behavior as well as average prediction error. An experimental discrepancy can come from the simulator, the surrogate, the measurement or the optimization objective; keep a reference experiment that separates them.

### Multi-tenant research compute and safe migration

A shared platform has a control plane for identities, quotas, scheduling, artifact metadata and policy, and a data plane for actual storage and computation. A request for eight accelerators connected by a fast link is a gang-placement request; eight free accelerators scattered across incompatible racks are not equivalent. Track accelerator memory/type, CPU, host RAM, network topology, storage bandwidth and software compatibility. GPU utilization alone does not measure useful training progress. A stuck job can allocate all memory and do no useful work.

For resource vector $r_i$ and capacity vector $C$, tenant $i$'s dominant share is $\max_j r_{ij}/C_j$. Dominant-resource fairness uses these shares to reason about competing demands across resource types; weighted variants encode entitlements. Actual placement adds indivisibility, topology, priorities and reservations. Fairness does not eliminate fragmentation. Admission should consider both quota and whether the complete job can start; partial allocation of a synchronous job can waste resources. Preemption needs grace periods, checkpoint semantics and accounting for lost work. Large checkpoint bursts can overload shared storage and slow every tenant.

Isolation covers credentials, artifact permissions, network access, data eligibility and logs as well as compute. A user-supplied training job must not inherit another tenant's dataset access through a shared cache. Model and dataset lineage need immutable identifiers and separately controlled metadata. Reproducibility includes code/container, hardware and kernel configuration, data ordering, checkpoint and evaluation protocol; bitwise identity across architectures is a stronger requirement than repeatable conclusions within tolerance.

![A migration prepares and catches up state before shifting traffic, while keeping a compatible rollback path.](../../ml-interview-book/diagrams/integrated-migration.pdf)

For a live platform migration, separate copy, catch-up, readiness, canary and promotion. Establish a backfill cutoff and replayable change stream. Compare counts, hashes and semantic aggregates, then compare shadow outputs and latency. A readiness flag must include compatibility, data catch-up, validation and rollback availability. Route by a versioned pointer rather than separately changing every dependency. Chapter 68 describes the bundle; the retained migration chapter and Chapter 102 provide extended interview variants.

### Implementation laboratory

The exact arithmetic below checks the memory estimate, dominant shares, a weighted federated update, the discrete newsvendor optimum, and a local migration gate. It does not benchmark an ANN library or execute a distributed scheduler. The finite demand distribution makes the decision optimum independently enumerable.

```python
from dataclasses import dataclass
from math import isclose

assert 100_000_000 * 768 * 4 == 307_200_000_000
latency_ms = sum([20, 80, 15, 40, 100, 60, 20])
assert latency_ms == 335
def dominant_share(request, capacity):
    if len(request) != len(capacity) or any(c <= 0 for c in capacity):
        raise ValueError('matching resource vectors and positive capacities required')
    return max(r/c for r, c in zip(request, capacity))
assert isclose(dominant_share([8, 40], [80, 100]), .4)
assert isclose(dominant_share([16, 10], [80, 100]), .2)
updates, counts = [2., 10.], [90, 10]
assert isclose(sum(u*n for u,n in zip(updates,counts))/sum(counts), 2.8)
assert sum(updates)/len(updates) == 6.

demand = [(0,.1),(1,.2),(2,.3),(3,.4)]
def inventory_loss(q, overage=1, underage=9):
    return sum(p*(overage*max(q-d,0)+underage*max(d-q,0)) for d,p in demand)
assert min(range(5), key=inventory_loss) == 3

@dataclass(frozen=True)
class MigrationState:
    backfill_done: bool
    source_offset: int
    target_offset: int
    compatible: bool
    shadow_passed: bool
    rollback_ready: bool

def ready_to_canary(s):
    return (s.backfill_done and s.target_offset >= s.source_offset
            and s.compatible and s.shadow_passed and s.rollback_ready)

assert ready_to_canary(MigrationState(True,100,100,True,True,True))
assert not ready_to_canary(MigrationState(True,100,99,True,True,True))
assert not ready_to_canary(MigrationState(True,100,100,False,True,True))
assert not ready_to_canary(MigrationState(True,100,100,True,True,False))
print('Index bytes, audio budget, shares, federated weighting, inventory, migration: pass')
```

### Exercises with solutions

**Exercise 99.R1 (index memory).** Ten million 384-dimensional float32 vectors have two replicas. Estimate vector storage only. **Solution.** $10^7\cdot384\cdot4\cdot2=30.72$ GB. Add index links/codes, IDs, metadata, delta, tombstones, buffers and deployment headroom separately. Binary GiB would be approximately 28.61, a different unit.

**Exercise 99.R2 (post-filtering).** Only 1% of items are eligible and retrieval returns 100 unfiltered items. Is one eligible result guaranteed? **Solution.** No. Even under an unrealistic independent-uniform model, the expected count is one and the chance of zero is $.99^{100}\approx.366$. Real correlations can be much worse. Use filtered-recall measurements and a filter-aware or adaptive retrieval design.

**Exercise 99.R3 (privacy distinction).** A team adds secure aggregation and advertises user-level differential privacy. What is missing? **Solution.** A user-level adjacency definition, bounded contribution or clipping, noise, sampling assumptions, composition accounting and a valid guarantee for the released output. Secure aggregation alone hides individual messages under its protocol assumptions but does not establish the DP inequality.

**Exercise 99.R4 (client objective).** Clients have 90 and 10 examples and updates 2 and 10. Compare example- and client-weighted means. **Solution.** Example weighting gives $(90\cdot2+10\cdot10)/100=2.8$; equal-client weighting gives 6. Neither is universally correct. They optimize different populations, and nonrepresentative participation adds another selection issue.

**Exercise 99.R5 (interruption).** A speech assistant is cancelled but a late synthesis chunk arrives. What state prevents it from playing? **Solution.** Associate each turn and output chunk with a generation/epoch, advance the active epoch on cancellation, clear playback buffers and reject chunks from older epochs. Also cancel upstream work and define what happens to already committed external effects.

**Exercise 99.R6 (decision quantile).** Overage costs 4 and underage costs 6. Which demand quantile minimizes the simple newsvendor loss? **Solution.** The 60th percentile, since $6/(4+6)=.6$. This does not automatically solve capacity-coupled, multi-item or multi-period inventory; those need a joint decision model.

**Exercise 99.R7 (fairness and placement).** A tenant is below quota but cannot start an eight-GPU job. Is the scheduler necessarily unfair? **Solution.** No. The free devices may not satisfy topology, memory/type compatibility or gang allocation. Explain the admission and fairness policy, fragmentation, reservations and feasible preemption. Quota entitlement does not mean every possible job shape is immediately placeable.

**Exercise 99.R8 (physical evaluation).** A robot's imitation loss improves, but closed-loop collisions increase. Give a coherent explanation and test. **Solution.** One-step imitation on expert states can improve while the learned policy visits unfamiliar states and compounds errors. Test closed-loop trajectories with matched scenarios, action latency and recovery interventions; inspect state coverage, coordinate/units consistency and simulator-to-real shift. Offline loss alone cannot certify the physical controller.

## Fundamentals and follow-up

### Migration and version parity

**Fundamentals.** During a migration, the old and new stack process identical requests but only the old response is served. What can this detect?

**Follow-up.** A shadow comparison is clean, but the new after-write reads have different consistency semantics. How would you extend the migration check?

### Worked solutions

**Fundamentals.** Comparing logged responses reveals discrepancies in outputs, latency and error behavior on real inputs without exposing the new response to users.

**Follow-up.** Replay versioned write-then-read sequences in a test environment and compare invariant outcomes, including failures and retries. Shadowing isolated requests can miss cross-request dependencies. During staged cutover, monitor the version observed after acknowledged writes and retain a tested rollback path for state changes.

## Further reading

Abhishek Verma et al., "Large-scale cluster management at Google with Borg" (EuroSys 2015). Ali Ghodsi et al., "Dominant resource fairness" (NSDI 2011). Ahuva Mu'alem and Dror Feitelson, "Utilization, predictability, workloads, and user runtime estimates in scheduling the IBM SP2 with backfilling" (EASY backfilling, 2001). Myeongjae Jeon et al., "Analysis of large-scale multi-tenant GPU clusters for DNN training workloads" (USENIX ATC 2019). Jeremy Hermann and Mike Del Balso, "Meet Michelangelo: Uber's machine learning platform" (2017). Martin Kleppmann, *Designing Data-Intensive Applications* (2017), on change data capture and schema evolution. Pramod Sadalage and Scott Ambler on expand–contract database refactoring. Chapters 70–77 provide the components that platforms assemble.

*Added for the theory sections (November 2026):* Ghodsi et al., "Dominant resource fairness: fair allocation of multiple resource types" (NSDI 2011); Mu'alem and Feitelson, "Utilization, predictability, workloads, and user runtime estimates in scheduling the IBM SP2 with backfilling" (IEEE TPDS 2001); Narayanan et al., "Heterogeneity-aware cluster scheduling policies for deep learning workloads" (OSDI 2020, arXiv:2008.09213); Qiao et al., "Pollux" (OSDI 2021, arXiv:2008.12260); Jeon et al., "Analysis of large-scale multi-tenant GPU clusters for DNN training workloads" (USENIX ATC 2019, arXiv:1901.05758); Hu et al., "Characterization of large language model development in the datacenter" (NSDI 2024, arXiv:2403.07648); Kokolis et al. (2024, arXiv:2410.21680); Choudhury et al., "MAST: global scheduling of ML training across geo-distributed datacenters at hyperscale" (OSDI 2024); Higham, *Accuracy and Stability of Numerical Algorithms* (2nd edition, 2002); Ross, *Stochastic Processes* (1996), the inspection paradox.

**Primary course material (Appendix E).** [D01: Machine Learning Systems, Volume I: Introduction to Machine Learning Systems](source:D01); [D02: Machine Learning Systems, Volume II: Scaling Machine Learning Systems (preview)](source:D02); [D06: Production ML engineering: technical debt and readiness](source:D06); [D07: Distributed-systems foundations: MapReduce, Dynamo, Spanner, Raft](source:D07).
