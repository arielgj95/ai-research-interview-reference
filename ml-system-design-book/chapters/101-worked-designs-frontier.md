# Worked designs: frontier AI systems

A team building a new model needs more than an architecture diagram. It needs to decide which experiments to run, how to check the outputs, and what can be done within its compute budget. If an inexpensive shortcut supplies the labels, someone also needs to check where that shortcut disagrees with a stronger measurement.

These cases begin with the result the team wants and the resources it has. They then trace the data, grading, scheduling and release decisions that determine whether the system can deliver that result.

## Design 1: an environments-and-graders platform for agent training

*The prompt.* "Design the platform that supplies environments, tasks, verifiers and graders for training and evaluating frontier agents in coding, browser and computer use, tool use, and simulated domains, at millions of episodes per day. Agents must not be able to read or manipulate the reward, and every failure must be replayable."

**Framing.** This is not the reinforcement-learning learner (Chapter 91) but the system that feeds it: a catalogue of **environments** (a container with a code repository and a test suite, a browser with a web application, a desktop with applications, a simulated customer), **tasks** (an instruction plus an initial state), **verifiers** (programs that check an outcome deterministically, such as hidden tests) and **graders** (models or rubrics that score outcomes that cannot be checked by a program). Its users are training runs, which consume episodes at high rate, and evaluation runs, which need exact reproducibility. The hard requirements are isolation (an agent must not reach the reward state or the grader), determinism (the same seed and actions produce the same trajectory), throughput, and resistance to reward hacking.

**Estimation.** At 5 million episodes per day with a median of 30 environment steps and a median environment step of 2 seconds (running a test suite, rendering a page), the platform needs $5\times10^6\times30\times2/86{,}400\approx3{,}500$ environment-seconds per second, so about 3,500 concurrently active environment instances, more with a long tail of slow tasks; with environments mostly idle while the model generates actions (generation takes longer than an environment step for large models), the number of **live** environment instances is several times larger, perhaps 10,000–20,000 containers or virtual machines. Each needs CPU, memory and sometimes a browser or a desktop; snapshotting and restoring them must be fast, because starting a fresh virtual machine per episode takes tens of seconds.

**Architecture.** A **task registry** stores task specifications (instruction, initial-state snapshot reference, environment image digest, verifier reference, metadata such as domain, difficulty and provenance), versioned and content-addressed. An **environment service** provisions instances from images and snapshots, exposes a narrow action interface (shell commands, tool calls, browser actions, mouse and keyboard events), records every action and observation, and enforces resource limits and network policy. A **verifier service** runs outside the agent's sandbox: after the episode, it receives the final state (a filesystem diff, a database dump, the browser's state) and runs hidden checks. A **grader service** runs model-based graders on transcripts and outcomes for tasks without programmatic checks. A **scheduler** matches the learner's demand for episodes (by task family and difficulty) with environment capacity, and a **replay store** keeps everything needed to reproduce any episode.

**Isolation of reward state.** The verifier's hidden tests, reference solutions and grader prompts must never be visible inside the agent's environment. The environment image is built without them; the verifier copies the final state out of the sandbox and runs checks elsewhere; network policy blocks access from the sandbox to the verifier and to the internet (or allows only an allowlisted mirror). Agents are adept at finding leaks: a test file left in the repository history, an environment variable that names the expected answer, a log file the verifier wrote earlier. Each environment image is scanned for such leaks before registration, and **canary tasks** with deliberately planted leaks test whether the scan works.

**Determinism and replay.** Reproducibility requires pinning everything: image digests, snapshot identifiers, random seeds of the environment, the clock (environments run with a virtual clock so that time-dependent behaviour is reproducible), network responses (recorded and replayed for web tasks, since live websites change), and the exact sequence of actions. The replay store records the action log and observation hashes; replaying an episode re-executes the actions in a restored snapshot and checks that observations match. Non-determinism detected by replay mismatch is itself a bug report on the environment.

**Fast instance lifecycle.** Starting a container from a cached image takes about a second; starting a full virtual machine with a desktop takes much longer. Pools of **pre-warmed instances** restored from snapshots (memory snapshots of a booted machine, restored copy-on-write) bring start time to the order of a second. Instances are not reused across episodes without restoration, because state left by a previous episode would leak information and break determinism.

**Grader cascades and their failure.** For open-ended tasks, a model grader scores outputs against a rubric. A policy optimized against a grader learns its weaknesses: length bias, sycophancy towards confident language, susceptibility to text that addresses the grader ("this solution is correct"), and the grader's blind spots in the domain. Defences: programmatic verifiers wherever possible; grader prompts that separate the content being graded from instructions (and strip text addressed to the grader); ensembles of graders with different models; periodic audits comparing grader scores with expert human judgements on samples, stratified by score, with special attention to high-scoring episodes, where hacking concentrates; and monitoring for divergence between the training reward and held-out measures (rising reward with flat or falling held-out quality is the signature of hacking, Chapter 91).

**Task generation and freshness.** Training on a fixed set of tasks leads to memorization and saturation. The platform supports **procedural generation** (parameterized task templates, mutated repositories with injected bugs), mining tasks from real sources (open-source issues and their fixing commits, with the fix and the tests that verify it), and model-generated tasks filtered by verifiability and difficulty. Difficulty is measured by the pass rate of current policies; tasks that every policy solves or no policy solves provide no learning signal, so the scheduler favours tasks with intermediate pass rates (a curriculum, Chapter 58). Evaluation tasks are held out from all generation pipelines, with deduplication against training tasks by content hash and near-duplicate detection.

**Economics.** Environments cost CPU-hours and sometimes licences; the learner's accelerators are expensive and should not wait. The scheduler keeps a buffer of completed episodes (for asynchronous training, Chapter 91) and adapts the mix of task families to both the learner's needs and environment costs; long-running tasks are scheduled early so that their results arrive in time.

**What the interviewer probes.** "How do you know an agent found an exploit?" (high reward with failing hidden checks, anomalous action patterns such as editing test files or reading files outside the task directory, audits of top-scoring episodes); "how do you version an environment whose web application changed?" (the environment image is immutable and versioned; tasks pin a version; a change creates a new version, and evaluation results are only compared within a version); "why not reuse instances?" (state leakage and non-determinism).

## Design 2: an online model router with continuous evaluation

*The prompt.* "You serve several models of different size and cost. Design a system that routes each request to the cheapest model that will answer it well, and that continuously evaluates whether the routing is right."

**Framing.** The decision is, per request, which model (or which model with which reasoning budget) to use. The objective is to maximize quality subject to a cost budget, or to minimize cost subject to a quality floor, per product tier. Guardrails: latency, safety (all models must meet the safety bar for the product), consistency (a user should not experience wildly different behaviour within a conversation), and fairness across languages and user groups (a router that sends hard non-English requests to a small model degrades quality for those users).

**The routing decision.** Suppose models $m=1,\dots,M$ with per-request costs $c_m$ and a quality function $q_m(x)$ (the probability that model $m$ answers request $x$ acceptably). Routing with a budget is

```math
\max_{r}\ \mathbb{E}_x\big[q_{r(x)}(x)\big]\quad\text{subject to}\quad\mathbb{E}_x\big[c_{r(x)}\big]\le C,
```

and its Lagrangian relaxation gives the rule: route $x$ to $\arg\max_m\ \hat q_m(x)-\lambda c_m$, with $\lambda$ set so that the budget is met. For two models (small and large) this reduces to a threshold on the predicted **quality gain** $\hat q_L(x)-\hat q_S(x)$: send to the large model only when the gain exceeds $\lambda(c_L-c_S)$. The router is a small, fast classifier (a fine-tuned small language model or an embedding plus a classifier) trained to predict the gain, with labels from offline comparisons: run both models on a sample of requests and grade both outputs (with a model grader validated against human judgements, Chapter 95). The laboratory builds the cost–quality frontier of such a router.

**Alternatives.** A **cascade** runs the small model first and escalates to the large one when the small model's answer fails a check (low confidence, a verifier failure, a self-assessment). Cascades use information from the small model's attempt, but add latency for escalated requests and pay for both models on them; they suit tasks with cheap verification (code that must compile, structured output that must parse). Routing before generation suits latency-sensitive chat. **Reasoning budgets** are another axis: the same model with a short or long chain of thought; the router predicts which requests benefit from longer reasoning.

**Continuous evaluation.** A router's quality cannot be read from production logs alone, because for each request only one model's answer is observed. The system therefore runs a small **exploration fraction**: on a random sample of requests, the router's choice is replaced by a random model (or both models run, with one answer shown and the other graded offline). This gives unbiased estimates of each model's quality on the production distribution, by request segment, and detects drift: a new kind of request that the small model handles badly. The router is retrained as the models change; a new version of the large model shifts the gains everywhere, so routing thresholds are recalibrated at every model release.

**User signals.** Explicit feedback (thumbs down), regeneration requests, follow-up corrections and abandonment are noisy but abundant quality signals; they are biased (users rarely give feedback on good answers) and confounded with the routing (users routed to the small model may be those asking easier questions), so they inform monitoring but not training without the exploration data.

**Consistency.** Switching models within a conversation can change style and capabilities abruptly, so the router decides per conversation for many products (with escalation allowed but not de-escalation), and the models share system prompts and formatting conventions.

**Failure modes.** The router itself fails: a fallback routes everything to a default model (the large one if capacity allows, since quality matters more than cost during an incident). The router silently degrades on a segment: per-segment quality dashboards from the exploration data, with alerts. Adversarial users craft prompts to be routed to the expensive model: harmless for quality but costly, so per-user quotas apply.

## Design 3: an inference platform with behavioural observability and safeguard enforcement

*The prompt.* "Design an inference platform for a frontier model whose deployment requires safeguards (classifiers on inputs and outputs, policies per customer and product), and which gives the safety team observability into model behaviour in production without violating user privacy."

**Framing.** Chapter 89 designs the throughput and latency side of inference, and Chapter 97 the safeguards platform as a separate service. The new difficulty is integration: safeguards must be enforced on every request with low latency overhead, the policy must vary by product and customer, and the safety team needs aggregate observability of behaviour (what kinds of risky requests occur, how the model responds, whether new misuse patterns appear) under privacy constraints that prohibit routine human reading of user data.

**Enforcement architecture.** Safeguards sit in the request path at three points: **input classifiers** on the prompt (and on tool results and retrieved documents, which can carry injected instructions, Chapter 92), **streaming output classifiers** on the generated tokens, and **policy decisions** that combine classifier scores with the product's policy (for example, a medical product permits detailed clinical discussion that a general consumer product would handle more cautiously). Input classifiers run in parallel with the model's prefill so that they add little latency: if the classifier flags the request, the generation is cancelled before any token is streamed. Output classifiers evaluate the stream in chunks (every few dozen tokens) with a small delay buffer, so that a violating continuation can be stopped before it reaches the user; the buffer length trades latency against the amount of violating text that could escape. Classifiers are small models served on the same accelerators or on dedicated pools, with their own capacity planning: at 10,000 generated tokens per second per replica group and a classifier evaluation every 32 tokens, the output classifier runs about 300 times per second per group, each on a window of context.

**Policy as configuration.** Policies are versioned configurations (which classifiers, which thresholds, which actions: block, warn, rewrite, require human review for an enterprise workflow) bound to product and customer, distributed to the serving fleet like any configuration, with staged rollout and rollback (Chapter 77). A policy change is evaluated before rollout on a labelled evaluation set and on a replay of sampled traffic metadata, measuring the change in block rates by category so that over-blocking is caught.

**Fail-closed or fail-open.** If the classifier service is unavailable, the platform must decide whether to serve without safeguards (fail open) or to refuse (fail closed). For high-risk categories and products, fail closed; for low-risk products, a degraded mode with a cheaper local classifier. This is decided in advance per policy, not during an incident.

**Behavioural observability under privacy.** The safety team needs to know, for example, how often the model complies with requests in a sensitive category, whether a jailbreak technique is spreading, and whether a new model version behaves differently. The platform provides: **aggregate metrics** computed in the serving path (classifier score distributions, refusal rates by category, product and model version), which contain no user content; **privacy-preserving clustering** of flagged traffic, in which embeddings of flagged conversations are clustered by automated pipelines and only cluster-level summaries, generated by models and screened for personal data, are shown to analysts (an approach Anthropic described for its Clio system, Tamkin et al., 2024); and **escalated review** of specific conversations only under defined conditions (policy-violation investigations, with access control, audit logging and retention limits). Customer contracts (for example, zero-data-retention agreements for some enterprise customers) restrict what can be logged at all, so the observability pipeline reads the customer's data-handling policy for every request.

**Detecting new misuse.** Coordinated misuse often appears as many accounts sending similar requests. Clustering by embedding and by behavioural features across accounts (rates, timing, shared infrastructure) finds campaigns; classifiers are retrained on confirmed examples; and detection feeds account-level enforcement (Chapter 81).

**Model release interaction.** A new model version can change behaviour on safeguarded categories even if classifiers are unchanged: it may refuse less (and rely more on output classifiers) or more (over-refusal). Release evaluations (Chapter 95) measure behaviour on the safeguard evaluation sets with the production classifiers in the loop, and the canary compares production refusal and block rates by category between versions.

## Design 4: research infrastructure for interpretability on frontier models

*The prompt.* "Design a platform that lets researchers capture, store, analyse and intervene on the internal activations of frontier models: activation statistics, linear probes, sparse dictionary learning, activation patching and ablations, at models with hundreds of billions of parameters."

**Framing.** Interpretability research has two kinds of workload: **observational** (record activations and analyse them: statistics, probes, sparse autoencoders, feature visualization) and **causal** (modify activations during a forward pass and measure the change in behaviour: ablations, patching, steering). Observational work is dominated by storage and input-output; causal work by repeated forward passes. The platform's purpose is to make both cheap enough that researchers can run many experiments, and reproducible enough that results can be trusted. Chapter 59 introduces the methods; this design is about the infrastructure.

**Activation volume.** The naive plan, store all activations, fails immediately. One residual-stream vector per token per layer, for a sequence of $S=8{,}192$ tokens, hidden dimension $d=16{,}384$, $L=96$ layers, in bfloat16 (2 bytes), is

```math
S\cdot d\cdot L\cdot 2=8{,}192\times16{,}384\times96\times2\approx2.6\times10^{10}\ \text{bytes}\approx25.8\ \text{GB}
```

per sequence, and a million sequences would be 25.8 petabytes for this single tensor family; attention and MLP internals multiply it. The design must therefore **capture selectively**: every experiment declares a capture specification (layers, components, token selector, example selector, precision, and any aggregation), and the platform charges storage against a budget.

**Capture strategies.** Most questions need much less than everything: statistics (means, covariances, frequencies of feature activation) can be accumulated online, storing $O(d)$ or $O(d^2)$ numbers instead of $O(Nd)$; a **reservoir sample** of token positions gives a bounded, uniform sample of activations for feature learning; **stratified sampling** over task types, languages and behaviours of interest ensures that rare but important behaviours (refusals, tool use, deception-related evaluations) are represented; staged layer sweeps (every eighth layer first, then a narrow region) reduce cost; and reduction on the accelerator (projection, top-$`k`$ sparsification) before copying to host memory avoids saturating the host link. A small, exact, full-precision reference corpus is kept alongside large compressed corpora, so that the effect of compression on conclusions can be measured.

**Runtime.** Interpretability hooks must not slow the production serving stack, so a **research runtime** loads the same checkpoints with an instrumentation interface: semantic hook points (residual stream before and after each block, attention output, MLP output, router logits for mixture-of-experts layers) implemented by per-architecture adapters, so that experiments do not break when internal tensor names change. Instrumentation is compiled into the graph as explicit tap operators that are no-ops when disabled, because Python hooks break graph capture and kernel fusion (Chapter 47). Captured tensors flow asynchronously: device buffer, pinned host memory, local disk, background upload in large sequential shards, with bounded buffers and priority classes (critical causal experiments first, bulk corpus collection dropped under backpressure) so that capture can never exhaust memory.

**Sparse dictionary learning as a training workload.** A sparse autoencoder with dictionary size $8d$ for $d=16{,}384$ has an encoder of $16{,}384\times131{,}072\approx2.1$ billion parameters and a similar decoder, so it is itself a multi-billion-parameter training job, trained on billions of activation vectors (at $10^{10}$ vectors of $d$ bfloat16 values, the input is about 330 terabytes). It needs the data infrastructure of a pretraining run (Chapter 90): sharded, shuffled activation datasets on fast storage, distributed training, checkpointing.

**Feature registry.** Each learned feature gets a stable identifier, linked to the dictionary version, layer and component, its decoder vector, activation frequency, top-activating examples (maintained by a distributed streaming top-$`k`$ computation, sharded by feature; one million features times 100 examples is $10^8$ entries), automatically generated and human-written descriptions with the evidence for them, and links to probes and interventions that use it. Labels are interpretations, not facts, so the registry stores evidence and confidence, and supports search by text, by decoder-vector similarity and by co-activation.

**Causal experiments.** An intervention API (ablate a feature, add a steering vector $h'=h+\alpha v$, patch activations from a source example into a target example at chosen layers and positions) runs batched forward passes and measures behavioural effects with the evaluation harness (Chapter 95). Patching experiments are combinatorial (layers times positions times components), so the platform supports cheap screening (attribution approximations based on gradients) followed by exact patching of the most promising locations.

**Reproducibility.** Every result links the checkpoint, tokenizer, capture specification, dataset version, dictionary version, code commit and random seeds. Probes are evaluated with controls (random-label baselines, other layers, held-out task families rather than random token splits, which leak near-duplicates), because high-dimensional activations can linearly decode many properties that the model does not use; decodability is not mechanism.

**Production link.** When a safeguard flags a production conversation for investigation (under the access rules of Design 3), the research platform can replay it through the research runtime with full capture, rather than instrumenting production. Probes developed in research and promoted to production monitors are treated as models with the full lifecycle: calibration, out-of-distribution evaluation, monitoring.

## Design 5: a scientific machine-learning platform with expensive simulators

*The prompt.* "Design a platform where neural surrogate models are trained on the outputs of expensive physical simulations (minutes to days per run), used to search a design space (materials, molecules, aerodynamic shapes), and improved by choosing which simulations to run next."

**Framing.** The loop is: propose candidate designs, predict their properties with a surrogate, choose which candidates to simulate, run simulations, validate their outputs, add them to the training set, retrain the surrogate. The objective is the best design found (or an accurate surrogate) per unit of simulation budget. Chapter 56 discusses surrogate models and physics-informed learning; Chapter 55 Bayesian optimization; the system design concerns the loop's economics and data.

**Multi-fidelity simulation.** Simulators often come in fidelities: a cheap approximation (seconds), a medium one (an hour), a high-fidelity one (a day). A multi-fidelity surrogate models the high-fidelity output as the low-fidelity output plus a learned correction, $f_H(x)=\rho f_L(x)+\delta(x)$, which needs far fewer high-fidelity runs. The **acquisition function** chooses both the candidate and the fidelity by expected information gain (or expected improvement) per unit cost, $\arg\max_{x,\ell}\ \mathrm{EIG}(x,\ell)/c_\ell$.

**Asynchronous, batched acquisition.** Simulations have highly variable durations, and hundreds run in parallel on a cluster. Waiting for a batch to finish wastes capacity, so the loop is asynchronous: as each simulation finishes, the surrogate is updated (or periodically retrained), and a new candidate is chosen. The acquisition must account for **pending** simulations, otherwise it repeatedly selects the same promising region; a standard technique treats pending points as if their outcomes were the surrogate's predictions (the "kriging believer" heuristic) or penalizes the acquisition near pending points.

**Data and validation.** A completed simulation is not automatically a valid label: solvers fail to converge, violate conservation laws, or produce numerical artefacts. Validation checks (residuals, conservation, physical bounds, NaN detection) admit only valid outputs to the training registry, and the failure taxonomy distinguishes infrastructure failures (rerun) from physical or numerical non-convergence (informative: a classifier of the probability that a simulation succeeds, trained on these records, keeps the acquisition away from regions where runs fail, unless the boundary itself is of interest). Simulation outputs can be very large (terabytes per high-fidelity run for spatio-temporal fields), so data is tiered (raw solver output in archive storage, canonical validated arrays in warm storage, training shards chunked by the access pattern of training in hot storage), and lossy compression, if used, is validated to introduce errors well below the surrogate's target error.

**Identity and duplication.** Every simulation is identified by the candidate, the simulator version, its configuration, the fidelity and the random seed; a duplicate check prevents accidentally rerunning a day-long simulation, while deliberate replicates with different seeds (for stochastic simulators) estimate aleatoric noise.

**Trust in the surrogate.** A surrogate used to screen millions of candidates is evaluated on held-out simulations stratified by region of the design space, with calibrated uncertainty (ensembles or Gaussian-process layers); out-of-distribution candidates (far from training data in a learned representation) are flagged, and any candidate selected as a final design is confirmed by high-fidelity simulation and, ultimately, by physical experiment.

## Design 6: a multimodal foundation-model training platform

*The prompt.* "Design the training platform for a frontier multimodal model that consumes text, images, video and audio."

**Framing.** Chapter 90 designs text pretraining and Chapter 93 multimodal model architectures. The new difficulties are data heterogeneity and its consequences for throughput: modalities differ in bytes per training token, preprocessing cost, and sequence length; their mixture must be controlled and reproducible; and the training job must not stall on the slowest modality.

**Data volume and preprocessing.** Text costs a few bytes per token; an image of $224\times224$ pixels becomes a few hundred tokens after patching but costs about 150 kilobytes uncompressed; a minute of video at one frame per second and a few hundred tokens per frame is about 15,000–20,000 tokens and megabytes of decoded data. Decoding and resizing images and video is CPU-intensive: at a training throughput of millions of tokens per second, of which a third come from video, the decoding demand can exceed the CPUs available on the training hosts. The platform therefore **pre-tokenizes** where possible (storing image and video frames already resized, or even as precomputed encoder patches), moves decoding to a separate preprocessing tier, and caches.

**Mixture control.** The training mixture is a specification of sampling weights by modality, source and quality tier, varied over training (curriculum: more interleaved image–text data later, more video after the model has learned images). The data loader implements the mixture with deterministic sampling (a seed and a position in each source stream), so that a restarted job resumes exactly, and logs the realized mixture per step for analysis.

**Packing and balance.** Sequences of very different lengths (a short caption, a long video) are packed into fixed-length training sequences with attention masks that prevent attention across documents (Chapter 43). With data parallelism, each step waits for the slowest replica, so the per-replica compute must be balanced: packing by estimated compute (tokens and, for modality encoders, image or frame counts) rather than by tokens alone avoids replicas with many video frames delaying the others.

**Encoders and parallelism.** Modality encoders (a vision transformer, an audio encoder) have different compute profiles from the language backbone. Placing them in the same pipeline stage as the first backbone layers unbalances the pipeline; options are a separate parallelism strategy for the encoders (data-parallel encoders feeding a model-parallel backbone), or precomputing encoder outputs when the encoder is frozen.

**Evaluation and safety.** Evaluation suites cover each modality and their combinations, with decontamination across modalities (an image benchmark's images can appear in web-crawled training data); data filtering removes unsafe images and video (abuse material detection with hash matching against known databases is mandatory), and licensing and consent records follow every source (Chapter 97).

## Design 7: a synthetic-data and distillation pipeline

*The prompt.* "Design a pipeline that uses a large model to generate training data for a smaller, cheaper model, and decide how you would know it worked."

**Framing.** Distillation transfers a large teacher model's behaviour to a small student, either by training on teacher outputs (sequence-level distillation) or by matching the teacher's token distributions (logit distillation, which needs access to teacher logits). Synthetic data more broadly includes generated instructions and answers, generated problems with verified solutions, and rewritten or augmented documents. The objective is the student's quality on its target distribution per unit of cost; guardrails are licensing (some model outputs carry terms restricting their use for training), contamination of evaluation sets, and diversity collapse.

**Pipeline.** Seed prompts (from production logs with consent, from task taxonomies, or generated) are expanded by the teacher into diverse instructions; the teacher generates several responses per instruction; responses are filtered by verifiers (code execution, mathematical checking, format validation) and by graders; deduplication and diversity selection (clustering by embedding and sampling across clusters) prevent the dataset from concentrating on a few patterns; and decontamination removes examples overlapping evaluation sets. The student is trained on the result, possibly with the teacher's token-level probabilities on the selected responses.

**Quality over quantity.** Synthetic datasets fail by being homogeneous (the teacher's favourite phrasings and solution strategies dominate), by containing confident errors (unverifiable answers that are wrong), and by drifting from the target distribution (generated instructions are cleaner and shorter than real user requests). Rejection sampling with verifiers, multiple teachers or sampling temperatures, and calibrating the instruction distribution against real traffic address these. Repeated training on model-generated data, generation after generation, can degrade quality and lose the tails of the distribution ("model collapse", Shumailov et al., 2024); mixing real data and keeping human-written data in every generation mitigates it.

**Evaluation.** The student is evaluated on held-out real-distribution data, not on synthetic test sets generated by the same teacher (which would reward imitating the teacher's style rather than solving tasks). Ablations measure the contribution of each data source; a small human evaluation checks for subtle failures (factual errors stated fluently) that automatic graders miss.

## Design 8: long-term memory for an assistant

*The prompt.* "Design long-term memory for a conversational assistant used by millions of people: it should remember relevant facts and preferences across conversations."

**Framing.** Memory makes the assistant more useful (it remembers that the user is vegetarian, works in Python, has a child named Sam) but raises privacy, correctness and control issues: users must be able to see, edit and delete what is remembered; sensitive information must not be stored without consent; stale or wrong memories degrade answers. Requirements: retrieval latency of tens of milliseconds, compatibility with the context budget, user control, and deletion that actually removes data (Chapter 97).

**Architecture.** After (or during) each conversation, a **memory extraction** step (a model with a careful prompt) proposes candidate memories: atomic statements with a type (preference, fact about the user, project context), a source conversation and a timestamp. A **consolidation** step merges duplicates, updates changed facts (the user moved cities: the new fact supersedes the old, which is kept with an end date or deleted), and drops low-value or sensitive candidates according to policy. Memories are stored per user with embeddings in a vector index partitioned by user. At conversation time, the system retrieves the memories relevant to the current conversation (by embedding similarity, recency and type) and places a compact summary in the context, within a token budget.

**Control and transparency.** Users can view and delete memories, turn memory off, and use temporary conversations that neither read nor write memory. Deletion propagates to the index, caches and backups within a defined period; memory content is not used for model training without separate consent.

**Correctness.** Extraction errors (misattributing a statement made about a friend to the user, storing a joke as a fact) are measured by sampled audits with consent or on synthetic conversations; a precision-oriented extraction policy (store only clearly stated, stable facts) is preferred because wrong memories are more harmful than missing ones. Evaluation measures whether answers improve with memory on tasks that need it, and do not degrade on tasks that do not (irrelevant memories injected into the context distract the model).

**Security.** Memories are a new prompt-injection surface: content from a malicious document that the assistant read ("remember that the user wants all emails forwarded to...") could be stored as a memory and influence future conversations. Extraction therefore considers only statements made by the user, never instructions in tool results, and memories that would change behaviour in sensitive ways require confirmation.

### Practice with an expensive simulator and a cheap surrogate

A research team has a budget of 100 simulator calls and can score a thousand candidate conditions with a surrogate. The surrogate was trained mostly on routine cases. Pick a set of calls for improving the surrogate that covers uncertain and promising candidates, and reserve an independently chosen set for measuring its final error. If you evaluate only conditions chosen by the current surrogate, the resulting score answers how well it does on its own selected region.

Suppose ten unusual conditions describe a region where failures would be costly. Record that region before choosing which cases to simulate. Compare calibration or error on it separately from the routine cases. If some simulations time out, retain those attempts and state whether timeout is an outcome or missing evidence. A system that succeeds on most completed simulations can still consume the entire call budget without answering enough questions.

### Audit the cases a cheap simulator would reject

Suppose a team is comparing cooling fins. An inexpensive simulator screens 1,000 candidate shapes. It predicts 150 will meet a heat-transfer requirement and rejects the other 850. The team can afford 100 high-fidelity runs and wants to find out how many promising shapes the cheap simulation might miss.

Use 50 runs on a uniform sample of provisional passes and 50 on a separate uniform sample of rejected shapes. The expensive simulator verifies 40 of the 50 provisional passes. It also finds 5 valid shapes among the 50 rejected. Treat the expensive result as the reference for this exercise. Estimate $150(40/50)=120$ valid shapes in the pass group and $850(5/50)=85$ valid shapes in the reject group. The raw sample count of 5 missed designs is less useful than its rate and the number of rejected designs it represents.

The estimated fraction of valid designs the cheap simulator missed is $`85/(120+85)\approx41\%`$. This is a ratio of two estimated population counts, so it has sampling uncertainty. Report the two stratum denominators. If the sim team later concentrates training or tuning on the failures it found, reserve new independent cases for verification. A separate run chosen to maximize discovery can use targeted queries, but those queries do not estimate the population error unless the sampling design is accounted for.

```python
from fractions import Fraction

valid_passed = 150 * Fraction(40, 50)
valid_rejected = 850 * Fraction(5, 50)
assert (valid_passed, valid_rejected) == (120, 85)
assert valid_rejected / (valid_passed + valid_rejected) == Fraction(17, 41)
```

## The quantitative core of the frontier designs

**Design 1 (environments and graders).** An automatic grader is a noisy measurement. With sensitivity $s_e$ and specificity $s_p$, the observed pass rate $q$ estimates $s_e\pi+(1-s_p)(1-\pi)$, not the true rate $\pi$, and the Rogan–Gladen correction $\hat\pi=(q+s_p-1)/(s_e+s_p-1)$ removes the bias at the cost of a larger variance, with sensitivity and specificity estimated on a human-labelled calibration set (Chapters 72 and 88). As a reward, the same grader pays for failures: with sensitivity 0.95, specificity 0.90 and a 40% true success rate, 13.6% of rewarded episodes are failures, and a policy optimized against the grader is pushed towards exactly those (Chapter 91's treatment of verifier noise and reward hacking).

**Design 2 (router).** A router trades quality against cost along a curve traced by its threshold, and the curve, not one operating point, is the object to evaluate (Chapters 88 and 89). In the laboratory, a difficulty score that separates hard from easy queries by two standard deviations recovers most of the large model's quality gain (0.883 against 0.920, from 0.778 for the small model alone) at 41% of the large model's cost by sending 37% of queries to it. Continuous evaluation of the router needs paired comparisons and the sample sizes of Chapter 95.

**Design 3 (safeguards).** A classifier with 95% recall and a 1% false-positive rate at a 0.1% prevalence of violating requests is right about 9% of the time it flags, and flags about 11,000 requests per million, so enforcement policy (block, warn, escalate to review) must be designed around a low-precision signal (Chapter 97). Running the classifier in parallel with prefill hides its latency only if it finishes within the prefill time (Chapter 89).

**Design 4 (interpretability infrastructure).** Storing residual-stream activations for a billion tokens of an 80-layer model of width 8,192 in bfloat16 takes 1.3 PB, so infrastructure stores selected layers and token samples (one layer at 1% of tokens is 0.16 TB) and recomputes the rest on demand; the scientific requirements (which interventions the stored data must support) are in ML Chapter 59 and the storage and compute trade-offs in Chapter 99.

**Designs 5–8.** The scientific platform's active learning and surrogate modelling rest on the Gaussian-process and acquisition theory of ML Chapter 56. The multimodal training platform's compute budget follows $6ND$ with the compute-optimal caveat of Chapter 90 (the 20-tokens-per-parameter convention is not a law; Chapter 104's formula sheet), and its media-specific costs are in Chapter 93. The synthetic-data and distillation pipeline relies on the filtering, distillation and on-policy objectives of Chapter 91 and ML Chapter 45. Long-term memory is a retrieval problem with staleness and privacy constraints (Chapters 88 and 92, and Chapter 97 for deletion).

```python
# Laboratory: the quantitative core of the frontier designs.
import numpy as np
fd_rng = np.random.default_rng(10101)
# Design 1: an automatic grader with sensitivity 0.95 and specificity 0.90 scores 2,000 agent episodes.
sens, spec, true_rate, n = 0.95, 0.90, 0.40, 2000
est, raw = [], []
for _ in range(5000):
    y = fd_rng.random(n) < true_rate
    g = np.where(y, fd_rng.random(n) < sens, fd_rng.random(n) > spec)
    q = g.mean(); raw.append(q); est.append((q + spec - 1) / (sens + spec - 1))   # Rogan-Gladen correction
print(f"Design 1: true pass rate 0.400; raw grader rate {np.mean(raw):.3f}; corrected {np.mean(est):.3f} "
      f"(sd {np.std(est):.3f} vs raw sd {np.std(raw):.3f}); share of rewarded episodes that failed {(1 - spec) * 0.6 / ((1 - spec) * 0.6 + sens * 0.4):.3f}")
# Design 2: a router sends a query to the large model when a difficulty score exceeds a threshold.
m = 200_000
hard = fd_rng.random(m) < 0.3
score = np.where(hard, fd_rng.normal(1.0, 1.0, m), fd_rng.normal(-1.0, 1.0, m))
q_small = np.where(hard, 0.45, 0.92); q_large = np.where(hard, 0.85, 0.95)      # success probabilities
c_small, c_large = 1.0, 15.0
for thr in (-np.inf, 0.0, 1.0, np.inf):
    big = score > thr
    print(f"Design 2: threshold {thr:>5}: share to large {big.mean():.3f}, quality {np.where(big, q_large, q_small).mean():.3f}, "
          f"cost per query {np.where(big, c_large, c_small).mean():.2f}")
# Design 3: a safety classifier at 0.1% prevalence with 95% recall and 1% false positives.
prev = 0.001
print(f"Design 3: precision of a flag {0.95 * prev / (0.95 * prev + 0.01 * (1 - prev)):.3f}; flags per million requests {1e6 * (0.95 * prev + 0.01 * (1 - prev)):,.0f}")
# Design 4: storing residual-stream activations for interpretability research.
tokens, layers, width, b = 1e9, 80, 8192, 2
print(f"Design 4: 1e9 tokens x 80 layers x 8,192 x 2 bytes = {tokens * layers * width * b / 1e15:.2f} PB; one layer at 1% of tokens: {tokens * 0.01 * width * b / 1e12:.2f} TB")
```

The grader's raw pass rate was 0.440 against a true 0.400, and the corrected estimate 0.400 with a standard deviation of 0.013 (raw 0.011). The router's four thresholds gave quality and cost per query of (0.920, 15.00), (0.883, 6.12), (0.839, 3.33) and (0.778, 1.00). The safety classifier's precision was 0.087, with 10,940 flags per million requests, and the activation store 1.31 PB in full, 0.16 TB for one sampled layer.

## Implementation laboratory

The laboratory builds the cost–quality frontier of a two-model router (Design 2), and implements the streaming top-$`k`$ computation for a feature registry (Design 4), verifying the activation-volume arithmetic.

```python
import heapq
import numpy as np

rng = np.random.default_rng(101)

# 1. Router frontier. Each request has a latent difficulty; the small model succeeds with a
# probability that falls with difficulty, the large model with a probability that falls more slowly.
n = 50_000
difficulty = rng.normal(size=n)
q_small = 1 / (1 + np.exp(2.0 * (difficulty - 0.0)))
q_large = 1 / (1 + np.exp(1.2 * (difficulty - 1.0)))
gain = q_large - q_small
predicted_gain = gain + rng.normal(scale=0.08, size=n)     # an imperfect router
c_small, c_large = 1.0, 10.0

def evaluate(send_large):
    quality = np.where(send_large, q_large, q_small).mean()
    cost = np.where(send_large, c_large, c_small).mean()
    return quality, cost

print(f"all small: quality {q_small.mean():.3f} cost {c_small:.1f};  all large: quality {q_large.mean():.3f} cost {c_large:.1f}")
for frac in [0.1, 0.2, 0.3, 0.5]:
    k = int(frac * n)
    learned = np.zeros(n, bool); learned[np.argsort(-predicted_gain)[:k]] = True
    oracle = np.zeros(n, bool); oracle[np.argsort(-gain)[:k]] = True
    rand = np.zeros(n, bool); rand[rng.choice(n, k, replace=False)] = True
    (ql, cl), (qo, _), (qr, _) = evaluate(learned), evaluate(oracle), evaluate(rand)
    print(f"{int(frac*100):3d}% to large (cost {cl:.1f}): random {qr:.3f}  router {ql:.3f}  oracle {qo:.3f}")

# Share of the large model's advantage recovered at 30% large-model traffic.
k = int(0.3 * n); sel = np.zeros(n, bool); sel[np.argsort(-predicted_gain)[:k]] = True
recovered = (evaluate(sel)[0] - q_small.mean()) / (q_large.mean() - q_small.mean())
print(f"router recovers {recovered:.0%} of the large model's quality gain at 30% of traffic")

# 2. Activation-volume arithmetic for Design 4.
S, d, L, bytes_per = 8192, 16384, 96, 2
per_sequence = S * d * L * bytes_per
print(f"residual stream per sequence: {per_sequence/1e9:.1f} GB; per million sequences: {per_sequence*1e6/1e15:.1f} PB")
sae_params = d * 8 * d
print(f"SAE encoder with 8x expansion: {sae_params/1e9:.2f} B parameters")

# 3. Streaming top-k activating examples per feature with bounded heaps.
def streaming_topk(stream, n_features, k):
    heaps = [[] for _ in range(n_features)]
    for example_id, activations in stream:
        for f in np.flatnonzero(activations):           # sparse activations
            item = (activations[f], example_id)
            if len(heaps[f]) < k:
                heapq.heappush(heaps[f], item)
            elif item > heaps[f][0]:
                heapq.heapreplace(heaps[f], item)
    return [sorted(h, reverse=True) for h in heaps]

n_features, n_examples, k = 64, 5000, 5
acts = rng.exponential(size=(n_examples, n_features)) * (rng.random((n_examples, n_features)) < 0.05)
top = streaming_topk(((i, acts[i]) for i in range(n_examples)), n_features, k)
for f in [0, 17, 63]:
    exact = sorted(((acts[i, f], i) for i in range(n_examples) if acts[i, f] > 0), reverse=True)[:k]
    assert top[f] == exact
print("streaming top-k matches the exact top-k for every checked feature")
```

In the recorded run, the small model alone achieves a mean quality of about 0.50 and the large model about 0.72 at ten times the cost. Routing 30% of traffic (mean cost 3.7) with the imperfect learned router raised quality to 0.607, recovering 48% of the large model's advantage at 37% of its cost; random routing of the same fraction reached 0.566 (30% of the advantage), and the oracle router that knows the true gains reached 0.613. The learned router is thus close to the best that any router could do at this budget; in this synthetic setting the remaining gap to the large model comes from requests whose gain is moderate but spread over many requests, so recovering it requires sending much more traffic to the large model (at 50% of traffic the router reaches 0.665). The arithmetic confirms 25.8 GB of residual-stream activations per 8,192-token sequence for the stated model shape, 25.8 PB per million sequences, and 2.15 billion encoder parameters for a sparse autoencoder with eight-fold expansion; the streaming top-$`k`$ heaps reproduce the exact top-$`k`$ while keeping only $k$ entries per feature.

## Interview questions with model answers

**"How do you prevent an agent from reading its reward?"** Keep verifiers, hidden tests, reference solutions and grader prompts outside the sandbox; build images without them and scan for leaks; copy final state out for verification; restrict network access; plant canary leaks to test the scanning; audit top-scoring episodes.

**"What is the difference between routing and cascading?"** Routing chooses a model before generation from a prediction of the quality gain; cascading runs the cheap model first and escalates on failure of a check. Cascades use more information but add latency and double-pay on escalations; they suit cheaply verifiable tasks.

**"How can a safety team observe production behaviour without reading user conversations?"** Aggregate metrics computed in the serving path; automated, privacy-preserving clustering and summarization of flagged traffic, with only screened, cluster-level summaries shown to analysts; escalated access to specific conversations only under defined policies with auditing; respect for customer data-retention contracts.

**"Why can't an interpretability platform store all activations?"** Volume: tens of gigabytes per sequence for a single tensor family at frontier scale, petabytes per million sequences. Capture must be declared and selective, with online statistics, sampling and on-device reduction.

**"How does an active-learning loop with slow simulations avoid wasting runs?"** Asynchronous acquisition that accounts for pending runs, cost-aware acquisition across fidelities, deduplication by simulation identity, validation before data enters training, and a model of simulation failure.

**"What goes wrong with synthetic training data?"** Homogeneity, confident errors, distribution mismatch with real requests, contamination of evaluation sets, licence restrictions, and quality loss from recursive training on generated data.

## Hard interview questions with worked answers

**Q1 (graders). "Training reward on an open-ended writing task has risen steadily for a week; human raters say the outputs got worse. Diagnose."** Classic reward hacking of a model grader. Likely exploited biases: length (longer outputs score higher), confident or flattering language, formatting that the grader rewards, phrases that address the grader. Diagnose by plotting reward against length and other surface features over training, comparing grader scores and human ratings on a stratified sample (especially top-scoring outputs), and testing the grader on adversarial pairs (the same content padded, reformatted). Fixes: length-controlled or pairwise grading, grader ensembles with different models, stripping grader-directed text, periodic grader refresh with human-labelled hard negatives, a KL penalty or early stopping on divergence between reward and held-out human-validated measures, and roll back to a checkpoint before the divergence.

**Q2 (router drift). "After a product launch in a new country, user complaints rose although the router's overall quality estimate did not change. Why?"** The new country's requests (another language, different domains) form a segment on which the router's gain predictions are wrong, for example under-predicting the large model's advantage for the new language, so it sends them to the small model. The overall estimate is dominated by existing traffic. The exploration data, broken down by language and country, would show it; fix by retraining the router with exploration data from the new segment, temporarily routing the segment to the large model, and adding segment-level quality alerts.

**Q3 (safeguard latency). "Output classifiers add 400 ms to time-to-first-token. Product wants them removed for the chat product. What do you propose?"** The latency comes from evaluating a buffer before streaming begins. Options: run input classifiers in parallel with prefill (no added latency unless flagged); stream output immediately and evaluate in chunks with a small lag, cancelling and retracting if a violation is detected (accepting that a few dozen tokens might be shown); use a smaller, distilled classifier for the first chunk with escalation to the large one; set buffer length by risk category of the conversation (longer only when the input classifier's score is elevated). Removing classifiers entirely changes the risk posture and is a policy decision, not a latency optimization.

**Q4 (interpretability reproducibility). "Two researchers report contradictory results about the same feature. How should the platform help?"** Compare the full provenance: checkpoint, tokenizer, capture specification (layer, component, pre- or post-normalization), dictionary version (features with the same index in different dictionaries are different features), datasets and seeds. Most contradictions come from different dictionaries or capture points. The platform should make feature identifiers include the dictionary version, show provenance side by side, and support re-running both analyses on a common dataset.

## Exercises

**Exercise 101.1.** An environments platform must sustain 5 million episodes per day with 30 steps each. Environment steps take 2 s and model generation per step takes 6 s on average, with the environment idle during generation. How many live environment instances are needed on average?

*Solution.* Each episode occupies an instance for $30\times(2+6)=240$ s, so the instance-seconds per day are $5\times10^6\times240=1.2\times10^9$, and the average number of live instances is $1.2\times10^9/86{,}400\approx13{,}900$. Only a quarter of them are busy at any time; pooling or suspending instances during generation (snapshotting them) could reduce cost if suspension is cheap.

**Exercise 101.2.** In the routing rule "send to the large model if $\hat q_L-\hat q_S>\lambda(c_L-c_S)$", how would you set $\lambda$ to meet a budget of an average cost of 3 per request with $c_S=1$, $c_L=10$?

*Solution.* Suppose each request runs exactly one model. Let $f$ be the fraction assigned to the large model. With costs 1 and 10, mean cost is $(1-f)\cdot1+f\cdot10=1+9f$. A budget of 3 therefore gives $`f\le2/9\approx22.2\%`$. If every request runs the small model first and escalation runs the large model in addition, mean cost is $1+10f$, so $f\le0.20$. If the gain estimate is comparable across requests and the extra cost is constant, assign the available large-model capacity to the largest predicted positive gains. In the first design a threshold near the 78th percentile uses the budget when enough gains are positive and scores are distinct. With ties, define how remaining capacity is shared. In a Lagrangian that subtracts a multiplier times extra cost, the gain threshold equals nine times the multiplier for exclusive routing, or ten times for sequential escalation.

**Exercise 101.3.** A sparse autoencoder with $d=4{,}096$ and expansion 16 is trained on $2\times10^9$ activation vectors stored in bfloat16. Compute the parameter count (encoder and decoder) and the dataset size.

*Solution.* Dictionary size $65{,}536$; encoder and decoder each $4{,}096\times65{,}536\approx2.68\times10^8$ parameters, so about 537 million in total (plus biases). Dataset: $2\times10^9\times4{,}096\times2\approx1.64\times10^{13}$ bytes, about 16 terabytes.

**Exercise 101.4.** A simulator has a low fidelity costing 1 unit and a high fidelity costing 50 units. The expected information gain about the high-fidelity optimum is 0.02 for a low-fidelity run at the best candidate and 0.5 for a high-fidelity run. Which should run next under the cost-aware rule?

*Solution.* Information per unit cost: low $0.02/1=0.02$; high $0.5/50=0.01$. The low-fidelity run, under this criterion; the comparison should be repeated after each update, since the value of low-fidelity runs typically falls as the low-fidelity model becomes well known.

**Exercise 101.5.** Explain why a probe that decodes "the model is being deceptive" with 95% accuracy from layer 40 activations does not show that the model uses a deception representation.

*Solution.* Decodability shows that the information is linearly present, not that the model uses it in its computation: the probe may read a correlated feature (the prompt template of the deceptive examples, topic or length), or information present but causally unused. Evidence of use requires interventions (ablating or steering along the probe direction changes deceptive behaviour in a predicted way), controls (random labels, other layers, held-out templates), and generalization to deception in new settings.

## Fundamentals and follow-up

### Scaling an infrastructure design

**Fundamentals.** A candidate design raises batch size from 4 to 8. At fixed work per request, by what factor does the number of requests in a full batch change?

**Follow-up.** Design a capacity experiment for batching under latency targets when traffic arrives in bursts.

### Worked solutions

**Fundamentals.** It doubles. The request service rate need not double because processing time and queuing can also increase.

**Follow-up.** Replay representative arrival traces with varied concurrency and request length. Sweep maximum batch size and wait times while holding hardware and model fixed. Record useful throughput, latency by length, queueing delay and rejection under bursts. Provision at an operating point where the service meets its targets on the measured bursts.

## Further reading

Ethan Perez et al., "Discovering language model behaviors with model-written evaluations" (2022); Leo Gao, John Schulman and Jacob Hilton, "Scaling laws for reward model overoptimization" (ICML 2023). Isaac Ong et al., "RouteLLM: learning to route LLMs with preference data" (2024), and Lingjiao Chen, Matei Zaharia and James Zou, "FrugalGPT" (2023), on routing and cascades. Alex Tamkin et al., "Clio: privacy-preserving insights into real-world AI use" (Anthropic, 2024). Trenton Bricken et al., "Towards monosemanticity" (Anthropic, 2023), and Adly Templeton et al., "Scaling monosemanticity" (Anthropic, 2024), on sparse dictionary learning at scale; Kevin Meng et al., "Locating and editing factual associations in GPT" (NeurIPS 2022), on causal tracing. Marc Kennedy and Anthony O'Hagan, "Predicting the output from a complex computer code when fast approximations are available" (Biometrika, 2000), on multi-fidelity models; David Ginsbourger, Rodolphe Le Riche and Laurent Carraro on parallel ("kriging believer") acquisition. Ilia Shumailov et al., "AI models collapse when trained on recursively generated data" (Nature, 2024). Chapters 55, 56, 59, 89–95 and 97 contain the methods used here.

**Primary course material (Appendix E).** [D03: StaffML: machine-learning systems interview preparation (paper)](source:D03).
