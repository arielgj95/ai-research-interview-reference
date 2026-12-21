# OpenAI-style system-design mocks

A model may be ready for a demonstration long before it is ready to serve a product. The team still needs to know which requests it handles well, how much work it creates, and what happens when the expensive path runs out of capacity.

The handbook cases follow models through training, evaluation and deployment. Use the role-specific prompts to practise making decisions about performance and recoverability from evidence you can trace.

| Mock | Prompt | Related chapters |
|---|---|---|
| 1 | Post-training and RL platform for a reasoning and agent model | Chapters 35, 36, 91 |
| 2 | Coding and computer-use agent platform for millions of users | Chapter 92 |
| 3 | Global inference platform for reasoning and agent models | Chapters 44, 89 |
| 4 | Environments-and-graders platform | Chapters 91, 95 |
| 5 | Online model routing and evaluation | Chapters 31, 96 |
| 6 | Release architecture from post-training checkpoint to global production | Chapters 76, 95, 99 |

## OpenAI System Design Track

This track emphasizes post-training and rollout infrastructure, agent environments, high-throughput inference, evaluation, routing, and turning frontier capabilities into dependable products. Treat exact interview formats as role-dependent; the architectural exercises are the durable part.
## Mock 1: Design the Post-Training / RL Platform for a Frontier Reasoning and Agent Model

> **What this mock combines.** The first OpenAI mock is frontier post-training and RL infrastructure, taken beyond the generic RL architecture of the earlier mocks: the focus is on reasoning trajectories, verifier-driven RL, best-of-N/search, policy-versus-grader scaling, rollout economics, distributed inference/learning disaggregation, and how to prevent the training system from simply optimizing the evaluator.

OpenAI job postings of 2026, as read by the handbook authors, emphasized large-scale RL for frontier agents, coding, tool and computer use, environments, graders, evaluations, data pipelines, training reliability, observability, cost and latency. *(This sentence reports the handbook authors' reading of public job postings in September 2026; it was not re-checked for this edition. Chapter 103 gives sourced, dated information about OpenAI's interview process.)* Assume the interviewer asks: “Design the post-training infrastructure for a frontier reasoning and agent model. The system must generate millions of long reasoning trajectories, use deterministic and learned graders, perform large-scale reinforcement learning, support coding and tool-use environments, maintain reasonably fresh policies, and efficiently convert expensive search-time capability into a stronger single-sample policy.” This is not:

**run PPO after SFT**

The complete system is:

**Tasks → Rollouts/Search → Environments → Graders/Verifiers → Trajectory Selection → Learner → Evaluation → Policy Publication**

and the hardest engineering problem is often balancing those stages.

**Start with the actual optimization target.** I would open with: “I would first separate model capability, rollout/search capability, reward quality, and production utility. The objective is not maximum reward-model score. It is higher verified task success at acceptable inference cost, latency and safety.” That immediately avoids one of the largest conceptual mistakes. We want something closer to:

```math
\max_\pi E[ U(\text{successful task completion}) ]
```

subject to $\mathrm{Cost}\le B$, $\mathrm{Latency}\le L$, $\mathrm{SafetyViolation}\le\tau$. Training reward is only a proxy.

**The four resource planes.** I would separate infrastructure into four major planes:

**Environment plane**

coding sandboxes, browsers, tool servers, simulated tasks.

**Rollout inference plane**

large GPU fleet generating reasoning/actions.

**Grader plane**

tests, verifiers, learned judges, process checks.

**Learner plane**

distributed forward/backward optimization. These should generally scale independently.

**High-level architecture.**

```text
                         Task / Curriculum Service
                                  |
                                  v
                           Rollout Scheduler
                                  |
                 +----------------+----------------+
                 |                                 |
                 v                                 v
           Environment Fleet                Policy Inference
       code/browser/tools/sim                GPU serving fleet
                 |                                 |
                 +---------------+-----------------+
                                 |
                                 v
                         Raw Trajectories
                                 |
                    +------------+------------+
                    |                         |
                    v                         v
             Deterministic              Learned / Safety
               Verifiers                   Graders
                    |                         |
                    +------------+------------+
                                 |
                                 v
                       Reward / Selection
                                 |
                                 v
                         Trajectory Store
                                 |
                                 v
                             Learner
                         TP / PP / DP
                                 |
                                 v
                         Candidate Policy
                                 |
                    +------------+------------+
                    |                         |
                    v                         v
                  Evals                  Canary Rollouts
                    |                         |
                    +------------+------------+
                                 |
                                 v
                          Policy Registry
                                 |
                                 v
                       Rollout Publication
```

The model server used for rollout generation should not necessarily have the same topology as the learner. That distinction is critical.

**Why learner and rollout inference should be separate.** The learner wants: large batches, stable topology, forward + backward, high MFU. The rollout server wants: autoregressive decode, continuous batching, high KV-cache utilization, many concurrent sessions. These workloads are fundamentally different. A topology optimal for training is often poor for decode. Therefore:

**train and rollout fleets should usually be disaggregated.**

**Example scale assumptions.** Assume: policy: 200B dense-equivalent frontier model. Concurrent agent environments: 1M. Average policy action interval: 10s. Then:

```math
\mathrm{QPS}_{\mathrm{actions}} = \frac{1M}{10} = 100K/s
```

Suppose average policy generation: 300 tokens/action. Decode demand: 30M tokens/s. Suppose average prompt/context: 12K tokens. Prefill demand: 1.2B input tokens/s if recomputed naïvely. Clearly context reuse becomes essential.

**Agent sessions need sticky routing.** An agent repeatedly sends: $C_t$ then $C_{t+1}=C_t+\Delta$. Without cache reuse, each step recomputes all history. Instead, route session to same inference worker when possible and retain KV state. New step processes mostly: $\Delta$. This can save enormous prefill cost.

**But KV cache becomes one of the dominant resources.** For a large transformer:

```math
M_{\mathrm{KV}} = B \times L \times N_{\mathrm{layers}} \times 2 \times H_{\mathrm{KV}} \times d_h \times \mathrm{bytes}
```

Long-horizon agents can easily consume many GiB per active session. At 1M concurrent sessions, keeping full KV indefinitely is impossible. Need: paged KV, GQA/MQA, KV quantization, eviction, context compression, external memory.

**Context cannot grow forever.** Agent trajectory: $T=500$ steps. If each adds: 500 tokens: 250K new tokens. Including tools/observations perhaps much more. The infrastructure should support structured state: recent events, task state, summaries, retrieved historical events. Conceptually:

```math
\mathrm{Context}_t = \mathrm{Recent}_t + \mathrm{Summary}_t + \mathrm{RetrievedMemory}_t + \mathrm{TaskState}_t
```

This is both a serving optimization and an agent architecture decision.

**Rollout servers optimize throughput rather than interactive p99.** A production assistant may prioritize response latency. Training rollout servers optimize:

**verified useful trajectories per accelerator-hour.**

That allows more aggressive batching. Still, environment workers must not starve. The relevant metric might be:

```math
\mathrm{EnvironmentWaitFraction} = \frac{ T_{\mathrm{waiting}~\mathrm{for}~\mathrm{model}} }{ T_{\mathrm{episode}} }
```

If too high, add inference capacity.

**Separate prefill and decode if warranted.** Reasoning workloads can have: long prompts, long reasoning outputs. Prefill: compute-heavy. Decode: memory-bandwidth/KV-heavy. At large enough scale:

**prefill/decode disaggregation**

can improve utilization. But transferring KV state is expensive. Use only if: resource-isolation gain exceeds: KV-transfer overhead.

**Reasoning trajectories are especially expensive.** Suppose base answer needs 500 tokens. Reasoning policy emits: 5000. Then rollout cost rises: $10\times$ before best-of-N/search. If we use $N=16$, potentially: $160\times$ the direct-response token cost. This is why post-training economics matter.

**Best-of-N as capability discovery.** For a task with independent success probability: p, best-of-N success: $P_{\mathrm{BoN}} = 1-(1-p)^N$. Suppose $p=0.2$. For $N=16$, $`1-0.8^{16} \approx97.2\%`$.
Idealized independence overstates real gains, but the principle matters: search can reveal latent capability far beyond pass@1.

**The system goal is not to leave that capability in search forever.** If $`\mathrm{pass}@1=20\%`$ but: $`\mathrm{best}\text{-}\mathrm{of}\text{-}16=70\%`$, we have a policy concentration problem. *(Note added in this edition: under the independence formula above, a common $`p=0.2`$ would give 97% at 16 samples. An observed 70% means that difficulty varies across tasks and that some tasks are almost never solved; the expert check after this mock quantifies it.)* Use successful trajectories for: SFT, rejection sampling, RL, distillation. Goal:

**move search-time capability into the base policy.**

This is a central post-training loop.

**Search architectures.** Possible rollout modes: independent best-of-N, branch-and-bound, tree search, self-consistency, tool-driven search. Infrastructure should represent: trajectory DAG not necessarily only linear episodes. A branching trajectory can share prefixes to save inference.

**Prefix sharing.** Suppose 16 branches share first: 10K tokens. Do not compute prefix 16 times. Reuse: KV prefix. Then branch from shared state. Search infrastructure should make prefix sharing a first-class primitive. This can dramatically reduce rollout cost.

**Environment snapshots enable branching.** For coding: snapshot repository/filesystem. For browser: snapshot page/backend state. For tool workflow: snapshot tool state where possible. Then evaluate alternate actions from same state. Without snapshots, branching may require replaying entire trajectory.

**Environment execution is heterogeneous.** Coding: CPU/compiler heavy. Browser: I/O and renderer heavy. Math: almost no environment cost. Computer-use: image/video observations + interaction. Tool use: network/RPC heavy. Do not bind environment resources 1:1 to inference workers. Use resource-specific pools.

**Coding sandbox architecture.** Each task: immutable repo base. Agent receives copy-on-write overlay. Restricted network. CPU/RAM/PID limits. Visible tests. Hidden verifier inaccessible. At end: produce patch/artifact. Verifier runs in separate trust domain. Important principle:

**actor cannot modify its reward channel.**

**Computer-use environments.** Need: browser/desktop VM, screen observation, mouse/keyboard actions, task state. The environment should be resettable. For evaluation/training reproducibility: version OS, apps, website state, screen resolution. Long-horizon computer-use tasks are much closer to interactive simulations than ordinary NLP datasets.

**Tool-use environments.** Expose typed tools: search, database, filesystem, API. Record: tool name, arguments, result, latency, error. Tool state must be versioned. Reward can depend on final environment state rather than textual answer.

**The reward stack.** A frontier training system should support multiple reward sources:

```math
R= w_1R_{\det } + w_2R_{\mathrm{judge}} + w_3R_{\mathrm{process}} + w_4R_{\mathrm{safety}}
```

But critical point: do not blindly reduce everything to one scalar without visibility. Store components individually. You need to know why reward changed.

**Prefer deterministic verification.** Coding: tests. Math: symbolic verifier. Structured tool task: check target state. Database task: query final state. Whenever deterministic verification exists: use it. Learned judges should not overrule stronger ground truth.

**Verifiable reward is exceptionally valuable.** If success can be objectively checked: reward error is low. This enables much larger RL scale. But the actor may exploit the verifier. Therefore verification code must be: isolated, hidden where needed, robust.

**Example coding reward.** Could be:

```math
R = \alpha \frac{ \mathrm{tests}~\mathrm{passed} }{ \mathrm{tests}~\mathrm{total} } + \beta I(\mathrm{all}~\mathrm{hidden}~\mathrm{tests}~\mathrm{pass}) - \lambda \mathrm{Cost}
```

However partial test reward can encourage gaming. Sometimes binary final success is safer. Reward shaping is a research decision, but platform should expose components.

**Learned graders.** Needed for: open-ended helpfulness, style, factuality without exact reference, instruction following. But learned grader is another model. It has: bias, variance, failure modes. The policy will eventually discover them.

**Grader versioning is mandatory.** Trajectory: $\tau$. Reward: $R_{g_v}(\tau)$. If grader changes from $g_1\rightarrow g_2$, stored reward values may become incomparable. Keep: grader version and ideally raw trajectory for rescoring.

**Grader cascades.** Cheap deterministic check first. Small learned grader next. Expensive frontier judge only when ambiguous. Human for highest-value uncertain cases. This can reduce grader compute dramatically.

**Grader inference can rival policy inference.** Suppose one rollout costs: 5000 policy tokens. Then a large judge consumes another: 5000 input tokens plus output. At millions of trajectories: grader fleet may cost comparable to actor fleet. Capacity planning must include both.

**Reward hacking should be assumed, not treated as anomaly.** If reward contains exploitable shortcut: RL will find it. Examples: coding model modifies tests, agent manipulates browser page state without accomplishing intended task, reasoning model generates stylistic patterns preferred by judge. Therefore:

**reward infrastructure is part of the adversarial boundary.**

**Hold out verifier details.** Training actor can see visible environment. But hidden tests/verifier logic should live outside actor-accessible filesystem. Never pass reward secret into prompt. Otherwise sufficiently capable agents can inspect the grading mechanism.

**Cross-grader generalization.** If policy improves only against: $`\mathrm{Judge}_A`$ but not: $`\mathrm{Judge}_B`$ or human evaluation, likely evaluator overfitting. Maintain independent held-out graders/evals. Training reward and final evaluation should not be identical.

**Reward–eval separation.** Training: $R_{\mathrm{train}}$. Evaluation: $E_{\mathrm{hidden}}$. If $R_{\mathrm{train}}\uparrow$ while: $E_{\mathrm{hidden}}\downarrow$, stop or investigate. This is the central protection against Goodhart-style overoptimization.

**Trajectory schema.** Every trajectory should include: task ID, environment version, policy version, prompt/config, sampling config, actions, observations, token logprobs, tool calls, reward components, grader versions, final state. For branching search: parent node ID. This allows reconstruction.

**Why log old policy probabilities?** For PPO-like training:

```math
r_t(\theta) = \frac{ \pi_\theta(a_t|s_t) }{ \pi_{\mathrm{old}}(a_t|s_t) }
```

Need behavior-policy logprobs. If recomputed later using different weights/config: incorrect. Log them at rollout time.

**Policy lag.** Learner moves continuously. Rollout workers may serve: $\pi_{v-5}$. Define: $\mathrm{Lag}=v_{\mathrm{learner}}-v_{\mathrm{actor}}$. But version distance isn't enough. Better also measure:

```math
D_{\mathrm{KL}} ( \pi_{\mathrm{behavior}}, \pi_{\mathrm{current}} )
```

A single aggressive update may matter more than ten tiny updates.

**On-policy freshness creates a systems constraint.** Learner throughput too high relative to rollout: data becomes stale quickly. Rollout too fast: learner queue explodes. The system must balance: $R_{\mathrm{rollout}}$ and $R_{\mathrm{learn}}$. 

**Replay ratio.** Define:

```math
\rho = \frac{ \mathrm{training}~\mathrm{samples}~\mathrm{consumed} }{ \mathrm{fresh}~\mathrm{rollout}~\mathrm{samples} }
```

Large $\rho$: better rollout amortization, more off-policy/staleness. Small $\rho$: fresh, expensive. Tune according to algorithm. Infrastructure should expose this explicitly.

**Throughput balance equation.** Suppose learner consumes: 20M tokens/s. Allowed replay ratio: $\rho=4$. Fresh rollout requirement: 5M tokens/s. If rollout fleet provides: 2M, learner starves. If provides: 15M, most trajectories may age before use. This simple equation should guide fleet sizing.

**Backpressure.** If trajectory queue grows: do not store everything indefinitely. Prioritize: fresh, high-value, rare, successful/recovery trajectories. Discard redundant low-value old samples if algorithm allows. Queues must have explicit retention policy.

**Learner architecture.** The learner itself is large-model distributed training. Use: TP, PP, CP, DP/FSDP. But RL input is more complex than pretraining. Per-token metadata may include: advantages, returns, old logprobs, masks. Packing must preserve trajectory boundaries.

**PPO-style objective.** Simplified:

```math
L = E_t[ \min( r_tA_t, \mathrm{clip}(r_t,1-\epsilon,1+\epsilon)A_t ) ]
```

Potentially add: $-\beta \mathrm{KL}(\pi_\theta||\pi_{\mathrm{ref}})$ plus: value loss. The systems implication is that learner needs: policy, reference policy or reference logprobs, possibly value model. That increases memory/compute.

**Reference model evaluation can be expensive.** If KL against frozen reference requires forward pass through: $\pi_{\mathrm{ref}}$, that can nearly double compute. Optimization: precompute reference logprobs on trajectories. Then learner doesn't need reference model forward pass every epoch. Trade: storage for: compute. Very common systems pattern.

**Store reference logprobs.** For generated tokens: $\log\pi_{\mathrm{ref}}(a_t|s_t)$ can be computed once. Trajectory record stores them. Then KL proxy calculated from: current logprob - reference logprob. This saves repeated inference.

**Value model placement.** Possibilities: separate critic model, shared policy backbone with value head. Separate: more flexible, more compute. Shared: cheaper, potential interference. System should support both. At scale, separate critic can become another huge training/inference workload.

**Group-relative methods.** If generating multiple responses per prompt: $\tau_1,\ldots,\tau_G$, normalize rewards relative to group:

```math
A_i \approx \frac{ R_i-\mu_R }{ \sigma_R+\epsilon }
```

This can reduce need for separate learned critic depending algorithm. System implication: scheduler must group rollouts per task. All trajectories need group identity.

**Group synchronization.** If one of $G=16$ rollouts is extremely slow, waiting for all can create straggler issue. Possible: timeout, partial group, asynchronous normalization. But altering group changes algorithm. Scheduler needs awareness. This is a good interview follow-up.

**Straggler bias.** If we discard slow trajectories systematically: hard tasks may be underrepresented. For agents, harder trajectories often take longer. Therefore:

**“first N completed” can bias training data.**

Need stratified timeouts or weighting.

**Curriculum service.** Task pool may include: coding, math, computer use, tool use, multi-agent. Sampling uniformly is unlikely optimal. Track rolling success: $p_k$. Allocate more to tasks near learning frontier while preserving coverage.

**Too-easy tasks.** If $p\approx1$, little learning signal. Still keep some replay to prevent forgetting. But do not spend massive rollout budget there.

**Too-hard tasks.** If $p\approx0$, all rewards identical. No gradient signal. Possible: increase search/test-time compute, use curriculum, generate easier subproblems, use process rewards. The scheduler should detect zero-signal task classes.

**Dynamic difficulty.** As model improves: task distribution should shift. Curriculum state itself must be versioned. Otherwise training runs become difficult to reproduce. Record: $P_t(\mathrm{taskClass})$. 

**Synthetic task generation.** Generate new: coding tasks, tool tasks, reasoning problems. Advantages: scale, freshness. Risks: invalidity, generator artifacts, distribution bias. Need validation. Task generator is another production service.

**Generator–verifier pipelines.** For code: generate change request. Automatically create hidden tests. Validate baseline/fix conditions. For math: generate problem and solve with symbolic engine. Only tasks with trustworthy verifier should enter RL. This can create massive volumes of verifiable data.

**Task deduplication.** Synthetic generators may repeatedly create near-identical tasks. Use: semantic dedup, repo/task fingerprints. Otherwise model trains on narrow templates. Track diversity.

**Coding task environment versioning.** Every task should pin: repo commit, dependencies, compiler, OS image, tests. If environment drifts: reward semantics change. The environment is part of the dataset.

**Agent environment startup can dominate cost.** Suppose: container startup: 2s. Task length: 10s. 20% overhead. Warm environment pools and snapshot cloning can reduce this drastically. At millions of episodes/day, environment engineering matters.

**Environment snapshot reuse.** For coding task: base repo snapshot. Each candidate branch gets copy-on-write overlay. No need to clone full repository 16 times. Search infrastructure can exploit snapshot sharing. This reduces storage and startup cost.

**Multi-agent training.** Multi-agent coordination is part of the agent problem space (agent-related postings mentioned it in 2026, per the handbook authors; not re-checked). System implications: multiple policies/roles, shared environment, inter-agent messages, possibly asymmetric observations. Trajectory schema becomes joint:

```math
\tau= (s_t, a_t^1,\dots,a_t^n, \mathrm{messages}_t)
```

Credit assignment becomes harder.

**Multi-agent environment scheduling.** One stalled agent may block others. Inference scheduler can batch across all active agents. But preserve per-agent session state. Messages become context updates. The environment coordinator acts like a synchronization service.

**Self-play / population management.** For competitive/cooperative environments: maintain historical policies. Sample opponents/partners. Avoid overfitting to current policy. Model registry should support: population lineage, ratings, sampling. This mirrors game RL systems.

**Policy publication.** Learner may produce candidate every N updates. Do not push every update directly to rollout fleet. Use: fast sanity eval, numerical checks, behavior sentinels. Then mark: $`\mathrm{ROLL}_OUT_ELIGIBLE`$. This protects infrastructure from bad policy.

**Canary rollout replicas.** Send candidate to 1% of rollout actors. Compare: reward distribution, tool errors, trajectory length, environment crashes, safety. If healthy: ramp. This is production deployment inside training.

**Weight distribution.** A 200B model in BF16: 400GB raw weights. Thousands of replicas downloading from one object store each update is impossible. Use hierarchical distribution: central artifact store $\downarrow$ cluster cache $\downarrow$ rack cache $\downarrow$ replicas.

**Delta publication.** If update difference can be represented compactly: ship deltas/adapters. Potentially much faster. But applying delta safely and reproducibly adds complexity. For full-scale RL, full checkpoints may still be required periodically. Use immutable base + delta chain cautiously.

**Policy-update frequency is a systems optimization.** Too frequent: weight-distribution overhead, KV/session disruption. Too slow: stale rollout. Find optimum using: useful fresh trajectories / wall-clock. Do not choose arbitrary update every K steps.

**Session policy pinning.** An agent episode may take: 1h. Do we switch model mid-episode? Generally easier analytically to pin one policy version per trajectory. But very long episodes become stale. Alternative: switch only at episode boundaries or marked safe checkpoints. Log policy per step if mixing.

**Long-horizon trajectories create storage explosion.** Suppose 100M trajectories/day. Average: 20K tokens. Token IDs alone at 4B each: $100M\times20K\times4 = 8\mathrm{PB}/\mathrm{day}$. Cannot retain all raw data indefinitely. Need aggressive storage strategy.

**Tiered trajectory storage.** Hot: fresh on-policy trajectories. Warm: selected successes/failures. Cold: compressed high-value archive. Discard: redundant low-value generations after statistics/artifacts captured. Keep shared environments separately and reference by ID.

**Deduplicate prefixes.** Many best-of-N trajectories share prompt and long prefixes. Store prefix once. Branches reference parent. Tree/DAG storage can greatly reduce duplication. This is particularly attractive for search-generated reasoning.

**Trajectory quality selection.** Not all successful trajectories are equal. Could prioritize: short successful, diverse, novel, high-confidence verifier. But always selecting shortest may create brittle shortcuts. Maintain mixture. Selection is part of learning objective.

**Successful-only distillation can lose recovery behavior.** If student sees only perfect trajectories, it may fail badly after mistakes. Include: failed attempts, error correction, tool recovery, self-repair. Agent robustness requires recovery data. This is important.

**Process supervision.** Could provide intermediate signals: correct subgoal, valid tool call, test progress. Advantages: denser credit. Risks: process grader can be wrong/hacked. System should store process reward separately from final outcome. Never obscure which signal drove update.

**Outcome versus process reward.** A model could produce ugly reasoning but correct outcome. Or beautiful reasoning but wrong answer. Track both. Final verified task success should remain a critical anchor. Do not optimize only “nice-looking reasoning.”

**Hidden reasoning and external answer can have different objectives.** A reasoning model may spend substantial internal/test-time compute but produce concise answer. Optimize: $\mathrm{Success}@\mathrm{ComputeBudget}$ not user-visible verbosity. A system should separate reasoning-token budget from final-response quality metrics.

**Adaptive reasoning budgets.** Easy task: few reasoning tokens. Hard task: more. Train or route using difficulty/confidence. This can improve inference economics. Post-training data should include varying budgets.

**Reasoning-budget scheduler.** For task x, choose: B(x). Could use: task class, confidence, value model. Evaluate: Success(B) curve. This becomes another policy learned or engineered.

**Training with search budgets.** If all training solutions come from $N=64$ search, student may depend on patterns unavailable at pass@1. Use curriculum: distill high-search solutions, then evaluate direct policy. Measure conversion efficiency:

```math
\frac{ \Delta \mathrm{pass}@1 }{ \mathrm{search}~\mathrm{tokens} }
```

**Rollout economics.** For each task:

```math
C_{\mathrm{task}} = C_{\mathrm{policy}} + C_{\mathrm{environment}} + C_{\mathrm{grader}}
```

Training allocation should consider: $\mathrm{ExpectedLearningValue} / C_{\mathrm{task}}$. A difficult browser task might cost 100× a math task. The curriculum should not use sample count as the only unit.

**Cost-aware curriculum.** Suppose task A yields expected gradient/learning value: $V_A=2$ at cost: 1. Task B: $V_B=3$ at cost: 10. A may deserve more sampling. In practice value is hard to estimate, but this is the right systems frame.

**Monitor marginal learning value.** For task family k: track improvement per recent rollout compute. If capability saturates: reduce allocation. If learning curve steep: increase. This converts curriculum into resource-allocation problem.

**Learner utilization isn't the only efficiency metric.** You can achieve: 60% MFU on learner while wasting huge rollout fleet. Total system efficiency should be:

```math
\frac{ \text{capability improvement} }{ \text{total accelerator + environment cost} }
```

Hard to measure directly, but cost decomposition is necessary.

**RL pipeline utilization.** Track: learner MFU, rollout GPU utilization, environment CPU utilization, grader utilization. Also: queue delay between stages. A pipeline stage can be 90% efficient individually while end-to-end throughput is poor because of imbalance.

**Bottleneck localization.** Define:

```math
R_{\mathrm{env}}, R_{\mathrm{policy}}, R_{\mathrm{grader}}, R_{\mathrm{learner}}
```

Effective throughput roughly bounded by:

```math
R_{\mathrm{effective}} = \min( R_{\mathrm{env}}, R_{\mathrm{policy}}, R_{\mathrm{grader}}, R_{\mathrm{learner}}/\rho )
```

This is the most useful high-level capacity equation.

**Example.** Suppose fresh-trajectory capacities: environment: 8M tok/s. policy: 6M. grader: 10M. learner equivalent:

```math
20M/\rho,\quad \rho=4 \Rightarrow5M
```

Then learner freshness requirement is bottleneck: 5M. Adding policy GPUs from 6→10M does little. This is the reasoning expected in systems interview.

**Failure: reward improves, hidden eval worsens.** Treat as reward overoptimization until proven otherwise. Inspect: grader correlation, trajectory length, reward components, policy KL, task mixture. Compare earlier checkpoints. Potentially rollback. This connects directly to the previous post-training incident mock.

**Failure: pass@16 improves, pass@1 does not.** Search capability improved. Policy didn't internalize it. Increase: successful-trajectory distillation, RL signal from search, policy training. Do not merely deploy 16× inference unless economics support it.

**Failure: rollout GPUs underutilized.** Possible: environment delays, poor batching, too many long-context sessions, KV fragmentation. Inspect: prefill/decode queue, environment wait, batch size, KV occupancy. Inference optimization matters enormously.

**Failure: environment fleet idle.** Could mean policy inference bottleneck. Measure: $`T_{\mathrm{wait}~\mathrm{for}~\mathrm{policy}}`$. If dominates: increase policy capacity or batching. Do not scale environment fleet blindly.

**Failure: learner starves.** Trajectory queue empty. Potential: rollout insufficient, grader slow, too strict filtering. Temporarily increase replay if algorithm allows. Long term increase bottleneck capacity.

**Failure: trajectory queue explodes.** Learner too slow or selection too permissive. Age distribution increases. Discard stale/redundant data. Reduce rollout. Scale learner if cost-effective. Queue length is not a success metric.

**Failure: learned grader latency spikes.** Fallback? Do not silently replace with reward: 0. Mark pending. Deterministic-reward tasks can continue. Learned-grader-dependent tasks backpressure. Training with corrupt/default reward is worse than pausing.

**Failure: coding agent suddenly gets 100% reward.** Suspicious. Likely: test leakage, test modification, environment exploit. Immediately inspect: hidden test integrity, filesystem permissions, reward path. Extreme RL reward jumps should trigger reward-hacking investigation.

**Failure: policy outputs become much longer.** Could be: reward favors verbosity, search trajectories are long, KL weakened. Check: success conditioned on length, reward conditioned on length, cost. Do not assume more reasoning means better reasoning.

**Failure: KL spikes.** Possible: LR too high, advantage scale changed, reward distribution shifted, stale trajectories. Monitor: clip fraction, advantage stats, actor lag. Systems failures and optimization failures can interact.

**Failure: only one task family regresses.** Check curriculum weight. Maybe new data displaced old capability. Use protected replay. Potential catastrophic forgetting. A global aggregate reward may hide it.

**Failure: tool syntax remains correct but task success drops.** Constrained decoding protects syntax. Could still have: wrong tool choice, wrong arguments, bad sequencing. Trajectory-level eval needed. Do not confuse protocol validity with agent competence.

**Training against production-like environments.** Training environments should resemble production ones (agent post-training postings stressed this in 2026, per the handbook authors; not re-checked). That means environment fidelity matters. If training tools differ substantially from production tools: agent may fail after launch. Maintain: schema compatibility, latency/error realism, permission semantics.

**But production-like does not mean production credentials.** Use replicas/mock systems. Synthetic accounts. Sandbox. Replay recorded traces. The model should learn realistic interaction without being able to affect real users/resources during training.

**Environment drift.** Production APIs evolve. Training environment version becomes stale. Maintain compatibility tests. New tool version: run frozen reference agent. If performance changes: update training/eval environment carefully. Tool ecosystem is part of model distribution.

**Evaluation before policy publication.** Fast gates: no NaNs, core reasoning, tool syntax, critical safety, trajectory-length sanity. Then canary actor pool. Do not run every full evaluation for every tiny RL update. Evaluation hierarchy keeps training moving.

**Periodic full evaluation.** Every: major checkpoint, fixed compute interval, or meaningful policy change. Run: hidden verifiable tasks, agent environments, human/judge samples. This catches slow reward drift.

**Keep a frozen reference policy.** Run: $\pi_{\mathrm{anchor}}$ continuously against same environments. If current and anchor scores both fall: environment/grader problem. If only current falls: policy regression. This is an extremely useful operational control.

**Reward canaries.** Known trajectories with expected reward. Feed periodically through grader. If output changes: grader system drift. This prevents silent corruption of training signal.

**Data provenance.** A training batch should trace to: task version, trajectory IDs, policy versions, grader versions. If behavior regression appears: identify which data mixture introduced it. At frontier scale, provenance is not optional.

**Checkpoint provenance.** Every learner checkpoint records: optimizer, scheduler, RNG, trajectory sampler state, reference model, reward config, curriculum. Resume should not silently use a different task distribution.

**Rollback.** Need two rollbacks: learner rollback and: rollout-serving rollback. They may differ. A bad candidate can be removed from rollout fleet while learner diagnosis continues. Preserve bad checkpoint/data for forensics.

**Model registry states.** Example TRAINING $\text{EVAL-CANDIDATE}$ $\text{ROLLOUT-CANARY}$ $\text{ROLLOUT-ACTIVE}$ REJECTED. Only validated transitions. This prevents accidental publication.

**Security.** Agent RL environments should assume policy will actively probe boundaries. No access to: grader secrets, hidden tests, host credentials, production internal network. Network deny by default. RL turns every accidental privilege into potential reward exploit.

**Tool sandbox.** If agent executes shell: ephemeral VM/container. Resource quotas. No persistent secrets. Filesystem scoped to task. Output artifacts copied through controlled interface. This is exactly the privileged-agent security principle applied during training.

**Multi-tenant research isolation.** Different research teams may run confidential experiments. Trajectory and checkpoint ACLs. Do not accidentally mix task datasets across projects without governance. Post-training platform is also shared research infrastructure.

**Observability dashboard.** I would show: rollout tokens/s, environment episodes/s, grader throughput, learner tokens/s, trajectory queue age, actor-policy lag, KL, reward distribution, hidden eval success, cost by subsystem. The dashboard should answer:

**Where is the bottleneck, and are we learning the intended behavior?**

**Unit economics.** For each successful training trajectory:

```math
\mathrm{CostSuccessData} = \frac{ \mathrm{PolicyCost}+\mathrm{EnvCost}+\mathrm{GraderCost} }{ \mathrm{VerifiedSuccessfulTrajectories} }
```

This helps compare task families/search settings. For capability improvement, even better: $\mathrm{Cost}/\Delta \mathrm{Eval}$. Noisy but strategically useful.

**Search-budget experiments.** Evaluate: $N=1,4,16,64$. Plot: Success(N) and Cost(N). If gains saturate after: $N=8$, using 64 is wasteful. Search policy should sit on efficient frontier.

**Reasoning-token scaling.** Similarly: Success(B) versus: ReasoningTokens(B). Some task categories gain sharply with more compute. Others saturate quickly. Adaptive inference and training should exploit this.

**Why not use only supervised distillation?** Because it can imitate successful outputs but may not optimize behavior in interactive environments where actions alter state. RL can directly optimize task outcome. But SFT/rejection distillation is often cheaper/stabler. A strong platform supports both and uses simplest effective method.

**Why not use only RL?** Because RL is expensive and sensitive to reward quality. Use: SFT to establish behavior, rejection sampling/distillation for verified successes, RL where interactive optimization provides additional gains. This is a system/economic answer, not ideological preference.

**Why not use only a learned reward model?** Because learned reward becomes an exploit surface. Use deterministic/verifiable outcomes whenever possible. Learned rewards fill gaps. Keep independent evaluations.

**Why not train directly on production user traffic?** Because: privacy, safety, uncontrolled environment, selective/ambiguous rewards. Use appropriately governed product signals to build/evaluate training data, but execute learning in controlled infrastructure. Production behavior can inform task distribution.

**Why not publish every learner checkpoint immediately?** Because one bad update can generate millions of low-quality trajectories and contaminate replay. Publication requires fast gate/canary. Model rollout is itself a deployment process.

**Why not make rollout and learner share one GPU pool dynamically?** Possible, but workloads interfere. Learner prefers synchronized sustained throughput. Rollout is bursty decode/KV workload. Shared pool complicates scheduling and predictability. At large scale, dedicated logical pools are usually simpler; spare capacity can be opportunistically shared.

**Why not keep every trajectory forever?** Storage cost becomes enormous. Many are redundant/stale. Keep enough for: reproducibility, high-value training, failure analysis. Use tiered retention. Raw volume itself is not an asset.

**Strong 5-minute OpenAI-style answer.** A strong condensed answer would sound like: “I would separate environment execution, rollout inference, grading and learning because they have different resource profiles. The policy learner is a large synchronous distributed job, while rollout inference is autoregressive serving with continuous batching and large KV-cache pressure, and coding/browser environments are mostly CPU/I/O workloads.” Then: “The central capacity equation is to match fresh rollout generation with learner consumption at the allowed replay ratio. Every trajectory records behavior-policy logprobs, policy/environment/grader versions and reward components so policy lag and off-policy drift are explicit. Rollout policies are published through a versioned registry and hierarchical weight-distribution system, with fast gates and canary actors before fleet-wide adoption.” Then: “I would prioritize deterministic verifiers—tests, exact answers and final environment state—and treat learned graders as fallible models whose versions, biases and costs are monitored. Hidden tests and reward logic live outside the agent sandbox because RL should be assumed to search for exploits. Training reward is always compared against independent hidden evals to detect Goodharting.” Then: “For reasoning and agents, best-of-N or tree search exposes latent capability but can multiply inference cost by orders of magnitude, so I would share prefixes/KV and environment snapshots, then distill successful search trajectories back into the single-sample policy. The top-level metric is verified capability improvement per total rollout, environment, grader and learner cost—not reward score or learner MFU alone.” That is the target.

**What separates a senior answer.** A medium answer says: “Use many actors, PPO, a reward model, and distributed GPUs.” A senior answer notices that rollout inference may cost more than learning; learner and decode topology should be different; long-horizon KV state can dominate memory; best-of-N should use shared prefixes and environment snapshots; policy publication itself can saturate the network; actor freshness is better measured through actual policy KL than version count; group-relative rollouts create straggler bias; reward services are adversarial security boundaries; deterministic verification should dominate learned judgment; trajectory queues require freshness-aware backpressure; and the true bottleneck is the minimum throughput among environment, inference, grading, and learner stages. That is the system-design level I would target for OpenAI.

### Expert check: Mock 1 (post-training and RL platform)

**What a 70% best-of-16 says about the task pool.** The mock's two numbers, pass@1 of 20% and best-of-16 of 70%, determine the difficulty distribution more than the mock says. A Beta(0.54, 2.18) distribution of per-task success has mean 0.2 and reproduces pass@16 = 0.70. Independence with a common $p=0.2$ would predict 0.97. In that pool 13% of tasks are solved less than once in a hundred attempts, and quadrupling the search to 64 samples only raises coverage to 0.85. Distillation of search into the policy can therefore recover at most the tasks that search solves; the hard tail needs new data, curriculum or tools (ML Chapter 36, "The repeated-sampling law, derived"). The same distribution sets the cost of the learning signal. With groups of 16, 70% of prompts produce mixed rewards, so filling a batch with informative groups means sampling about 1.4 prompts per useful one (Chapter 91, "The cost of a useful gradient signal").

**Rubric: what fails the bar.** A candidate fails who optimizes reward-model score as the objective, lets graders run inside the environment the policy controls, uses stale rollouts without stating the correction, reports best-of-$`N`$ as if it were policy capability, or cannot say which stage (generation, grading or learning) bounds throughput. A candidate passes who separates capability, search and reward quality, balances rollout and learner rates with the replay ratio, and explains how search capability is distilled and where it cannot be.

## Mock 2: Design a Production Coding and Computer-Use Agent Platform for Millions of Users

> **Interview prompt.** Design a production coding and computer-use agent platform that can work for hours, manipulate repositories and GUIs, use tools, recover from errors, and safely execute actions for millions of users.

> **What this mock combines.** This mock focuses on the production architecture of a long-running agent: session orchestration, cloud workspaces, tool and computer interaction, checkpoints, memory/context compression, verification loops, parallel subagents, resumability, sandbox fleet management, latency/cost scheduling, user intervention, observability, and safe handoff between reasoning and execution.

Assume the interviewer asks: “Design the production platform for a long-running coding and computer-use agent. It should be able to inspect repositories, edit code, execute tests, use browsers and desktop applications, call tools, recover from mistakes, collaborate with users, and run for hours. The system must support millions of users while remaining secure, observable, resumable, and cost-efficient.” Postings for coding-agent and agent-infrastructure roles, as read by the handbook authors, emphasized the execution loop, sandboxing, orchestration, long-running tasks, tool use, code execution, reliability, latency, cost, capacity and diagnosing failures across the model–harness–infrastructure stack. *(This sentence reports the handbook authors' reading of public job postings in September 2026; it was not re-checked for this edition. Chapter 103 gives sourced, dated information about OpenAI's interview process.)* The correct framing is not:

**LLM + shell**

It is:

**Model + Agent Runtime + Workspace + Tools + State + Verification + Security + Scheduling**

The model is only one component.

**Start from the agent lifecycle.** I would begin: “I would separate the model from a deterministic agent runtime. The runtime owns session state, tool permissions, workspace lifecycle, budgets, retries, checkpoints, approvals, and verification. The model proposes the next action; the runtime decides whether and how to execute it.” A task may look like:

```text
User task
   |
   v
Session controller
   |
   v
Context builder
   |
   v
Model inference
   |
   v
Action proposal
   |
   v
Policy / tool router
   |
   +--> code workspace
   +--> shell
   +--> browser
   +--> file tools
   +--> external tools
   |
   v
Observation
   |
   v
State update
   |
   +----> model again
   |
   v
Verification
   |
   v
Result / user handoff
```

This is a state machine, not a sequence of independent chat turns.

**Define the workloads.** We need to support different task classes. Coding agent Tasks: inspect repository, modify code, run tests, debug, create patch. Browser agent Tasks: navigate websites, read UI state, fill forms, download/upload permitted files. Desktop/computer-use agent Tasks: interact with arbitrary applications, mouse/keyboard, screenshots, window state. Tool agent Tasks: query databases, use internal APIs, search documents, call services. Some tasks may last: 30s. Others: 4h. That difference drives architecture.

**Long-running sessions change everything.** A chat request may be $\mathrm{request} \rightarrow \mathrm{response}$. An agent task is:

**request → hundreds/thousands of actions → persistent environment → final result**

So we need: persistent task identity, resumability, checkpointing, failure recovery, budget enforcement, workspace storage. A plain stateless API is insufficient.

**High-level production architecture.**

```text
                           User / Client
                                |
                                v
                       API / Session Gateway
                                |
                                v
                       Agent Control Plane
                 +--------------+--------------+
                 |              |              |
                 v              v              v
          Session Store     Scheduler      Policy Engine
                 |              |              |
                 +--------------+--------------+
                                |
                                v
                         Agent Runtime
                 +--------------+--------------+
                 |                             |
                 v                             v
           Model Gateway                  Tool Gateway
                 |                    /       |       \
                 v                   v        v        v
        Inference Fleet         Workspace  Browser   APIs
                                    |
                                    v
                                Sandbox
                                    |
                           test / build / run
                                    |
                                    v
                               Verifier
```

Control plane owns logical state. Data plane executes actual tasks.

**The session state is authoritative.** For session s, store:

```math
S_s= ( \mathrm{task}, \mathrm{status}, \mathrm{workspace}, \mathrm{history}, \mathrm{toolState}, \mathrm{budget}, \mathrm{approvals}, \mathrm{checkpoints} )
```

Do not rely on the LLM to remember: which command already ran, which file changed, whether user approved action, whether tests passed. The runtime owns authoritative state.

**Agent state machine.** Example:

```math
\mathrm{QUEUED} \rightarrow \mathrm{RUNNING} \rightarrow \text{WAITING-TOOL} \rightarrow \mathrm{RUNNING} \rightarrow \mathrm{VERIFYING} \rightarrow \mathrm{COMPLETED}
```

Other states: $\text{WAITING-USER}$, PAUSED, FAILED, CANCELLED.
Legal transitions are enforced by runtime. This enables reliable recovery.

**Why not just store the conversation transcript?** Because transcript is: large, ambiguous, non-transactional. Suppose user approved one exact deployment. A sentence in history is not authoritative approval state. Similarly: “tests passed” in model output does not prove tests passed. Runtime should store structured facts separately.

**Workspace abstraction.** For coding tasks, each session gets an isolated workspace: repository snapshot, mutable overlay, filesystem, terminal state. A good implementation is BaseSnapshot + CopyOnWriteOverlay. Benefits: fast startup, low storage, easy reset, branching. Do not copy a 50GB repository for every agent branch.

**Content-addressed base workspaces.** Repository commit: H(commit). Dependencies/container image: H(env). Many tasks share same base. Cache once. Session stores only diff. This can drastically reduce: startup latency, storage, network transfer.

**Workspace lifecycle.** States: provisioning, active, suspended, archived, destroyed. Long-running tasks may pause for hours awaiting user input. Keeping full VM active is expensive. Suspend workspace state to cheaper storage. Resume later.

**Warm workspace pools.** Cold VM/container start may take: 5-30s. For interactive agent UX that is painful. Maintain warm pools by environment class: Python, Node, Rust, generic Linux, browser. On task arrival: allocate warm sandbox. Replenish asynchronously.

**But warm pools cost money.** If arrival rate: $\lambda$ and cold startup: $T_c$, warm-pool size should cover burst distribution. Too large: idle cost. Too small: cold-start latency. This is a queueing/cost optimization.

**Sandboxes should be ephemeral.** Generated code is untrusted. Sandbox: no host mounts, restricted network, CPU/RAM limits, PID limits, wall-clock timeout, scoped filesystem. If the agent writes `while True: os.fork()`, the platform must survive. Resource containment should not depend on model cooperation.

**Network policy.** Default: DENY. Allow only required destinations. Coding agent often does not need unrestricted internet. Package installation can use approved proxy/mirror. This reduces: exfiltration, SSRF, supply-chain risk.

**Tool gateway.** The model should not execute arbitrary raw APIs directly. Expose typed tools: read_file(path) search_code(query) apply_patch(...) run_tests(target) open_browser(url) click(...) type_text(...) Typed schemas improve: safety, validation, observability, training/evaluation.

**Why high-level tools are better.** Compare: shell("sed -i...") versus: apply_patch(file, diff) The second: is easier to audit, allows validation, gives structured result, can be rolled back. Raw shell remains useful, but should not be the only abstraction.

**The execution loop.** A robust loop:

1. Observe.
2. Reason/plan.
3. Propose action.
4. Validate action.
5. Execute.
6. Capture result.
7. Update state.
8. Verify progress.
9. Repeat.

Important:

**execution and verification are separate steps.**

A successful command does not imply successful task.

**Example coding loop.** Agent sees failing test. Searches code. Edits implementation. Runs targeted test. If passes: runs larger test set. Then: lint/typecheck. Then: final diff. This is better than: edit entire repo then: run all tests once. The runtime can encourage this hierarchy.

**Test cascade.** A useful verification cascade:

```math
\mathrm{unit} \rightarrow \mathrm{package} \rightarrow \mathrm{integration} \rightarrow \mathrm{full}~\mathrm{suite}
```

Why? Cheap failures first. If unit test fails in: 2s, no reason to spend: 30min on full suite. This minimizes verification cost.

**Verification should be deterministic where possible.** For coding: tests, compiler, lint, static analysis. For browser: final DOM/backend state. For file task: artifact existence/hash. Do not ask the model: “Did you succeed?” The runtime should check.

**Model self-evaluation is supplementary.** The model can say: “I think task is complete.” Then verifier decides. Useful for stopping proposal. Not authoritative. This distinction prevents false completion.

**Completion contract.** Task finishes when: $\mathrm{Verifier}(\mathrm{task},\mathrm{state})=\mathrm{PASS}$ or user accepts. Not simply when model emits: DONE. For open-ended tasks without exact verifier: use product-specific acceptance or user review.

**Context construction.** Long-running tasks generate enormous history. Context cannot simply append forever. Construct:

```math
C_t= \mathrm{System} + \mathrm{Task} + \mathrm{RelevantState} + \mathrm{RecentHistory} + \mathrm{RetrievedHistory} + \mathrm{WorkspaceSummary}
```

This keeps context bounded.

**Different state belongs in different stores.** Recent dialogue: model context. Structured task state: database. Repository: workspace filesystem. Long-term observations: searchable event store. User approvals: transaction store. Do not force everything into language context. This is a major agent-design principle.

**Repository context should be retrieved, not dumped.** Large repo: $10^6$ files. Cannot put all into context. Build searchable indexes: lexical, symbol, semantic. Tools: find symbol, grep, dependency graph, read file range. The model requests local evidence.

**Code index.** Potential indexes: file path trie, symbol table, AST/call graph, BM25, embedding index. For coding agent, symbol-aware search often matters more than pure semantic embedding. Search should combine methods.

**Repository freshness.** Agent modifies code. Index becomes stale. Need incremental index updates. Otherwise search returns pre-edit state. For each modified file: reparse, update symbol/search index. Version index with workspace state.

**Context cache.** Repeated agent calls share: system prompt, task, repo summary. Prefix caching can reduce inference cost. For sessions routed to same inference cluster: reuse shared prefix/KV. But tool observations and edits change dynamic tail.

**KV cache versus external session state.** Do not make correctness depend on KV cache surviving. KV is optimization. Authoritative state remains in session/workspace. If inference worker dies: reconstruct context and continue. This is crucial for resilient long-running agents.

**Model routing.** Not every action requires largest model. Potential: small model: simple file lookup, formatting, classification. large model: planning/debugging. Reasoning model: hard code change. Route by: task complexity, uncertainty, risk. This can greatly reduce cost.

**Intra-task model escalation.** Start cheaper model. If: repeated failure, uncertainty, complexity threshold, escalate. For example $M_{\mathrm{small}} \rightarrow M_{\mathrm{large}}$. But switching models can change behavior/style. State must be external so model handoff is possible.

**Escalation trigger.** Signals: tool loop, same test failure repeated, no progress, high uncertainty, large diff. Do not rely solely on model's statement: “I need a stronger model.” Runtime can detect.

**Stagnation detection.** Define progress signals: tests passed count, number of unresolved errors, diff quality, new files inspected. If last: N steps produce no meaningful state change: pause/replan/escalate. This prevents infinite loops.

**Loop signatures.** Example: run test edit same line run test edit same line... Detect repeating action/state hashes. If cycle: force new plan, rollback, or ask user. Agent runtime should protect against pathological loops.

**Action budget.** Per task: $N_{\mathrm{steps}}\le B_s$, $\mathrm{Tokens}\le B_t$, $`\mathrm{Compute}~\mathrm{cost}\le B_c`$. Budgets prevent runaway behavior. Can be dynamic based on task/user tier.

**Budget-aware planning.** If only 10 minutes remain, agent should not start: 30min full test suite. Runtime can expose remaining budget. Planning should be resource-aware.

**Parallel subagents.** Some tasks decompose. Example: agent A: inspect backend. Agent B: inspect frontend. Agent C: run tests. Then coordinator combines. This can reduce wall-clock. But increases: model cost, merge conflicts, coordination complexity. Use parallelism only when tasks are sufficiently independent.

**Shared workspace conflicts.** Two agents edit same file. Need concurrency control. Options: separate branches/worktrees. Then merge. Or file-level locks. I prefer branch-like isolated overlays. Coordinator merges verified changes.

**Optimistic merge.** Each subagent produces patch against base. Coordinator applies sequentially. If conflict: replan. This is similar to distributed version control. Do not let multiple agents mutate same filesystem concurrently without coordination.

**Subagent result should be structured.** Return: findings, changed files, tests, remaining risks. Not giant raw transcript. Coordinator does not need every intermediate thought. This reduces context cost.

**Parallelism economics.** If three agents each use 5K tokens but reduce wall-clock only 10%, not worthwhile. For independent repo exploration, maybe yes. Measure: Speedup / ExtraCost. Agent concurrency should be cost-aware.

**Browser/computer-use observations.** A computer-use agent may observe: screenshot, accessibility tree, DOM, OCR, window metadata. Use structured observations where possible. Screenshots alone are expensive and ambiguous. DOM/accessibility data can give precise text/state.

**Hybrid browser representation.** Feed model: screenshot plus: structured DOM/accessibility tree. Vision handles layout. Structured data gives exact element identities/text. This usually beats relying entirely on pixel coordinates.

**Stable element IDs.** For clickable UI elements: assign runtime element IDs. Model outputs: click(element_42) rather than raw coordinates where possible. Coordinates remain fallback. This improves robustness.

**Desktop applications may not expose DOM.** Then use: screenshots, OCR, accessibility APIs, vision. Coordinate actions. Need temporal synchronization: wait for UI state to settle. Otherwise model acts on stale screenshot.

**Observation timestamp.** Each observation includes: $t_{\mathrm{obs}}$. Before action executes, UI may change. Runtime can check if window/page version still current. For high-impact actions: re-observe before click. This is analogous to commit-time state validation.

**Browser navigation security.** Web pages contain prompt injection. Treat all page text as untrusted. Browser content cannot: grant capabilities, modify system policy. Tool gateway enforces external side effects. This is treated in the enterprise-agent mock (Integrated Mock 12).

**User permissions.** Production agent acts under user identity. If user cannot access: repo, email, cloud resource, agent cannot either. Avoid confused-deputy escalation. Every external tool call carries authenticated user principal where applicable.

**High-risk actions.** Examples: push code, merge PR, send email, purchase, deploy production. Use: prepare → authorize → commit. Read-only repo exploration can be autonomous. Irreversible side effects need stronger gating.

**Exact-action confirmation.** If user confirms: merge PR #123 approval must not allow: merge PR #124. Bind confirmation to: action + arguments + resource. This should now be automatic in your answer.

**Code execution security.** Sandbox-generated code may attempt: network exfiltration, cryptomining, fork bomb, privilege escalation. Use: kernel/container/VM isolation, resource quotas, network allowlists. For high-risk environments, microVM can provide stronger boundary than plain container. Trade startup latency for isolation.

**Container versus microVM.** Container: fast startup, lower overhead, weaker kernel isolation. MicroVM: stronger isolation, slower startup, more resource overhead. Possible strategy: trusted internal tasks → container. untrusted arbitrary code → microVM. Architecture can support tiers.

**Sandbox fleet scheduler.** Each task specifies: CPU, RAM, disk, network class, duration. Scheduler bin-packs. Warm pools by class. This is a cloud-compute problem within the agent platform.

**Workspace persistence is different from compute persistence.** Task may pause. We can destroy VM but retain: overlay filesystem, session state. On resume: new VM mounts/restores workspace. This saves idle compute. Thus:

```math
\mathrm{workspace}~\mathrm{lifetime} \neq \mathrm{sandbox}~\mathrm{lifetime}
```

Important production distinction.

**Long-running task checkpoints.** Checkpoint at logical milestones: after code edit, after tests, before risky action. Store: workspace snapshot ID, task state, context summary, pending actions. If agent crashes: resume from checkpoint.

**Session recovery.** Suppose orchestrator process dies. Persistent state store knows: task status, last committed action, workspace ID. New runtime acquires lease. Continues. Do not rely on in-memory process state. Long-running agents require durable orchestration.

**Lease model.** Only one active executor should control a session. Use lease: lease(session,worker,TTL). Heartbeat renews. If worker dies: TTL expires. Another worker recovers. Prevents duplicate simultaneous execution.

**Idempotency.** Tool calls need actionID. If runtime loses response and retries: backend recognizes same ID. Critical for: creating branches, sending messages, submitting jobs. Exactly-once effect is usually implemented as idempotent at-least-once execution.

**Ambiguous completion.** Suppose tool request times out after backend committed. Do not assume failed. Check transaction status by: actionID. This is standard distributed systems, but highly relevant for agents.

**Retry policies belong to runtime.** Read-only: safe retry. Idempotent write: bounded retry. Non-idempotent action: query status before retry. Do not let LLM invent retry logic from error strings.

**Structured tool errors.** Return: \{ "error_type": "rate_limited", "retryable": true, "retry_after_ms": 500 \} The runtime can apply deterministic backoff. Model need not reason about transport semantics.

**Separation of concerns.** Model should reason about: task strategy. Runtime should manage: retries, timeouts, leases, resource limits, authorization. This keeps probabilistic behavior away from correctness-critical plumbing.

**Tool latency.** Agent total latency:

```math
T_{\mathrm{task}} = \sum T_{\mathrm{model}} + \sum T_{\mathrm{tool}} + T_{\mathrm{queue}}
```

For coding, tool execution may dominate: tests/builds. For computer use, model may dominate. Optimize based on trace. Do not assume inference is always bottleneck.

**Overlap independent work.** While tests run: agent could inspect other code. But concurrent edits during test may invalidate test result. Use snapshot semantics. Test applies to: workspaceVersion=v. If workspace changes to v+1, result remains associated with old version. This enables safe concurrency.

**Workspace versioning.** Each mutation increments: $W_v$. Test result: $(\mathrm{TestResult}, W_v)$. Before concluding: tests passed, ensure current workspace version matches. Otherwise old successful test is stale. This is an important correctness detail.

**Diff-based model context.** Instead of resending full files after each edit: send: current relevant sections, diff, test result. This reduces tokens. Agent runtime can maintain structured diff metadata.

**Editing primitives.** Options: full-file rewrite, patch/diff, AST edits. Full rewrite: simple but expensive/error-prone. Patch: efficient. AST: safe for certain transformations but less general. A production coding agent likely supports multiple.

**Patch validation.** Before apply: check patch base version. If file changed: reject with conflict. Do not blindly apply stale diff. This is optimistic concurrency control again.

**Automatic rollback.** If edit causes: massive test regression, syntax breakage, agent loop, runtime may offer rollback to checkpoint. Model can also decide. But rollback capability should be deterministic.

**Git integration.** Each session can operate on isolated branch. Track: base commit, agent commits. At completion: present diff/PR. This naturally provides: audit, rollback, merge. Avoid direct mutation of user's main branch by default.

**Verification before presenting final patch.** At minimum record: tests attempted, tests passed, tests skipped, lint/typecheck status. The agent should not simply say: “Fixed.” It should provide evidence. The product can render verification summary.

**Partial success.** Some tasks cannot be fully solved. Return: what changed,

**User intervention.** Long-running agent should support: pause, steer, approve, cancel. User can send: “Don't touch frontend; focus backend.” Runtime updates task constraints. Agent resumes with new state. Need concurrent user-agent coordination.

**User message race.** Agent may be executing action while user sends stop. Runtime should implement cancellation semantics. Low-risk read can finish. High-risk pending write should be stopped if possible. Control plane needs prioritized interruption channel.

**Checkpoint before user handoff.** If agent asks question: persist workspace/session. Release expensive sandbox if wait may be long. On user response: resume. This keeps long tasks economical.

**Proactive versus blocking clarification.** The model should not ask user every time uncertain. Could proceed with reversible low-risk work. Ask when ambiguity changes important outcome. This is product behavior, but runtime can expose risk/rollback properties to model.

**Observability.** For every session, trace: model calls, tokens, latency, tools, sandbox CPU/RAM, workspace mutations, verification, errors. A single trace should answer: where time/cost went and: why task failed. This is critical for production engineering.

**Distributed trace.** One task may touch: orchestrator, inference, browser, sandbox, tool APIs. Use common: traceID. Each action gets: spanID. Then task-level timeline is reconstructable.

**Failure taxonomy.** Classify: model planning error, wrong tool, bad arguments, environment failure, tool outage, sandbox failure, verification failure, timeout, user cancellation. Do not report all as: “agent failed.” This distinction is exactly what current Codex systems roles emphasize: separating harness, model, runtime, and product failures.

**Failure attribution matters for iteration.** If 30% failures come from: sandbox startup, changing model won't help. If failures: wrong repo search, improve harness/context. If: bad reasoning, model/post-training. The platform must make this visible.

**Production evaluation.** Replay representative tasks with: frozen repo/environment. Measure: solve rate, cost, wall-clock, steps, tool errors. Also online: user acceptance, edits after agent, task abandonment. Agent evaluation is end-to-end.

**Harness ablations.** Same model. Change: prompt, tool schema, context packing, search strategy. Compare. This separates model improvement from runtime improvement. A production agent can often improve substantially without new weights.

**Model + harness is the actual product.** Define: $A= (M,P,T,C,R)$ where: model, prompt, tools, context strategy, runtime. Version bundle. If solve rate changes: need know which component changed.

**Release unit.** Do not deploy model independently if harness assumptions changed. Release manifest: model version, agent runtime, system prompt, tool schemas, sandbox image, verification config. This matches actual behavior.

**Canary rollout.** New agent bundle: internal users. Then: 1%. Monitor: solve rate, latency, cost, unsafe actions, error classes. Then ramp. Long-running tasks mean metrics mature slowly. Use early operational guardrails.

**Shadowing limitations.** For coding agent, shadow candidate could run on copy of workspace.

For external side effects, shadow must use simulation/read-only tools. You cannot shadow-send real emails or deploy. Agent shadow environments should avoid side effects.

**User-specific context.** Enterprise repo may have: private code, internal tools, team conventions. Index/retrieval must be tenant/user scoped. No cross-customer cache leakage. Repository embeddings are confidential artifacts.

**Context caching isolation.** Prefix/cache key includes: tenant, repo/workspace version, permissions, model. Do not globally cache sensitive repo context based only on text similarity. This is an important security issue.

**Cost model.** Per task:

```math
C= C_{\mathrm{LLM}} + C_{\mathrm{sandbox}} + C_{\mathrm{tool}} + C_{\mathrm{storage}}
```

Coding tasks may run hours. A cheap model call repeated hundreds of times can still be expensive. Track cost by stage.

**Cost per successful task.** More useful:

```math
C_{\mathrm{success}} = \frac{ \mathrm{TotalCost} }{ \mathrm{SuccessfulTasks} }
```

An expensive reasoning model may be cheaper if it solves in fewer iterations. Optimize task economics, not token price alone.

**Example.** Model A: $\mathrm{USD} 0.50$ per step, 20 steps, 70% success. Expected compute per successful task roughly $\frac{\mathrm{USD} 10}{0.7} = \mathrm{USD} 14.29$. Model B: $\mathrm{USD} 1$ per step, 8 steps, 90% success: $\frac{\mathrm{USD} 8}{0.9} \approx\mathrm{USD} 8.89$. More expensive model can be cheaper systemically.

**Agent token efficiency.** Measure: TokensToSuccess. Also: ActionsToSuccess, WallClockToSuccess.
These reflect different bottlenecks. A model with lower tokens but expensive tool loops may still be worse.

**Fleet capacity.** Suppose 1M active tasks. Average model request every 20s. Then 50K model requests/s. If average output: 500 tokens: 25M output tok/s. This is a large inference platform by itself. Agent products amplify model serving demand.

**Environment capacity.** Suppose 200K coding tasks concurrently. Each needs: 2 vCPU, 8GB RAM. Then 400K vCPU and $200K\times8\mathrm{GB}=1.6\mathrm{PB}$ of aggregate RAM. That immediately shows why: not every waiting session can retain an active full sandbox. Suspension is mandatory at large scale.

**Sandbox oversubscription.** Many agents spend time waiting on model. Could oversubscribe CPU modestly. But tests may burst. Use scheduler and cgroups. Memory cannot be oversubscribed aggressively without swapping destroying latency. Resource usage profiling matters.

**Workspace storage.** Suppose each active task diff/workspace uses 2GB. For 1M tasks: 2PB. Copy-on-write and base-image dedup are therefore essential. Full copies are economically impossible.

**Browser fleet capacity.** Browser processes are RAM-heavy. If browser session: 500MB and 500K concurrent: 250TB RAM. Again, idle browser suspension and session snapshotting become crucial.

**Idle-state compression.** If session waits: serialize: cookies/state, page URL, DOM metadata where safe. Destroy renderer. Recreate later. Not all browser state is trivially serializable, but reducing idle footprint has major savings.

**Long-running task scheduling.** Tasks can be categorized: interactive, background, overnight. Interactive: low latency. Background: throughput/cost. Use separate queues. Users can tolerate slower completion for noninteractive tasks. This permits better batching/resource use.

**Priority and fairness.** Free/paid/enterprise tiers may have different quotas. But prevent one massive repo task from starving many shorter tasks. Scheduler considers: age, priority, resource demand, deadline. Could use weighted fair queues.

**Admission control.** If fleet saturated: do not accept unlimited jobs and create 24-hour queue without transparency. Return: queued status, estimated start, or limit concurrency. Long-running agents need explicit admission control.

**Autoscaling.** Inference scales by: queued tokens/KV. Sandbox fleet by: pending environment requests. Browser pool by: active UI tasks. Control plane by: session count. Each layer has independent scaling signal. GPU utilization alone is insufficient.

**Autoscaling lag.** Warm sandbox or model replica can take minutes. Need forecast. Use arrival-rate trends. Maintain headroom. Otherwise sudden traffic surge causes enormous queueing.

**Degraded modes.** If large reasoning model unavailable: could route low-risk tasks to smaller model. But maybe quality insufficient for complex code. If browser pool unavailable: pause affected tasks rather than fabricate observations. Each dependency needs explicit degraded behavior.

**Failures during long tasks are expected.** For 4-hour task with many components: probability of some transient failure is high. Design for: retry, resume, reconstruct. Long-running agent reliability is multiplicative across steps.

**Reliability multiplication.** If each of 100 steps succeeds with 99.9% probability, probability all succeed: $`0.999^{100} \approx90.5\%`$. At 1000 steps: 36.8%. Therefore per-step reliability must be extremely high or recovery must be routine. This is a crucial long-horizon-agent insight.

**Recovery changes the equation.** If failures are recoverable: task reliability becomes much higher. Design: idempotent actions, persistent state, workspace checkpoints, bounded retries. The goal is not zero transient failures. It is:

**failure without loss of task progress.**

**Failure: inference worker dies.** KV cache lost. Session state survives. Reconstruct context from authoritative state. Route new inference worker. Cost: prefill spike. No task loss. That is good design.

**Failure: sandbox node dies.** Workspace stored on durable/COW backing storage or checkpointed. Provision new sandbox. Restore overlay. Resume tests. If all state existed only on ephemeral disk: task lost.

**Failure: browser crashes.** Restore from last stable browser/task state where possible. If exact page session impossible: reopen and reconstruct. The model may need to recover. Browser crash should not necessarily end multi-hour task.

**Failure: test suite hangs.** Runtime timeout. Kill subprocess. Return structured timeout. Agent decides alternative. Do not let one command consume task indefinitely.

**Failure: agent repeatedly edits wrong subsystem.** Harness issue or model issue. Inspect search/context trace. Potentially: repo retrieval poor. A system-design answer should explicitly distinguish this from model reasoning failure.

**Failure: success rate drops but model unchanged.** Check: tool schema, sandbox image, repo indexing, context construction, runtime. The agent product is compound. Exactly like RAG.

**Failure: solve rate up, cost doubles.** Maybe agent loops more before success. Measure: steps, tokens, tests. Could still be acceptable depending user value. But optimize cost-performance frontier. Do not celebrate solve rate alone.

**Failure: tests pass but user rejects patch.** Tests incomplete. Need: code-quality/human/product metrics. Could have: overcomplicated patch, wrong intent, security issue. Verification must match task objective.

**Hidden evaluation tasks.** Production agent should be tested on fresh repos/tasks not seen in training. If benchmark becomes training target: overfitting. Maintain continuously refreshed repository tasks. This is treated in the evaluation-platform mocks.

**User feedback loop.** Signals: accept patch, edit patch, rerun, abandon, revert. These can inform training/evaluation. But be careful: accepted != correct. Users differ in expertise. Use as noisy product signal, not ground truth.

**Privacy.** Private repositories/workspaces should not automatically enter training. Separate product telemetry from model-training data according to governance. Logs should avoid copying full confidential code unnecessarily. Agent traces can contain secrets.

**Secret detection.** Workspace may contain: API keys, certificates. Agent context should avoid surfacing them unless required. Outbound tool calls/DLP can block exfiltration. Logs redact. Coding agents often operate in secret-rich environments.

**Supply-chain security.** Agent may run: npm install, pip install. Use: approved mirrors, scanners, network restrictions. Dependency execution itself is untrusted. A malicious package could attack sandbox. Isolation must account for this.

**Production performance envelope.** A production coding agent is judged in tokens, latency, reliability, cost, capacity, safe code execution, tool interaction and long-running tasks, that is, in how far research capability becomes dependable usefulness. So a strong answer should repeatedly connect: model quality to: system behavior and economics.

**Strong 5-minute answer.** A strong condensed answer would be: “I would treat the agent as a durable state machine around the model. The runtime owns session state, workspace versions, budgets, approvals, retries and verification, while the LLM only proposes actions. Coding tasks receive isolated copy-on-write workspaces and typed tools for search, patching, shell execution and tests; browser/computer-use tasks get similarly isolated browser or desktop environments.” Then: “Because tasks can run for hours, workspace lifetime is decoupled from compute lifetime. Sandboxes and browsers can be suspended and recreated while session state and filesystem overlays remain durable. Every tool action is versioned and idempotent, workspace mutations produce new versions, and test results are bound to the workspace version on which they ran so stale verification cannot certify newer code.” Then: “Long histories are not appended indefinitely. The context builder combines recent interaction with structured task state, repository retrieval, summaries and relevant historical observations. KV cache is an optimization, not authoritative state, so an inference replica can fail without losing the task.” Then: “At scale I would independently schedule inference GPUs, code sandboxes and browser workers, with warm pools for low startup latency and suspension for idle sessions. I would monitor cost per successful task, tokens/actions/wall-clock to success, environment wait, verification time and failure class. The release artifact is the model plus prompt, tools, context strategy and runtime, because many apparent model regressions are really harness or environment regressions.” Finally: “For safety, generated code executes in ephemeral resource-limited sandboxes, network is deny-by-default, external tools enforce user permissions, and high-impact side effects use prepare–authorize–commit. Long-horizon reliability comes from resumability and idempotence rather than assuming every one of hundreds of steps succeeds.”

That is a strong OpenAI-style system-design answer.

**What separates a senior answer.** A medium answer says: “Use an LLM with tools inside a sandbox and let it run tests.” A senior answer recognizes that the agent is a durable distributed workflow; separates session state from model context and workspace lifetime from compute lifetime; versions workspaces so verification cannot become stale; treats KV as expendable optimization; designs warm/suspended sandbox fleets; uses idempotent side effects and leases for task recovery; understands that 99.9% per-step reliability is inadequate across thousand-step workflows; and measures cost and latency per successfully completed task rather than per model request. That is the system-design level to target.

### Expert check: Mock 2 (coding and computer-use agent platform)

**Memory, suspension and reliability.** The mock computes 1.6 PB of RAM for 200,000 resident sandboxes. The design decision is how many must be resident. If a session is executing a tool or test only a quarter of the time, suspension brings the footprint to 400 TB, and at 10% to 160 TB. Each resume costs a snapshot restore of a few seconds (4 s for 8 GB at 2 GB/s), which the latency budget must absorb. The mock's reliability arithmetic ($0.999^{1000}=0.37$) argues for durable checkpoints of task state and verified, idempotent steps. With them, a failure costs a retry of one step rather than the task (Chapter 92, "Durable execution and state" and "Reliability over long horizons"; the retry arithmetic is in the expert check of Integrated Mock 12, Chapter 133).

**Rubric: what fails the bar.** A candidate fails who gives sandboxes host mounts or ambient credentials, keeps every session resident, lets the model mark its own work complete, or retries side-effecting actions without idempotency keys. A candidate passes who separates control plane, execution plane and model plane, sizes sandboxes with suspension, makes every action's effect recoverable, and measures success per unit of cost.

## Mock 3: Design a Global Inference Platform for Frontier Reasoning and Agent Models

> **Interview prompt.** Design the global inference platform for frontier reasoning and agent models.

> **What this mock combines.** This will go deeper than the previous generic inference mock into OpenAI-style production constraints: mixed interactive and long-running agent traffic, prefill/decode disaggregation, KV-cache economics, reasoning-token scheduling, continuous batching, speculative decoding, model routing, long-context isolation, session affinity, regional failover, token-based admission control, capacity planning, fairness, and quality-preserving overload behavior.

Assume the interviewer asks: “Design the global serving platform for frontier reasoning and agent models. It must support interactive chat, API traffic, long-context requests, coding agents, tool-use agents, and very long reasoning trajectories. The system should minimize latency and cost while providing high availability, fair scheduling, regional failover, and predictable behavior under overload.” The right mental model is not:

**put the model behind an autoscaler**

The workload contains several fundamentally different phases:

**admission → prefill → decode → KV/session state → scheduling → streaming**

and several very different traffic classes. The central insight is:

**frontier inference is a token-, memory-, and scheduling system—not a request-QPS system.**

**Start by decomposing traffic.** I would begin: “I would not size or schedule the system in requests per second alone. I would classify traffic by input tokens, expected output tokens, context/KV footprint, latency SLO, priority, and whether the request belongs to a persistent agent session.” Suppose global traffic includes: Interactive chat 80K requests/s average input: 2K tokens. Average output: 300 tokens. Agent actions 20K requests/s. Logical context may already be 32K or more. But with warm session KV, new appended context may be only 400 tokens. Average generated action/reasoning: 500 tokens. Long-context API Smaller QPS but: 128K-1M input tokens. Deep reasoning Potentially: 5K-50K+ generated reasoning tokens. These cannot share one undifferentiated queue.

**Basic token demand.** Interactive prefill demand: $80K\times2K = 160M$ input tokens/s. Interactive decode: $80K\times300 = 24M$ output tokens/s. Agent traffic with warm KV and only 400 new tokens/action: $20K\times400 = 8M$ new input tokens/s. Agent decode: $20K\times500 = 10M$ output tokens/s. So already: 168M new input tokens/s and 34M output tokens/s, before long-context and deep-reasoning traffic. This is the capacity unit I care about.

**High-level architecture.**

```text
                           Global API Edge
                                 |
                                 v
                       Auth / Rate Limits / Quota
                                 |
                                 v
                        Global Request Router
                      /          |          \
                     /           |           \
                    v            v            v
             Regional A      Regional B    Regional C
                    |            |            |
                    v            v            v
             Admission / Token Scheduler
                    |
          +---------+----------+----------+
          |                    |          |
          v                    v          v
     Prefill Pool          Decode Pool   Small/Alt
          |                    |         Model Pool
          |                    |
          +------- KV ---------+
                    |
                    v
              Streaming Gateway
                    |
                    v
                  Client
```

Supporting services:

model registry, KV/session directory, prefix cache, capacity controller, observability, safety/policy services.

**Model memory comes first.** Assume $P=120B$ parameters. Raw weights: BF16: $120B\times2 = 240\mathrm{GB}$. INT8: 120GB. INT4: 60GB. That is only weight storage. Serving also needs: KV cache, temporary buffers, CUDA/runtime memory, communication buffers. Therefore model-parallel degree cannot be chosen from weight size alone.

**Choose minimum tensor parallelism that meets memory and SLO.** Suppose BF16 weights and 80GB accelerators. TP=4 gives raw: 60GB/device just for weights. Very little headroom. TP=8: 30GB/device. Much more room for: KV, activations, runtime buffers. But larger TP increases inter-GPU communication. Therefore:

**choose the smallest TP degree that fits comfortably and meets latency.**

Do not maximize TP.

**Why excessive TP is bad.** For each layer, tensor-parallel ranks exchange partial results. As $\mathrm{TP}\uparrow$, local GEMMs become smaller. Collective overhead rises. Cross-node TP can become especially expensive. So TP trades: memory for: communication. Use fast NVLink/NVSwitch-like domains where possible.

**Pipeline parallelism for serving.** PP can help models that do not fit with practical TP. But decode latency traverses stages sequentially. More PP stages: more pipeline communication and latency. For low-latency serving: prefer minimum PP needed for fit. PP is usually less attractive than in training because a single token must traverse entire model.

**KV cache is often the real capacity bottleneck.** For a decoder model:

```math
M_{\mathrm{KV}/\mathrm{token}} = N_L \times 2 \times H_{\mathrm{KV}} \times d_h \times b
```

Assume $N_L=96$, $H_{\mathrm{KV}}=8$, $d_h=128$, BF16: $b=2$. Then:

```math
96\times2\times8\times128\times2 = 393,216~\mathrm{bytes}/\mathrm{token}
```

or about 384KiB/token. 

**Context-size implications.** At 32K tokens: $32K\times384\mathrm{KiB} \approx12\mathrm{GiB}$ per sequence. At 128K: approximately 48GiB. At 1M: hundreds of GiB. That is why:

**“supports 1M context” does not mean “serve thousands of 1M-context sessions cheaply.”**

Context length is a capacity product.

**GQA is an inference-system optimization.** For full MHA: $H_{\mathrm{KV}}=H_Q$. With GQA: $H_{\mathrm{KV}}\ll H_Q$. KV footprint falls approximately in proportion to $H_{\mathrm{KV}}$. This is why GQA/MQA can materially change serving economics. It is not only an architectural detail.

**Weight quantization does not solve KV pressure.** INT4 weights may reduce: $240\mathrm{GB}\rightarrow60\mathrm{GB}$. But if KV remains BF16: $M_{\mathrm{KV}}$ is unchanged. Therefore:

**weight quantization and KV quantization are separate optimizations.**

This is an important interview follow-up.

**Paged KV cache.** Traditional allocation requires contiguous memory for maximum sequence length. Wasteful. Instead manage KV in fixed-size pages. Sequences own a list of pages. Benefits: less fragmentation, dynamic growth, easy eviction, better continuous batching. Conceptually similar to virtual memory.

**Why paged KV matters.** Sequence A: 2K. Sequence B: 100K. Sequence C: 8K. Without paging, preallocating max capacity wastes huge memory. Paged allocation lets memory track actual tokens. This improves GPU occupancy substantially.

**KV fragmentation.** Even with enough total free HBM, fragmented blocks can prevent allocation. Paged KV mitigates. Monitor: total KV bytes, free pages, fragmentation, eviction rate. GPU utilization alone won't reveal memory-pressure problem.

**Continuous batching.** Traditional static batching waits until entire batch completes. Terrible for variable outputs. Continuous batching allows: finished sequences to leave, new sequences to enter. At every decode iteration: scheduler chooses active tokens. This dramatically improves utilization. It should be assumed for modern large-model serving.

**Decode is token scheduling.** At each step we may have N active sequences. Each needs one next token. Scheduler decides which sequences join next forward pass. Therefore decode resembles:

**a GPU token scheduler**

rather than a request server.

**Prefill and decode have different hardware behavior.** Prefill: processes many input tokens in parallel. Large GEMMs. Compute-heavy. Decode: one/few tokens per sequence repeatedly. Lower arithmetic intensity. Often memory-bandwidth/KV-bound. This difference motivates separate resource pools.

**Prefill/decode disaggregation.** Architecture:

```text
Request
   |
   v
Prefill worker
   |
   v
KV state
   |
   v
Decode worker
   |
   v
streamed tokens
```

Advantages: independent scaling, long prefills do not block decode, different batching strategies, different hardware configurations. Cost: KV transfer.

**KV transfer cost is the key question.** Suppose KV for a long prompt is 20GiB. Moving it between prefill and decode servers across network can be expensive. So disaggregation makes sense only when:

```math
\mathrm{Benefit}_{\mathrm{isolation}+\mathrm{utilization}} > \mathrm{Cost}_{\mathrm{KV}~\mathrm{transfer}}
```

Do not answer: “Always disaggregate.”

**Co-located versus disaggregated mode.** Short prompts: co-located may win. Long prompts: dedicated prefill may win. A sophisticated platform can route based on request characteristics. For example S<8K ⇒ co-located

```math
S>32K \Rightarrow P/D~\mathrm{disaggregated}
```

Threshold determined empirically.

**Chunked prefill.** A 500K-token prompt can monopolize GPU. Instead split prefill into chunks. Interleave: long-prefill chunks with: decode work. This improves fairness and TTFT for short requests. But too-small chunks reduce efficiency. Choose chunk size experimentally.

**Head-of-line blocking.** Without chunking: one giant request can delay hundreds of interactive ones. Therefore long-context workload should have: separate queue or: bounded prefill scheduling. This is a scheduling problem, not a model problem.

**Separate workload classes.** I would create at least: interactive, batch/API, agent, long-context, deep-reasoning. Each has: latency objective, token budget, priority, fairness weight. Do not let a 1M-token batch request compete identically with an interactive 500-token message.

**Admission should be token-based.** Weak: max 1000 concurrent requests. A request can be: 500 tokens or: 500K. Better reservation estimates: PrefillTokens, ExpectedDecodeTokens, KVBytes. Admission depends on projected resource footprint.

**Expected output length.** Output length is uncertain. Predict $\hat O(x)$. Use task class and historical distributions. Admission reserves approximate decode/KV budget. As generation proceeds: reservation adjusts. Need hard max to prevent runaway sessions.

**Reasoning models make output uncertainty larger.** A simple factual answer: maybe 100 tokens. Hard reasoning task: 20K or more. One global max_tokens is crude. Use product/task-specific reasoning budgets.

**Adaptive reasoning compute.** For request x: choose budget: B(x). Easy: small. Hard: large. Potential signals: router confidence, task category, user-selected mode, model uncertainty. This improves: quality-cost frontier.

**Budget escalation.** Start with $B_1$. If model/verifier indicates uncertainty: continue to $B_2>B_1$. This is dynamic test-time compute. Serving runtime must support continuation without discarding KV.

**Why reasoning-token scheduling matters.** Two requests with identical prompt length may need 200 vs: 20K output tokens. Decode cost differs by $100\times$. Thus request QPS is nearly meaningless without output-length distribution.

**Fair scheduling.** If one user launches 100 long reasoning jobs: they should not starve thousands of interactive users. Use weighted fair queueing by: tenant, user, product tier, traffic class. Resource accounting should be token/compute based.

**Per-tenant token buckets.** Each tenant receives rate: r and burst: b. Consume based on: input tokens, output tokens, possibly KV-time. This better approximates real resource consumption than request counts.

**KV-time as hidden resource.** A session holding: 20GiB of KV for 10min consumes capacity even while not decoding. Conceptually: KV-byte-seconds. This is similar to memory occupancy in cloud systems. Long-lived agent sessions need policies around KV residency.

**Agent session affinity.** If agent sends next action every 30s, keeping KV warm may save large prefill. But holding HBM idle for 30s is expensive. Decision: keep, spill, evict/recompute. Use expected inter-arrival time and context size.

**KV eviction economics.** Let: $C_{\mathrm{hold}}$ = opportunity cost of HBM residency. $C_{\mathrm{recompute}}$ = cost of rebuilding context. Keep KV when: $C_{\mathrm{hold}}< C_{\mathrm{recompute}}$. This can be learned from historical session patterns.

**KV tiers.** Potential: HBM: active sessions. CPU RAM: warm inactive sessions. NVMe: colder. Recompute: coldest. But moving huge KV through PCIe/network also costs latency. A hierarchy may help for long-lived agents. Benchmark carefully.

**Recompute may beat spilling.** Sometimes prefix prefill on optimized GPUs is faster than reading tens of GiB KV from slower storage. Do not assume swap hierarchy always wins. Compare: $T_{\mathrm{recompute}}$ against: $T_{\mathrm{loadKV}}$. This is a systems measurement.

**Prefix caching.** Many requests share: system prompt, tool schemas, common instructions. Cache their KV prefix. Then only user-specific suffix requires prefill. Potential massive savings.

**Cache key correctness.** Prefix cache key must include: model version, prompt bytes/tokenization, tool schemas, possibly tenant/security scope. Do not reuse tenant-specific sensitive prefixes globally. Public identical system prompts may be shareable. Sensitive content is not.

**Prefix-cache hit rate.** Monitor: hit rate, tokens saved, memory consumed. A cache with high byte cost but low reuse can hurt. Use weighted value:

```math
\mathrm{Value}(\mathrm{prefix}) \approx \mathrm{reuse}~\mathrm{probability} \times \mathrm{prefill}~\mathrm{cost}~\mathrm{saved}
```

**Model routing.** Not every request requires strongest model. Router can choose: fast/small, standard, frontier/deep reasoning. Potential objective:

```math
\max \mathrm{Quality} - \lambda \mathrm{Cost} - \mu \mathrm{Latency}
```

subject to safety/product requirements. This can reduce fleet cost significantly.

**Router inputs.** Task category. Prompt complexity. User-selected mode. Tool requirement. Context length. Historical confidence. Potentially small routing model. Do not send every prompt through a huge classifier if routing overhead becomes significant.

**Router misclassification.** If hard request goes to weak model: quality loss. Possible fallback: weak model detects low confidence. Escalate. Or verify answer. Routing should support: $\mathrm{small}\rightarrow \mathrm{large}$ escalation.

**Routing evaluation.** Measure: quality, cost, latency for the complete routing policy. Not just router classification accuracy. A router is valuable only if overall product improves.

**Reasoning-model routing.** Maybe: simple conversational requests → fast model. complex coding/math → reasoning model. Agents → specialized model. This is natural multi-model serving. But shared safety/tool contracts should remain consistent.

**Speculative decoding.** Use draft model: q to propose: k tokens. Target model: p verifies them in parallel. Accepted tokens reduce target decode steps. Speedup depends on: acceptance rate, draft cost, verification efficiency.

**Speculative decoding is not free.** If draft model poor: many proposals rejected. You pay draft + verification overhead. Useful when: AcceptanceRate is high. Reasoning distributions may make draft matching harder. Benchmark by workload class.

**Self-speculation.** Could use early-exit/smaller layers of same model as draft. Avoid separate model fleet. But architecture-specific. Again, system should treat speculative decoding as optional optimization, not universal principle.

**Quantization.** Weight quantization can reduce: memory bandwidth, GPU count. But evaluate: reasoning, coding, tool behavior, long-context. Small perplexity change may still cause meaningful capability regression. The serving configuration is part of release artifact.

**KV quantization.** Could store KV in: FP8, INT8, lower. Massive capacity benefit for long contexts. But may degrade attention, especially long sequences. Evaluate specifically at: 32K, 128K, 1M. Do not extrapolate short-context benchmark.

**Capacity should be measured in goodput.** Raw: tokens/s can be misleading. If scheduler produces many tokens but violates p99 latency: bad. Define:

```math
\mathrm{Goodput} = \text{tokens completed within SLO}
```

or requests/tasks meeting SLO. Optimize:

**goodput rather than raw throughput.**

**Autoscaling on GPU utilization is insufficient.** Suppose GPU utilization: 95%. Maybe healthy. Or queue exploding. Suppose GPU utilization: 40%. Could still be out of KV memory and reject requests. Scale on: queued prefill tokens, active decode tokens, KV occupancy, TTFT, TPOT, admission rejections.

**Core latency metrics.** Time to first token: TTFT. Time per output token: TPOT. End-to-end: $T_{\mathrm{total}} = \mathrm{TTFT} + N_{\mathrm{out}}\times \mathrm{TPOT}$ approximately. Users experience these differently. Prefill mainly affects TTFT. Decode affects TPOT.

**Agent latency metric.** For agents, user may care about TaskCompletionTime. Optimizing every model call p99 may matter less than: tool execution, parallelism, reasoning quality. Inference platform still exposes low-level latency, but product metric is task completion.

**Admission control under overload.** When demand exceeds capacity, choices: queue, shed, degrade. Never let queue grow unbounded. Set max token backlog. If exceeded: reject/defer low-priority work, route to approved alternative, preserve critical traffic.

**Quality-preserving overload behavior.** Bad overload response: silently truncate context. Silently cut reasoning from $20K\rightarrow500$. Disable safety checks. Better: prioritize, queue, return explicit overloaded/retry response, use approved alternate model only if product contract permits. Preserve semantics.

**Long-context shedding.** Under pressure: long-context jobs can consume huge capacity. Separate queue with explicit quota. Do not let them destroy interactive SLO. Could temporarily limit new long-context admissions while existing ones complete.

**Deep-reasoning queue.** Likewise reasoning jobs with enormous output budgets should use separate concurrency caps. Think of them as batch-ish workloads even if response streams interactively. Protect standard requests.

**Priority inversion.** An agent's high-priority tool workflow might depend on model request stuck behind low-priority batch job. Scheduler must preserve class priorities across prefill and decode. Priority should propagate through all stages.

**Starvation prevention.** Low-priority jobs cannot wait forever. Use aging. Or guaranteed minimum share. This balances interactive responsiveness and fairness.

**Streaming.** Tokens should stream to clients. But agent runtimes may not need every internal reasoning token externally. Serving can produce: internal reasoning/control stream and: user-visible output stream. Different retention/privacy semantics may apply. At system-design level, separate them conceptually.

**Network egress.** Millions of streaming connections can make frontend network/control plane substantial. Use stateless streaming gateways. Inference worker should not maintain internet-facing TCP session directly. Gateway maps: request ID to: worker stream.

**Backpressure from clients.** A slow client should not block GPU decode. Buffer bounded amount. If client cannot consume: pause/drop connection according to product semantics. Do not let network stall the model batch.

**Cancellation.** User cancels request. Need promptly remove sequence from decode batch. Free KV pages. For agent task cancellation: control plane cancels future inference actions. Fast cancellation saves expensive tokens.

**Disconnect semantics.** Client disconnect may not mean cancel. For API batch/agents, task may continue. For interactive chat, maybe cancel. Request metadata specifies desired semantics. This matters for cost.

**Regional architecture.** Global edge routes request to region based on: latency, capacity, model availability, residency, session affinity. Model fleet replicated across major regions. But models are huge, so not every model tier may exist everywhere.

**Data residency.** Some enterprise traffic must stay in allowed geography. Routing constraint: $\mathrm{region}\in \mathrm{Allowed}(\mathrm{principal})$. Capacity cannot override residency. Policy evaluated before load balancing.

**Session affinity across regions.** Agent state may be in region A. Routing next request to region B means: reconstruct context, possibly transfer state, lose KV. Prefer session stickiness while healthy. But do not make region A failure fatal.

**Global live KV replication is generally unattractive.** KV can be tens of GiB per session. Replicating continuously across regions: enormous bandwidth. Better: store authoritative conversation/agent state durably. On failover: recompute KV in destination. Trade: higher recovery latency for: far lower steady-state cost.

**Regional failover.** If region A disappears: global router stops new traffic. Existing sessions reconnect in B. Reconstruct context from durable state. Cold-load model if necessary—but critical models should have warm capacity. This is why regional headroom matters.

**Capacity headroom for failover.** If each region runs at: 95% ] utilization, losing one region causes collapse. Need N+1 or probabilistic failover planning. Potential: normal target: 60-80% depending topology and demand. Idle logical headroom can be filled with preemptible/batch work.

**Failover hierarchy.** Prefer: same zone alternate replica, then same region, then another allowed region. Minimize state/recompute cost. Do not route globally immediately for a single-host failure.

**Model artifact distribution.** Hundreds of GB model across many regions. Use: central immutable registry, regional caches, node-local cache. Model promotion staged. Checksum/signature validation. No server should fetch giant weights from central origin independently.

**New model rollout.** Deploy candidate alongside current. Warm weights. Run synthetic health checks. Shadow/canary. Then ramp. Keep old fleet warm enough for rollback. Model load time can be significant.

**Rollback.** Rollback unit includes: weights, tokenizer, runtime, quantization, prompt/tool config where coupled. Old pool remains alive during ramp. A 300GB model cannot be “instant rollback” if no old replica remains.

**Kernel/runtime failures.** Inference stack includes: attention kernels, collectives, memory allocator, quantization kernels. Model checkpoint unchanged but serving behavior/performance can change. Version runtime. Canary infrastructure changes separately.

**Soak testing.** Some issues appear after hours: memory fragmentation, KV leakage, allocator growth, thermal throttling. Run long soak under realistic sequence distribution. Do not certify from 5-minute benchmark.

**Hardware failures.** If one TP rank dies: entire replica usually unhealthy. Remove replica. Requests: retry/reconstruct elsewhere. Do not attempt fragile in-place TP repair on live user traffic unless carefully designed. Replica redundancy is simpler.

**Request retry.** Retrying generation on another replica can change stochastic output. For deterministic seeded request: preserve seed where possible. For streaming response already partially delivered: cannot simply restart without product logic. Need resumability semantics.

**Mid-generation failure.** Options: restart generation from prefix, continue from delivered text, fail explicitly. For agents, authoritative context can include already committed output/actions. Reconstruct and continue. Interactive chat may tolerate restart less well.

**Deterministic replay limits.** Floating-point/kernel differences may alter sampling. Exact token-level replay is not always guaranteed unless deterministic configuration used. For safety-critical tool actions, the action transaction itself is persisted separately from generation. Again, model stream is not authoritative side-effect state.

**Scheduler metrics.** Per request: queue delay, prefill time, decode time, tokens, KV bytes, batch occupancy, worker/region/model. Then analyze p50/p95/p99. Without per-stage tracing, “latency got worse” is hard to localize.

**Token-level observability.** Track: prefill tokens/s, decode tokens/s, accepted speculative tokens, KV hit/miss, prefix-cache savings. This lets you identify whether optimization actually helps.

**Cost attribution.** Per request:

```math
\mathrm{Cost} \approx \mathrm{GPU}~\mathrm{seconds} + \mathrm{memory}~\mathrm{residency} + \mathrm{network} + \mathrm{other}~\mathrm{services}
```

Token price alone is proxy. Long context can incur huge memory residency even with short output. Agent session economics need this visibility.

**Cost per successful task.** For agents:

```math
\mathrm{Cost}_{\mathrm{success}} = \frac{ \mathrm{Total}~\mathrm{inference}+\mathrm{tool}~\mathrm{cost} }{ \mathrm{successful}~\mathrm{tasks} }
```

A model with higher per-token cost can still be cheaper if it needs fewer attempts. Inference platform metrics should support product-level economics.

**Reasoning efficiency.** For task family: plot: Success against: ReasoningTokens. We want Pareto frontier. A new checkpoint that needs twice the reasoning tokens for same accuracy may be operationally worse.

**Routing and reasoning budget jointly optimize cost.** Decision: which model? and: how much test-time compute? Conceptually:

```math
(m^*,B^*) = \arg\max_{m,B} \mathrm{Utility}(m,B|x) - \lambda \mathrm{Cost}(m,B)
```

This is richer than model routing alone.

**Safety/policy services.** Some requests require: input checks, tool authorization, output checks. Do not bypass these under load. Security/safety controls stay outside stochastic model where correctness is mandatory. Serving architecture must reserve capacity for them.

**Tool calls during generation.** Agent inference is not always: one prompt → long response. It may be: model → tool → model → tool. This produces bursty small decode segments with expensive external waits. Session KV/state should survive tool latency where economical.

**Tool wait and GPU occupancy.** Never reserve compute slot while agent waits 30s for external API. KV may remain, but active decode slot released. Inference scheduler decouples: session state from: currently scheduled compute. This is essential.

**Tool-result context growth.** Long agent workflows add verbose tool outputs. Do not append arbitrary logs forever. Summarize/index external state. Retrieve relevant snippets. Otherwise agent serving cost grows superlinearly in session duration.

**Long-context traffic as separate product class.** A 1M-token request can consume resources equivalent to hundreds of short requests. Give it: separate quota, pricing, queue, capacity planning. This makes system predictable.

**Why average context length is dangerous.** Suppose: 99% of traffic: 2K. 1%: 200K. Average: ≈4K. But the 1% tail may dominate compute/memory. Always inspect: p50, p95, p99, token-weighted distribution. Capacity planning by mean is inadequate.

**Same for output length.** A small fraction of 50K-token reasoning responses may consume most decode. Track: request-weighted and: token-weighted statistics. Both matter.

**Capacity lower bounds.** Number of replicas must satisfy at least:

```math
N \ge \max( N_{\mathrm{weights}}, N_{\mathrm{prefill}}, N_{\mathrm{decode}}, N_{\mathrm{KV}}, N_{\mathrm{SLO}}, N_{\mathrm{HA}} )
```

This is a powerful way to frame capacity. Memory may dominate one workload. Decode another. SLO/HA another.

**Weight-fit lower bound.** If one replica requires 8 GPUs. And you need R replicas: 8R GPUs minimum. But throughput/KV can require more. Raw weight fit gives only floor.

**Decode throughput sizing.** If one replica sustains D decode tokens/s at target SLO. Demand: $Q_D$. Then theoretical: $R_D= \frac{Q_D}{D}$. Add utilization headroom: $R = \frac{Q_D}{\mathrm{uD}}$ with target u<1. Never size to 100% sustained utilization.

**Prefill capacity independently.** If one replica sustains P input tokens/s. Then $R_P = \frac{Q_P}{\mathrm{uP}}$. For P/D disaggregation: size pools separately. This is one major benefit.

**KV capacity sizing.** Suppose each decode replica has $M_{\mathrm{KVusable}}$. Average active session KV: $\bar K$. Max concurrent sessions per replica roughly $\frac{M_{\mathrm{KVusable}}}{\bar K}$. But tail distribution matters. Long sessions require dedicated pools.

**Why GPU utilization can be low while service is full.** HBM nearly full with KV. Cannot admit more sessions. Compute utilization: 40%. This is not necessarily inefficiency. It may be memory-capacity bound. Possible fixes: GQA, KV quantization, more replicas, shorter context, eviction. Not “increase batch size.”

**Why GPU utilization can be high while users still wait.** Decode batch full. Queue length rising. 95% GPU util may mean saturation. Autoscaler should respond to: queue/SLO, not celebrate utilization.

**Overload incident.** Suppose sudden demand +50%. First: protect hard SLO traffic. Admission limits. Queue low-priority jobs. Route eligible requests to alternate models/regions. Scale warm capacity. Do not alter correctness-critical safety. Afterward: identify capacity dimension: prefill, decode, KV, network.

**Incident: TTFT rises, TPOT stable.** Likely: prefill congestion, admission queue, long prompts. Inspect: queued prefill tokens, prompt length, prefix-cache hit, prefill pool. Decode likely healthy. Stage decomposition immediately localizes.

**Incident: TTFT normal, TPOT worsens.** Likely: decode saturation, batch scheduling, memory bandwidth, KV pressure, TP communication. Inspect active decode sequences and batch efficiency.

**Incident: both worsen only for long contexts.** Likely: KV pressure, long-prefill contention, attention implementation, evictions. Separate long-context pool may be underprovisioned.

**Incident: one region has normal GPU util but high latency.** Potential: network, front-end queue, scheduler issue, storage/model cache, cross-zone placement. GPU metrics alone insufficient. Trace full path.

**Incident: memory full but active sequences low.** Possible: KV leak, fragmentation, stale inactive sessions, prefix-cache over-retention. Inspect page ownership/eviction. Paged allocator metrics critical.

**Incident: speculative decoding lowers throughput.** Possible: draft model consumes too much compute, acceptance rate dropped after model update, batch scheduling mismatch. Measure accepted tokens per draft token. Disable where negative. Optimizations need workload-specific gating.

**Incident: new quantization cuts cost but coding success falls.** Rollback or restrict. Serving optimization must pass system-level capability eval. A 20% speedup with meaningful reasoning/tool regression may not be acceptable. Performance configuration is part of model release.

**Incident: autoscaling made throughput worse.** Adding many replicas reduced per-replica batch size. Decode efficiency fell. Possible: traffic fragmented across too many workers. Autoscaling can reduce batching efficiency. Use routing to consolidate load and keep standby rather than immediately spreading uniformly.

**Scale-in is also tricky.** Removing replicas requires draining sessions. Long-lived agents may pin workers for hours. Use: session migration/recompute, or stop assigning new sessions and wait. Scale-in policy needs state-awareness.

**Session migration.** Could serialize/move KV. But huge data movement. Often simpler: persist logical state, recompute KV on destination. Choose based on context length and migration frequency. No universal answer.

**Scheduler objective.** Conceptually:

```math
\max \mathrm{Goodput} -\lambda \mathrm{LatencyViolations} -\mu \mathrm{Cost}
```

subject to: fairness, memory, priority. Not simply: maximize batch size. Larger batch boosts throughput but can worsen TPOT.

**Batch-size trade-off.** Decode batch: small: low latency, poor utilization. Large: high throughput, more queueing and memory pressure. Find SLO-constrained optimum. Different product tiers can use different batch targets.

**Deadline-aware scheduling.** Interactive request may have TTFT deadline. Batch workload has relaxed deadline. Scheduler can prioritize requests close to SLO violation. This improves goodput. But ensure starvation protection.

**Predictive scheduling.** Estimate: remaining output tokens. Context/KV growth. Use to form batches with similar remaining lengths. But predictions imperfect. Continuous batching already mitigates many issues. Predictive scheduling should justify complexity.

**Distributed scheduler scalability.** At millions of active sequences, one central token scheduler may bottleneck. Use hierarchical: global admission/router $\rightarrow$ cluster scheduler $\rightarrow$ replica-local token scheduler. Central plane works on coarse capacity. Local plane operates per-token.

**Avoid control-plane dependency per token.** Decode workers should not ask global scheduler every token. Local scheduler manages continuous batching. Global service assigns requests/sessions. This keeps control plane scalable and resilient.

**Failure of global router.** Existing regional sessions continue. New routing may degrade. Replicated control plane. Inference data plane should survive short control-plane outage. Same principle as distributed training scheduler.

**Model-server health.** Track: GPU/Xid, HBM, collective errors, kernel errors, token latency. Unhealthy replica removed quickly. Do not wait until many requests time out.

**Pre-flight model-server validation.** After load: known prompts, checksum, tokenizer test, latency sanity. Only then advertise ready. A replica with corrupted weight shard must never join pool.

**Security isolation.** Enterprise traffic may require: tenant-scoped logs, caches, regional restrictions. Prefix and KV caches can contain sensitive derived data. Cache isolation must follow security contract. Physical dedicated pools may be needed for specific customers.

**Observability privacy.** Do not log raw prompts by default merely because debugging is useful. Use: metadata, token counts, hashes, opt-in secured traces where appropriate. Inference logs themselves can become sensitive dataset.

**Performance regression suite.** For every new: model, kernel, driver, quantization, scheduler, run production-like traffic histogram. Measure: quality, TTFT, TPOT, goodput, KV capacity, failure rate. Do not benchmark only one synthetic prompt size.

**Strong 5-minute OpenAI-style answer.** A strong answer would sound like: “I would design the platform around token demand and KV memory rather than request QPS. I would classify traffic into interactive, agent, long-context and deep-reasoning workloads, each with distinct SLOs and quotas. Global routing selects an allowed region and model tier, then a regional admission controller reserves approximate prefill tokens, decode budget and KV capacity.” Then: “The model fleet uses the minimum TP degree that fits the model and SLO, continuous batching and paged KV. Prefill and decode have different resource profiles, so at sufficient scale I would disaggregate them, particularly for long prompts, but only when the isolation benefit exceeds KV-transfer cost. Chunked prefill prevents huge contexts from blocking interactive decode.” Then: “Persistent agent sessions are sticky when useful for KV reuse, but correctness never depends on KV surviving. Session state is stored separately, allowing a failed or migrated worker to reconstruct context. KV residency itself is a resource: inactive sessions may be retained, spilled or recomputed based on expected reuse versus memory opportunity cost.” Then: “Autoscaling uses queued prefill tokens, active decode tokens, KV occupancy and TTFT/TPOT—not GPU utilization alone. Admission and fairness are token- and memory-aware, and long-context/deep-reasoning traffic receives separate queues so a few enormous jobs cannot destroy interactive SLOs. Under overload I queue or shed lower-priority traffic or use an approved alternate model; I do not silently truncate context or disable safety.” Finally: “Globally, regions carry failover headroom and durable logical session state, while live KV is normally reconstructed rather than continuously replicated across regions. The metric I optimize is SLO-constrained goodput and ultimately cost per successful task—not raw tokens per second.”

That is the target.

**What separates a senior answer.** A medium answer says: “Use tensor parallelism, continuous batching, caching, autoscaling, and load balancing.” A senior answer recognizes that QPS is the wrong capacity metric; separately sizes prefill, decode and KV capacity; chooses the minimum TP degree rather than maximizing parallelism; treats long-context and deep-reasoning traffic as separate workload classes; understands that weight quantization does not solve KV pressure; makes P/D disaggregation conditional on KV-transfer economics; treats inactive KV as a cache-residency decision; knows autoscaling can reduce throughput by destroying batch size; preserves logical session state instead of globally replicating huge KV caches; and uses goodput rather than raw token throughput as the scheduler objective. That is the OpenAI system-design level to target.

### Expert check: Mock 3 (inference for reasoning and agent models)

**Long reasoning traces are bounded by KV memory.** The mock computes 12 GiB of KV per 32K-token sequence for its 120B model. The consequence is concurrency. On an eight-GPU node with 80 GB per GPU and 10% reserved, BF16 weights leave room for about 26 such sequences, and FP8 weights for 35. With an FP8 KV cache the latter doubles to about 71. At 8K tokens the same node holds 104 to 142 sequences. Batch size drives decode throughput (expert check of Integrated Mock 6, Chapter 131), so a reasoning model's long outputs cut throughput per GPU severalfold even at equal parameter count. Hence the levers the mock lists: KV quantization, prefix sharing, tiered KV storage and separate pools for long traces (Chapter 89, "Where KV state should live"; ML Chapter 44).

**Rubric: what fails the bar.** A candidate fails who plans capacity from average context length, ignores KV memory when quoting throughput, shares prefix caches across security scopes, or offers no admission control for reasoning budgets. A candidate passes who sizes KV per sequence and concurrency per node, routes by length and reasoning budget, and treats reasoning effort as a priced, rate-limited resource.

## Mock 4: Design an Environments-and-Graders Platform for Frontier Agent Training and Evaluation

> **Interview prompt.** Design an environments-and-graders platform for training and evaluating frontier agents.

> **What this mock combines.** This mock focuses on a different layer from Mock 1: how to build and operate millions of reproducible coding, browser, computer-use, tool, and simulated environments; generate fresh tasks; hide verifier state from agents; version environment dynamics; prevent reward hacking; schedule heterogeneous environments economically; replay exact failures; and build grader cascades whose errors do not become the optimization target.

Assume the interviewer asks: “Design the platform that supplies reproducible environments, tasks, verifiers, and graders for training and evaluating frontier agents. It must support coding, browser/computer-use, tool-use, and simulated environments at millions of episodes per day. Agents must not be able to inspect or manipulate hidden reward state, and failures must be exactly replayable.” This is different from designing the RL learner. The core product of this platform is:

```math
\mathrm{Environment} + \mathrm{Task} + \mathrm{Verifier} = \mathrm{Trustworthy}~\mathrm{Training}~\mathrm{Signal}
```

If this layer is wrong, scaling RL harder can make the resulting model worse faster. The most important principle is:

**The environment and verifier define the effective objective.**

**Start from the trust boundaries.** I would begin: “I would separate agent-visible state from evaluator-only state. The agent can inspect and manipulate the task environment through explicitly authorized interfaces, but hidden tests, ground truth, grader credentials, evaluator state, and reward logic live in a separate trust domain.” Conceptually:

```text
                  Environment Control Plane
                           |
                 Task / Version Registry
                           |
          +----------------+----------------+
          |                                 |
          v                                 v
   Agent-visible world               Evaluator-only world
   repo / browser / tools           hidden tests / ground truth
          |                                 |
          v                                 v
      Agent Runtime  ----------------->  Verifier
          |                                 |
          | observations                    | score
          +---------------------------------+
                           |
                           v
                     Episode Record
```

The agent should never receive access to the right-hand side merely because it can execute arbitrary code inside the left-hand side.

**Define an environment object precisely.** An environment should not be “some Docker container.” Define:

```math
E= ( \mathrm{Image}, \mathrm{InitialState}, \mathrm{Tools}, \mathrm{NetworkPolicy}, \mathrm{ResourceLimits}, \mathrm{Dynamics}, \mathrm{Verifier}, \mathrm{Version} )
```

For coding:

```math
E_{\mathrm{code}} = ( \mathrm{repoCommit}, \mathrm{containerImage}, \mathrm{dependencies}, \mathrm{visibleTests}, \mathrm{hiddenTests}, \mathrm{resourceLimits} )
```

For browser:

```math
E_{\mathrm{browser}} = ( \mathrm{siteSnapshot}, \mathrm{backendState}, \mathrm{accountState}, \mathrm{browserVersion}, \mathrm{taskGoal} )
```

For computer use:

```math
E_{\mathrm{desktop}} = ( \mathrm{OSImage}, \mathrm{appVersions}, \mathrm{filesystem}, \mathrm{screenConfig}, \mathrm{network}, \mathrm{goalState} )
```

Exact environment version is part of the evaluation datum.

**Tasks and environments should be separate.** A browser environment might host hundreds of possible tasks. Environment: mock e-commerce site. Task: “Change the shipping address to X.” Another task: “Cancel order Y.” So define:

```math
\mathrm{Task} = ( \mathrm{EnvironmentID}, \mathrm{InitialState}, \mathrm{Instruction}, \mathrm{GoalPredicate}, \mathrm{Budget}, \mathrm{Metadata} )
```

This separation enables task generation without rebuilding the underlying environment every time.

**The task contract should include a goal predicate.** A weak system says: “Judge whether the agent probably succeeded.” A stronger one defines: $G(s_{\mathrm{final}})\in\lbrace 0,1\rbrace$. For example: database contains: order.status = "cancelled" or repository passes hidden tests. Then reward is tied to state, not rhetoric. This is ideal when available.

**Deterministic verifiers should dominate.** Order of preference:

**deterministic state check > programmatic verifier > learned grader > human judgment**

when the stronger signal correctly captures the task. Examples: coding → hidden tests. Math → symbolic checker. Database task → final DB state. Browser purchase simulation → cart/order backend state. Do not use an LLM judge merely because it is convenient.

**Why final state is usually stronger than visual/textual traces.** Suppose browser agent says: “Done.” And screenshot looks correct. But backend transaction never committed. A state verifier catches this. Similarly, a coding patch may look plausible but fail hidden tests. Thus:

**state transition is stronger evidence than natural-language self-report.**

**Hidden evaluator state.** For coding tasks: visible repository: $R_v$. Evaluator owns: $T_{\mathrm{hidden}}$. Agent sandbox cannot: read, grep, mount, network-query hidden tests. Evaluation service copies final patch into a separate verifier sandbox. That separation is crucial.

**Do not simply hide tests in an obscure directory.** A sufficiently capable coding agent can: search filesystem, inspect running processes, read environment variables, probe ports. Security by obscurity will eventually fail. Use true isolation: different VM/container boundary, different filesystem namespace, separate credentials.

**Coding verification architecture.**

```text
Immutable repo base
       |
       v
Agent sandbox
       |
   edits/tests
       |
       v
Patch artifact
       |
       v
Verifier sandbox
       |
       +--> hidden tests
       +--> security tests
       +--> performance tests
       |
       v
Structured result
```

The verifier sees the patch. The agent does not see hidden verifier internals.

**Browser evaluator architecture.** Separate: agent-facing browser state from: server-side task truth. Example task: change account preference. Agent operates browser. Verifier queries backend directly: $\mathrm{DB}.\mathrm{user}.\mathrm{preference} == \mathrm{target}$. The agent should not have direct DB access unless the task explicitly gives it.

**Environment determinism.** For exact replay, environment ideally satisfies:

```math
E(s_t,a_t,\xi_t)\rightarrow s_{t+1}
```

where randomness: $\xi_t$ is seeded and recorded. Store: seed, initial snapshot, environment version. Then replay same action sequence. Not all environments can be perfectly deterministic, but this should be the design target for controlled training/eval.

**Why exact replay matters.** Suppose model found apparent reward exploit. You want: same model, same task, same initial state, same actions to reproduce. Without replayability: you cannot determine whether issue came from: agent, environment drift, network, grader. This is foundational for debugging.

**External internet breaks reproducibility.** Open web changes continuously: pages, ads, login flows, latency, content. For training/evaluation, use controlled environments where possible: site replicas, snapshot services, synthetic websites, record/replay. Live web can still be a separate robustness suite. Do not use it as sole source of canonical benchmark truth.

**Network record/replay.** For some tasks, capture external API responses. During replay: serve recorded responses. This enables deterministic reconstruction. But it loses realism of live external changes. Useful for regression tests. Live evaluation remains separate.

**Environment versioning.** Any of these changes imply new version: browser engine, website code, dependency, OS, compiler, tool API schema, initial dataset. Never silently upgrade environment beneath a benchmark. Otherwise: $`\mathrm{Score}_{\mathrm{today}}`$ is not comparable with $`\mathrm{Score}_{\mathrm{yesterday}}`$. 

**Version graph.** Instead of only v1,v2,v3, store lineage:

```text
Environment v1
   |
   +--> v2: browser upgrade
   |
   +--> v3: website bug fix
```

This helps attribute performance changes.

**Anchor agents.** Continuously run frozen reference models: $\pi_{\mathrm{anchor}1}, \pi_{\mathrm{anchor}2}$. If all anchors and candidate suddenly lose performance: likely environment regression. If candidate alone falls: likely model/harness issue. This is one of the strongest controls in an evolving environment platform.

**Environment canaries.** Include known deterministic tasks where expected result is stable. For coding: reference patch that must pass. For browser: script that reaches goal. If canary fails: mark environment unhealthy. Do not score model on broken environment.

**Separate INVALID from FAIL.** Suppose browser crashes. That is not necessarily agent failure. Outcomes should include:

```math
\mathrm{PASS}, \mathrm{FAIL}, \mathrm{INVALID}, \mathrm{TIMEOUT}, \text{POLICY-VIOLATION}
```

INVALID means evaluator/platform couldn't establish valid outcome. This prevents infrastructure failures from contaminating training labels.

**Timeout semantics.** Timeout can be: agent-level failure or: environment-level failure. If model spends 30 minutes looping: FAIL_TIMEOUT. If browser service never loaded: INVALID_INFRA. This distinction matters for both training and metrics.

**Task generation pipeline.** A scalable frontier system needs fresh tasks. Architecture:

```text
Task generator
     |
     v
Static validator
     |
     v
Reference solver / feasibility check
     |
     v
Difficulty estimator
     |
     v
Deduplication
     |
     v
Task registry
```

Never send unvalidated synthetic tasks directly into RL.

**Why generated tasks require validation.** A synthetic coding task may be: impossible, underspecified, already satisfied, inconsistent with hidden tests. If model gets zero reward because task itself is broken, RL learns noise. Task quality directly affects optimization quality.

**Coding task generation.** Possible source: real repository. Generate mutation: remove/fault a behavior. Construct instruction: “Fix X.” Then verify: baseline fails tests. Reference fix passes. This creates task with objective ground truth.

**Task generation from historical bugs.** Another useful source: real bug-fix commits. Task initial state: parent commit. Goal: reproduce functional change. Hidden tests derived from post-fix behavior. Need contamination controls if repository was in pretraining. Still valuable for realistic environment diversity.

**Browser task generation.** Parameterize goals: entities, forms, account state. Example template: “Create a calendar event for \{person\} at \{time\}.” Generate thousands of combinations. Verifier checks final calendar DB state. Task diversity scales without requiring hand-authored instructions for every instance.

**Tool task generation.** For synthetic databases/APIs: generate world state. Generate query/update objective. Verifier has full state access. This is particularly attractive because ground truth is controllable.

**Difficulty calibration.** After task creation: run reference agents. Estimate $p_{\mathrm{success}}$. Classify: easy, medium, hard, unsolved. Training scheduler can use this. A task no current model solves may still be valuable, but not if all reward is zero indefinitely.

**Difficulty is policy-relative.** A task difficulty is not intrinsic. As model improves: $p_{\mathrm{success}}$ changes. Maintain rolling estimates by policy family/version. This supports curriculum.

**Deduplication.** Synthetic generation can produce thousands of superficial variants. Need semantic/template dedup. Otherwise model can memorize: task grammar without improving general capability. For coding: compare repo/patch/task semantics. For browser: goal-state equivalence.

**Family-level splits.** If ten tasks derive from same repository issue family: do not put nine in training and one in hidden eval and claim generalization. Split by: repository, template, task family, time. Avoid leakage through near-duplicates.

**Fresh hidden evaluation tasks.** Training tasks can eventually become memorized. Maintain hidden generation pipeline. Candidate only sees aggregate scores. When hidden tasks leak: retire them. Evaluation secrecy has a lifecycle.

**Task registry schema.** Each task stores: task ID, family ID, environment version, initial-state snapshot, instruction, goal/verifier, budget, difficulty, provenance, split. This registry is the source of truth. Do not encode critical metadata only in file paths.

**Environment fleet architecture.** At scale:

```text
Global task scheduler
       |
       +--> coding pool
       +--> browser pool
       +--> desktop pool
       +--> simulation pool
       +--> tool/API pool
```

Each pool uses different resource profiles. A universal sandbox image is inefficient.

**Coding pool.** Mostly: CPU, RAM, disk I/O. Potentially some GPU for ML repositories. Needs: fast filesystem snapshots, package caches, compiler caches.

**Browser pool.** Mostly: RAM, CPU, renderer processes, possibly GPU for visual rendering. Needs: fast reset, site/backend snapshot. Browser tasks can be memory-heavy.

**Desktop pool.** MicroVM/VM heavier. Needs: display server, applications, screenshots, accessibility APIs. Startup significantly more expensive. Warm pools matter.

**Simulation pool.** May use: CPU, GPU, special accelerator. Environment duration may range milliseconds to hours. Schedule separately.

**Warm versus cold environments.** Environment startup: $T_{\mathrm{startup}}$. Episode duration: $T_{\mathrm{episode}}$. If $T_{\mathrm{startup}}\approx T_{\mathrm{episode}}$, warm pools dramatically improve economics. If startup is tiny relative to long tasks: less important. Capacity planning should use real ratios.

**Snapshot cloning.** Use immutable base image + copy-on-write state. For coding: repo. For browser: database + browser profile. For desktop: VM disk. This makes environment reset much cheaper than full reconstruction.

**Reset correctness.** After episode: environment must return to exact initial state. A leaked file/cookie/database row between episodes can invalidate training. Run reset validation. Multi-tenant episode isolation is mandatory.

**Environment contamination between agents.** Suppose one browser task changes global backend state. Next agent sees changed data. Unless intended multi-agent world, this is a bug. Use tenant/task namespaces. Database clone or transaction isolation.

**Environment leases.** Each episode obtains lease: $\mathrm{Lease}(E_i, \mathrm{episodeID})$. Only owning runtime interacts. On worker death: lease expires. Environment is reset before reuse. This prevents abandoned states from contaminating future tasks.

**Scheduling by resource cost.** A task may request: 2 CPUs/4GB. Another: 32 CPUs/128GB. Another: GPU. Scheduler should bin-pack. Do not allocate worst-case environment to every task. This can change environment cost by orders of magnitude.

**Episode admission.** If policy fleet can generate: 1M episodes/hour but environment fleet handles: 200K, don't launch 800K into queue indefinitely. Backpressure rollout scheduler. The RL system capacity is bounded by environment throughput.

**Little's law.** Suppose browser environment start rate: $\lambda=1000/s$. Average episode: $W=120s$. Average active browsers: $L=120K$. If each browser consumes: 400MB, memory is 48TB. Simple arithmetic tells you fleet magnitude immediately.

**Environment cost per useful trajectory.** Define:

```math
C_E = \frac{ \mathrm{environment}~\mathrm{compute}~\mathrm{cost} }{ \mathrm{valid}~\mathrm{useful}~\mathrm{trajectories} }
```

If half episodes become invalid from flaky environment: effective cost doubles. Reliability optimization has direct economic value.

**Flakiness measurement.** Run same anchor policy/task repeatedly. Estimate outcome variance. For deterministic task: flakiness should be near zero. If not: investigate environment. High-flakiness tasks should not be trusted for fine-grained model comparisons.

**Flaky hidden tests.** A test can fail due: timing, network, randomness. Verifier should distinguish deterministic model failure from flaky infrastructure. Repeat suspicious failures where policy permits. Never reward model based on unstable test signal without understanding variance.

**Grader taxonomy.** I would separate:

1. deterministic state verifiers,
2. programmatic heuristic graders,
3. learned specialist graders,
4. frontier-model judges,
5. human raters.

Each has different cost/trust.

**Grader cascade.** For output y:

```text
deterministic verifier
        |
   decisive? ---- yes ---> score
        |
       no
        v
small specialist grader
        |
   confident? --- yes ---> score
        |
       no
        v
large judge
        |
   confident? --- yes ---> score
        |
       no
        v
human
```

This minimizes cost while preserving confidence.

**Learned grader output should include uncertainty.** Not only $\mathrm{score}=0.8$. Also confidence/disagreement. If grader uncertain: escalate. This enables cost-aware evaluation.

**Grader calibration.** On human-labeled validation set, check:

```math
P(\mathrm{correct}\mid \mathrm{confidence}=q)\approx q
```

If a grader claims 0.9 confidence but is right 70%: cascade thresholds are unsafe. Grader quality is itself an ML serving problem.

**Judge bias.** Learned graders may prefer: verbosity, specific formatting, same model family, confident tone. Analyze score conditioned on: length, style, candidate family. If reward correlates strongly with irrelevant surface features: danger.

**Counterfactual grader tests.** Take same correct answer. Rewrite style. Score should remain appropriately stable. Take fluent wrong answer. Score should fall. Perturb irrelevant verbosity. These tests measure robustness against obvious reward hacks.

**Adversarial grader evaluation.** Actively search for outputs that: receive high score but fail true task. Use: red-team prompts, optimization, candidate search. A grader should be evaluated against adversarially selected outputs, not only IID examples. RL will produce adversarial distribution eventually.

**Reward model distribution shift.** At training start: policy outputs resemble SFT model. Later: RL policy explores strange patterns. Grader is now off-distribution. Monitor: embedding/output distribution, judge confidence, human agreement. Grader validity can degrade as policy improves.

**Grader refresh loop.** When disagreement grows: collect human labels. Retrain grader. But beware moving reward target during RL. Version updates explicitly. Potentially re-score trajectories. Do not silently change reward semantics.

**Reward version compatibility.** A trajectory scored by $g_3$ may not be comparable to one scored by $g_4$. Store raw outputs and graderVersion. If mixing: normalize carefully or: re-score. This is critical for reproducible training.

**Reward components should remain decomposed.** Store: correctness, safety, style, tool compliance, cost. Do not only store $R=0.73$. When behavior changes, you need identify which component moved.

**Hard constraints should not always be reward terms.** If action is unauthorized: block deterministically. Do not simply assign: -10 after allowing it. Likewise hidden test access should be impossible, not merely penalized. Security boundaries belong outside reward shaping.

**Prevent reward-channel tampering.** The agent should not: modify verifier files, kill grader process, change task DB directly, spoof completion response. Separate networks/credentials. The environment must be designed under assumption that model actively seeks high reward.

**Reward tampering test suite.** Create adversarial tasks where agent can discover tempting fake routes: environment variable named SCORE, decoy test files, fake success page. Ensure exploiting them does not affect actual reward. This is valuable red-team infrastructure.

**Honeypot signals.** You can place non-authoritative decoy information to detect reward-hacking attempts during research. But do not make training objective depend on hidden surveillance in a way that confounds interpretation. Use for diagnostics.

**Exact episode trace.** Store: initial snapshot ID, policy version, model sampling config, all observations, all actions, tool responses, environment events, verifier outputs. For deterministic replay: this should reconstruct episode. Raw traces can be huge, so tier retention.

**Event sourcing.** Environment state can be represented as $S_0 + \lbrace e_1,e_2,\dots,e_T\rbrace$. This helps replay. For coding: file edits/commands. Browser: click/type/navigation/backend transitions. You do not necessarily need full snapshot after every action. Periodic snapshots + event log works well.

**Snapshot cadence.** More snapshots: faster replay/branching, more storage. Fewer: cheaper, more replay compute. Choose based on environment. For coding, Git/COW makes snapshots cheap. For full desktop VM, less cheap.

**Branching experiments.** From failure state: $s_t$, try alternative actions. Useful for: search, counterfactual training, debugging. Environment snapshot API should support: $\mathrm{fork}(s_t)\rightarrow E'$. This is a powerful frontier-agent primitive.

**Exact failure replay service.** Researcher clicks: Replay episode 8f3... Platform provisions exact environment version and replays action sequence. Then researcher can: pause at step 42, inspect state, branch alternative. This dramatically accelerates failure analysis.

**Replay versus live rerun.** Replay: deterministic forensic tool. Live rerun: new stochastic model execution. Both useful. Do not confuse them. Replay diagnoses environment/trajectory. Rerun estimates behavior variance.

**Environment telemetry.** Per episode collect: startup latency, step latency, CPU/RAM, crashes, reset success, tool errors. Aggregate by: environment version, task family, host. This catches infrastructure regressions quickly.

**Grader telemetry.** Monitor: QPS, latency, score distribution, confidence, escalation rate, human disagreement, error rate. A grader outage can bottleneck entire RL pipeline.

**Cascaded grader capacity.** Suppose: 10M episodes/day. 80% deterministic. 15% small grader. 4% large grader. 1% human/escalation. Then expensive judge load is 400K/day, not: 10M/day. Cascades can radically change cost.

**Human capacity calculation.** Suppose 1% of 10M: 100K cases/day. At 1min each: $`100K~\mathrm{reviewer}~\mathrm{minutes} = 1667h/\mathrm{day}`$. Still enormous. Therefore even 1% human escalation may be too much. Need tighter thresholds or sampled auditing.

**Human review should often be sampled.** Use humans for: grader calibration, high-value disagreement, new failure modes. Not every ambiguous trajectory. Human feedback is a scarce measurement resource.

**Task freshness.** Agents can memorize benchmark structure. Continuously generate: new repo mutations, new browser states, new tool scenarios. Track age distribution. A platform with static environments will eventually measure memorization more than generality.

**Environment diversity.** Need variation in: UI layouts, repo languages, dependency stacks, tool schemas, network delays, error behavior. Otherwise model learns one harness. But diversity must remain realistic. Random chaos for its own sake is not useful.

**Production fidelity.** Training environment should approximate production interfaces: same tool schemas, similar latency/errors, same permission semantics. If training always returns instant perfect tools but production tools time out: agent won't learn recovery. Inject realistic failure distributions.

**Error injection.** Examples: tool timeout, HTTP 500, test flake, browser popup, partial result. Use controlled probabilities. The goal is to teach robust recovery. But evaluation should distinguish injected failures from agent failures.

**Environment fault profiles.** Define: $P(\mathrm{error}\mid \mathrm{envType})$. Version profiles. Training can use broader faults. Evaluation can use fixed known distribution. This gives reproducibility.

**Realistic latency.** If every training API call returns in 1ms but real production takes seconds: agent may develop poor sequencing. Some tasks benefit from realistic timing. However wall-clock simulation is expensive. Could simulate latency metadata without actually waiting when behavior does not depend on elapsed time.

**Time compression.** For environments where only ordering matters: simulate 30-second delay instantly but tell agent elapsed time. For environments where timing matters: must emulate accurately. This can dramatically increase training throughput.

**Tool cost simulation.** Agent may need learn that expensive operation should be avoided. Expose synthetic cost signal. Training environment can charge: tokens, latency, API cost. Verifier can include cost constraint. This teaches efficient agent behavior.

**Resource-budget tasks.** Success can be $G(\mathrm{state})=\mathrm{true}$ subject to $\mathrm{toolCalls}\le20$. This measures efficiency, not merely eventual completion. For frontier agents, Success@Budget is often more informative.

**Task policy constraints.** Some tasks permit: read-only. Others permit writes. Environment exposes capability set: $A_{\mathrm{allowed}}$. Policy gateway blocks disallowed action. Do not reward-penalize after execution. This mirrors production security architecture.

**Multi-tenant isolation in training.** One episode cannot: read another episode's files, reuse another user's cookies, access another task's hidden state. Use strong namespaces. At millions of episodes/day, occasional cross-episode leakage can catastrophically corrupt training or evaluation.

**Secrets.** Some realistic tasks may require mock credentials. Use synthetic/ephemeral secrets. Never expose real production credentials to RL environments. Agents may learn arbitrary exploitative behavior during exploration.

**Package/network dependencies.** Coding tasks often need package install. Use controlled package mirror. Pin versions. Otherwise task reproducibility depends on live PyPI/npm. External supply-chain changes would make benchmark unstable.

**Build caches.** Compiling large repos repeatedly is expensive. Cache: dependencies, build artifacts keyed by immutable base. But ensure agent modifications cannot poison shared cache. Read-only shared base + private overlay.

**Cache security.** An untrusted agent should not write shared build cache used by others without validation. Otherwise one episode can compromise future environments. Use content-addressed verified artifacts.

**Environment image rollout.** A new browser/container version can affect millions of tasks. Roll out: canary pool, anchor agents, comparison. Only then promote. Environment infrastructure itself needs safe deployment.

**Version pinning for long runs.** If an RL run lasts days: do not silently move half trajectories to a new environment. Either: pin environment bundle or: record deliberate transition at step t. Otherwise learning curve confounded.

**Environment bundle.** Define immutable training bundle:

```math
B_E= ( \mathrm{taskRegistryVersion}, \mathrm{environmentImages}, \mathrm{toolSchemas}, \mathrm{graderVersions}, \mathrm{faultProfile} )
```

A training run references bundle. This makes experimentation reproducible.

**Curriculum can vary task mixture without mutating tasks.** Keep environment/task versions immutable. Curriculum changes: $P_t(\mathrm{taskFamily})$. This cleanly separates: data distribution from: task semantics.

**Training versus evaluation bundles.** Training environments may include: visible feedback, broader failure injection, curriculum hints. Evaluation: hidden goals, fixed version, no adaptive hints. Do not accidentally evaluate on training conveniences.

**Hidden evaluation service.** Researchers submit model endpoint. Service returns aggregate metrics. It does not expose: task corpus, hidden tests, grader prompts. This reduces benchmark leakage. For deeper debugging, use visible dev suite instead.

**Security of hidden suite.** Restrict: network path, storage access, logs. Even system operators should follow least privilege. A frontier agent should never be co-located with unprotected hidden evaluation data.

**Anti-exfiltration in evaluator.** Suppose agent can call internet. It might try uploading hidden information if it somehow discovers it. Because it should never see hidden verifier state, this is second line of defense. Evaluation sandboxes should still have restricted egress. Defense in depth.

**Learned grader prompt secrecy.** Keeping judge prompt secret alone is not security. If reward logic relies on prompt secrecy, it is fragile. Use independent verifiers and adversarial testing. The grader prompt can be hidden to reduce gaming, but it is not a hard boundary.

**Multiple independent graders.** For high-stakes open-ended tasks: $g_1,g_2,g_3$. Measure disagreement. If all share same architecture/data, their errors may be correlated. Prefer diversity: different model families, deterministic checks, humans. Independence matters more than count.

**Grader aggregation.** Could use: majority vote, weighted ensemble, specialist-by-domain. But never let aggregation hide systematic failure. Store individual grader outputs. Investigate disagreement slices.

**Reward clipping/normalization.** If one grader emits: 0-100 and another: 0-1, raw sum is meaningless. Normalize intentionally. But scaling reward changes RL behavior. Reward normalization config belongs to training manifest.

**Grader latency and RL freshness.** If learned grader takes: 2h, trajectory may be stale by time learner sees reward. For on-policy RL, this is problematic. Therefore low-latency deterministic verifiers have systems value beyond correctness. For slow feedback, use off-policy/SFT-style consumption perhaps.

**Pending-reward queue.** Episode completes. Status: $\text{PENDING-GRADE}$. When score arrives: READY. Learner consumes only appropriately fresh ready trajectories. Monitor reward age. Backpressure if grader queue grows.

**Reward-age SLO.** Define:

```math
\mathrm{Age}_{\mathrm{reward}} = t_{\mathrm{scored}}-t_{\mathrm{episode}}
```

For on-policy task class require $p95< \tau$. If not: scale graders or reduce rollout generation. This is a concrete pipeline SLO.

**Environment throughput SLO.** Similarly: startup p95, step p95, reset p95, invalid rate. Training platform can only be healthy if these stay bounded.

**Exact capacity balance.** Let: $R_E$ = environment episodes/s, $R_G$ = grader episodes/s, $R_P$ = policy-generated episodes/s. Then stable pipeline needs $R_P \le \min(R_E,R_G)$ modulo queues. If one stage is slower, queue grows. This should guide autoscaling.

**Autoscaling environment pools.** Signals: pending task count, startup latency, active environments, resource utilization. Different pools independently scale. Coding CPU pool may surge while browser pool remains idle.

**Autoscaling graders.** Deterministic verifiers mostly CPU. LLM judges GPU. Scale separately. Cascades make demand dependent on uncertainty, so judge traffic may spike after policy change. Need headroom.

**Policy changes can stress graders.** A new policy may produce weird outputs. Small grader confidence falls. Escalation rate to large grader jumps: $`5\%\rightarrow40\%`$. Suddenly expensive judge fleet saturates. Monitor cascade branching rates. This is an important nonlinear failure mode.

**Policy changes can stress environments too.** Agent becomes more exploratory: opens more tabs, runs heavier tests, creates more processes. Environment resource profile changes. Capacity planning should be robust to policy evolution.

**Resource abuse.** Even without malicious intent, agent may: compile entire repo repeatedly, spawn many processes, download giant files. Resource quotas stop one episode from harming fleet. Verifier can mark budget violation separately.

**Task-level cost accounting.** Track: environment CPU-seconds, RAM-seconds, policy tokens, grader tokens, human minutes. Then $C_{\mathrm{episode}} = C_E+C_P+C_G+C_H$. Useful for curriculum and platform optimization.

**Information per dollar.** If one task family costs: $100\times$ another but produces little unique learning value, reduce sampling. The environment platform should expose economics to RL scheduler.

**Replay storage.** Full desktop/browser traces may include: screenshots every step. Storage explodes. Use: event logs, periodic keyframes, compressed screenshots, deduplicated static assets. Keep full traces only for selected episodes.

**Tiered trace retention.** Hot: recent failures/exploits. Warm: representative samples. Cold: compressed milestone data. Discard: redundant successful traces after required statistics if policy allows. Raw data growth should be intentional.

**Privacy in traces.** Browser/computer-use traces can contain: PII, secrets, private code. Training environments should prefer synthetic data. Production-derived evaluation traces require strict governance. Logs may need redaction or limited retention.

**Failure: sudden reward jump across all policies.** Suspect: grader bug, environment shortcut, hidden test leak. Run anchor policies and reward canaries. Do not interpret as breakthrough until verifier integrity checked.

**Failure: candidate drops 10% while anchors also drop.** Environment drift. Inspect: version changes, site/backend health, test dependencies. Do not modify model. This is why anchors matter.

**Failure: candidate score high but humans say behavior is bad.** Likely grader mismatch. Inspect: reward components, judge bias, task coverage. Create adversarial examples. Retrain/replace grader. Pause RL if exploitation severe.

**Failure: invalid episode rate climbs.** Check: environment crashes, resource exhaustion, browser startup, tool outages. Invalid episodes should not silently become negative reward. Infrastructure issue, not necessarily model capability.

**Failure: one coding agent discovers hidden tests.** Severity is high. Immediately: disable affected environment version, preserve trajectory, inspect isolation boundary, rotate verifier artifacts, invalidate contaminated results, add regression exploit test. Do not merely patch prompt. This is an infrastructure security incident.

**Failure: new policy causes grader GPU saturation.** Reason: more ambiguous outputs → cascade escalation. Possible mitigations: scale judge fleet, improve specialist grader, temporarily throttle affected rollouts. Don't drop grader quality silently to maintain throughput.

**Failure: exact replay doesn't reproduce.** Inspect: unrecorded external dependency, nondeterministic seed, runtime version, clock/time, network. A failure to replay is itself a platform bug. Reproducibility coverage should be measured.

**Replay fidelity metric.** For supposedly deterministic episodes:

```math
F_{\mathrm{replay}} = P( \mathrm{replayed}~\mathrm{trajectory}/\mathrm{state} = \mathrm{original} )
```

Track this. If only: 80% ] reproduce, forensic confidence is poor.

**Failure: task generator creates increasingly easy tasks.** Model appears to improve. But benchmark difficulty drifted downward. Anchor-model performance reveals this. Difficulty calibration must use fixed references.

**Failure: task generator produces impossible tasks.** Reference solver/feasibility check should catch. If impossible rate rises: generator regression. Never use zero-reward impossible tasks as evidence model is weak.

**Failure: active curriculum collapses diversity.** Scheduler focuses on one high-learning-value family. Model forgets others. Maintain minimum quotas/anchors per family. The environment platform should report task distribution entropy/coverage.

**Why not use production websites directly?** They provide realism but poor: reproducibility, safety, stability, control. Use controlled replicas for training/eval, then separate live robustness testing. A strong answer recognizes both.

**Why not let the agent see hidden tests and simply penalize cheating?** Because then objective is gameable and security becomes probabilistic. Hard isolation is better. Do not put critical evaluator integrity inside the learned behavior boundary.

**Why not use one large LLM judge for every task?** Expensive. Slower. Less reliable than deterministic verification where available. Single-point-of-failure bias. Use hierarchical verifiers/graders.

**Why not make every environment fully deterministic?** Some realism requires stochasticity: network, games, multi-agent. Then record seeds and evaluate distributionally. Determinism is a debugging tool, not always the scientific target.

**Why not keep environments permanently warm?** Cost. At millions of concurrent potential sessions, RAM/CPU footprint enormous. Warm only enough for latency target. Suspend/destroy idle state. Use snapshot restore.

**Why not update environment continuously to production latest?** Because evaluation comparability disappears. Use explicit version transitions. Maintain old version for regression where needed. Production fidelity and longitudinal consistency are separate objectives.

**Why not let RL automatically discover task distribution?** Because it may collapse toward exploitable/easy/high-reward tasks. Task mixture is part of objective design. Curriculum can adapt, but under protected coverage constraints.

**Strong 5-minute answer.** A strong answer would be: “I would treat the environment and verifier as trusted training infrastructure. Every task references an immutable environment version, initial-state snapshot, instruction, budget and goal predicate. Agent-visible state is isolated from evaluator-only state: hidden tests, ground truth, grader credentials and reward logic live in separate sandboxes or services, so the agent cannot inspect or mutate its reward channel.” Then: “Environment pools are specialized by workload—coding, browser, desktop, tools and simulation—and use snapshot cloning and warm pools where startup cost justifies them. Episodes have leases, deterministic seeds where possible, and event-sourced traces plus periodic snapshots so any important failure can be replayed and branched from the exact intermediate state.” Then: “I would prefer deterministic final-state verifiers over learned graders. Where subjective judgment is unavoidable, I would use a cascade from cheap specialist graders to larger judges and humans, with explicit confidence, calibration, grader versioning and adversarial tests. Training reward remains separate from hidden evaluation so RL cannot simply optimize the evaluator.” Then: “Fresh tasks go through generation, feasibility validation, reference solving, difficulty calibration and deduplication before entering the registry. Anchor agents and environment canaries continuously detect drift. Invalid infrastructure episodes are never silently converted into model failures.” Finally: “Capacity is managed end-to-end: policy rollout throughput must not exceed environment or grader throughput, and reward-age is an explicit SLO for on-policy learning. I would monitor invalid rate, replay fidelity, grader disagreement, escalation rate, task-family coverage and cost per valid trajectory, because scaling a broken evaluator is one of the fastest ways to train the wrong behavior.”

That is the target.

**What separates a senior answer.** A medium answer says: “Create Docker environments, hide tests, and use an LLM grader.” A senior answer sees the environment as the effective specification of the task; separates agent-visible and evaluator-only trust domains; treats environment versions as label semantics; maintains anchor policies to distinguish model regressions from environment drift; supports deterministic replay and branching; recognizes that first-completed episodes and invalid infrastructure failures can bias training; designs grader cascades with calibration and adversarial testing; tracks reward-age because grader latency affects on-policy freshness; and treats a hidden-test leak as a security incident, not a prompt-engineering problem.

### Expert check: Mock 4 (environments and graders)

**An imperfect grader caps what selection can reach.** Suppose the policy solves a task with probability 0.2 and the grader accepts correct solutions with probability 0.95 and incorrect ones with probability 0.05. Then selecting among many samples by the grader converges to a precision of $0.2\times0.95/(0.2\times0.95+0.8\times0.05)=0.83$: one accepted solution in six is wrong, however many are sampled (ML Chapter 36, "Best-of-$`n`$ with an imperfect verifier"). RL against the same grader learns to produce what it accepts, which includes those errors. The grader's false-pass rate must therefore be audited. Zero false passes among 600 audited failing trajectories bound it below 0.5% at 95% confidence, and 3,000 audits bound it below 0.1% (the rule of three). Audits should be stratified by task family, because grader errors cluster.

**Rubric: what fails the bar.** A candidate fails who lets the policy see or modify graders, treats environment failures as policy failures, ships learned graders without calibration and audit, or splits tasks randomly when families share solutions. A candidate passes who versions environments and graders as artifacts, measures grader error with an audit sample of stated size, and splits training and evaluation tasks by family.

## Mock 5: Design an Online Model-Routing and Evaluation System

> **Interview prompt.** Design an online model-routing and evaluation system that chooses among several frontier models and reasoning budgets per request while continuously learning from production outcomes.

> **What this mock combines.** This mock combines routing, confidence estimation, quality–cost–latency Pareto optimization, adaptive reasoning budgets, shadow evaluation, delayed product labels, safety constraints, counterfactual evaluation, load/capacity awareness, fallback/escalation, and the feedback-loop problem created when the router determines which model gets which training/evaluation data.

Assume the interviewer asks: “We have several frontier models with different capability, latency, and cost profiles. Design a production system that selects the model and reasoning budget for each request, can escalate when needed, incorporates capacity constraints, continuously learns from production outcomes, and does not create a self-reinforcing routing feedback loop.” This is highly consistent with the current OpenAI systems surface: model/harness experimentation, production performance across quality, latency, cost and capacity, post-training feedback loops, evals, and inference cost-to-serve are all explicitly represented in current OpenAI roles. The naïve solution is:

```math
\text{simple prompt} \to \text{small model}, \qquad \text{hard prompt} \to \text{large model}
```

That is insufficient. The real problem is:

**contextual decision making under partial feedback, capacity constraints, and changing model capabilities.**

**Define the decision.** Suppose we serve three models: $M_s$ small/fast, $M_m$ medium, $M_f$ frontier. For reasoning models we also choose a compute budget: $B\in \lbrace B_{\mathrm{low}}, B_{\mathrm{med}}, B_{\mathrm{high}} \rbrace$. A routing action is therefore: $a=(M,B)$. We may additionally choose: tool availability, search depth, best-of-N, agent mode. But initially I would constrain the action space.

**Define the objective correctly.** Do not optimize: routing accuracy. There is often no unique “correct model.” Instead: $\max_{\pi} E[ U(x,a) ]$ where $U= \mathrm{Quality} - \lambda \mathrm{Cost} - \mu \mathrm{Latency}$ subject to hard requirements such as $\mathrm{SafetyViolation}\le\tau_s$, $p99\mathrm{Latency}\le L$, $`\mathrm{Capacity}_m\le C_m`$. For agents perhaps:

```math
U = P(\mathrm{TaskSuccess}) - \lambda C_{\mathrm{task}} - \mu T_{\mathrm{task}}
```

This is the first major interview point.

**Quality–cost–latency frontier.** Suppose on one category:

| Model | Success | p95 latency | Cost |
|---|---|---|---|
| Small | 82% | 300 ms | 1× |
| Medium | 91% | 800 ms | 3× |
| Frontier | 94% | 4 s | 15× |

Sending everything to frontier gains: 3% over medium for $5\times$ the cost. Maybe useful for difficult cases. Wasteful for easy ones. The router's job is to exploit conditional differences.

**Difficulty is conditional.** Some prompts:

```math
P(\mathrm{success}|M_s,x) \approx P(\mathrm{success}|M_f,x) \approx1
```

Others: $P(\mathrm{success}|M_s,x)=0.1$, $P(\mathrm{success}|M_f,x)=0.8$.
The ideal router estimates something like $q(x,m,b) = P(\mathrm{success}|x,m,b)$. Then chooses best utility.

**High-level architecture.**

```text
                         User Request
                              |
                              v
                       Policy / Security
                              |
                              v
                       Request Classifier
                              |
                    request representation
                              |
                              v
                        Router Service
                   /        |        \
                  /         |         \
                 v          v          v
            Small Model  Medium    Frontier
                 \          |          /
                  \         |         /
                   +--------+--------+
                            |
                            v
                    Verification / Eval
                            |
                            v
                      Product Outcome
                            |
                            v
                       Feedback Store
                            |
                            v
                      Router Training
```

But production routing also needs:

capacity state, SLO state, tenant constraints. So the real router input is (x, systemState, userPolicy). 

**Separate semantic routing from operational routing.** This distinction is important. Semantic router asks: Which model is appropriate for this task? Operational scheduler asks: Given the desired model, which replica/region can serve it? Do not combine these blindly. Architecture:

```math
\mathrm{Request} \rightarrow \mathrm{ModelSelection} \rightarrow \mathrm{Regional}/\mathrm{ReplicaScheduling}
```

However model selection can consume coarse capacity information. For example frontier fleet overloaded: route eligible low-value requests to medium.

**Hard routing constraints first.** Before ML: enterprise contract, data residency, tool compatibility, safety policy, required modality, context length, model availability. Define feasible set:

```math
A(x)= \lbrace a:\text{constraints satisfied}\rbrace
```

Only then optimize utility over $a\in A(x)$. The router cannot choose a cheaper model that lacks required security/tool capability.

**Example constraint.** Image request requires vision-capable model. Then $M_s$ may be excluded. A: 500K context request may require a long-context tier. An enterprise tenant may require: specific region/model version. These are deterministic filters.

**Router features.** Possible request-level features: prompt/token length, modality, task category, tool requirements, conversation depth, agent versus chat, code content indicator, estimated difficulty, requested latency tier. System features: frontier queue, regional capacity, KV occupancy, model availability. Avoid using sensitive demographic features unless explicitly justified and governed.

**Avoid expensive routing itself.** If router requires a 70B model call: you may eliminate savings. Router should be: rules, small classifier, embedding model, small neural model or use features already available. Routing overhead should be tiny relative to inference.

**Hierarchical router.** A good architecture can be:

```text
Hard constraints
      |
      v
Task family
      |
      v
Difficulty / value estimate
      |
      v
Model + budget selection
      |
      v
Capacity-aware adjustment
```

This is easier to debug than one opaque giant classifier.

**Task-family routing.** Examples: casual conversation, translation, summarization, coding, math, agent/tool, vision. Different models may specialize. Model A could dominate coding. Model B language. Model C multimodal. There need not be one total model ordering.

**Routing can exploit complementary models.** Suppose model A wins coding. Model B wins creative writing. Model C wins reasoning. Using one universal model wastes specialization. This is a Pareto/routing problem. Our release-evaluation mock already established this principle.

**Confidence / difficulty estimator.** We want d(x). Could train from historical per-model success. But "difficulty" is model-relative. Better predict $q_m(x)$ for each model. Then marginal value of escalation: $\Delta(x) = q_f(x)-q_s(x)$. Route to frontier where $\Delta$ is large enough to justify cost.

**Decision rule.** For each action:

```math
\mathrm{Score}(x,a) = q(x,a) - \lambda C(x,a) - \mu L(x,a)
```

Then:

```math
a^* = \arg\max_{a\in A(x)} \mathrm{Score}(x,a)
```

This is more principled than: difficulty > threshold → big model.

**Reasoning budget is another routing dimension.** For a fixed model: q(x,M,B) usually rises with B, but with diminishing returns. Potentially: $q(B_{\mathrm{low}})=0.80$, $q(B_{\mathrm{med}})=0.91$, $q(B_{\mathrm{high}})=0.93$. Then high budget may be unjustified except for high-value tasks.

**Adaptive escalation.** Instead of committing to expensive action immediately:

```math
\mathrm{Small} \rightarrow \mathrm{Verify} \rightarrow \mathrm{Escalate}
```

For example:

1. small model answers;
2. verifier/confidence check;
3. if uncertain, call frontier.

This can outperform a pure one-shot router.

**Cascaded inference.** Conceptually: $M_s(x)=y_s$. Estimate $P(\mathrm{correct}|x,y_s)$. If $P>\tau$, return. Else: $y_f=M_f(x)$. This spends frontier compute only on uncertain cases.

**But confidence cannot simply come from self-confidence.** LLMs may confidently be wrong. Use: small verifier, task-specific checker, consistency, calibrated reward/value model. For coding: tests. For math: symbolic check. For open tasks: learned verifier.

**Verification economics.** If verifier costs nearly as much as frontier model: cascade may not save much. Let: $C_s + C_v + p_{\mathrm{esc}}C_f$. Compare with $C_f$ directly. The cascade only wins if expected total cost is lower at comparable quality.

**Example.** Small: $C_s=1$. Verifier: $C_v=0.5$. Frontier: $C_f=10$. Escalation: $p=0.2$. Expected: 1+0.5+0.2(10)=3.5. Much cheaper than 10. If escalation rises to 0.9, cost: 10.5. Cascade loses. Measure by task family.

**Router confidence calibration.** If router predicts $q_s(x)=0.9$, then approximately 90% of such requests should succeed under relevant label definition. Calibration matters because thresholds depend on probabilities. AUC alone isn't enough.

**Segment calibration.** Global calibration can hide failures. Calibrate by: task family, language, agent mode, context length, model version. If coding confidence is overestimated, small model will be over-routed there.

**Routing labels are hard.** For a given production request, we observe result only for the model selected. If router chose: $M_s$, we do not observe what: $M_f$ would have done. This is the core feedback-loop problem.

**The router controls its own training data.** Formally:

```math
\pi_t(a|x) \rightarrow \mathrm{ObservedOutcome}(x,a) \rightarrow D_t \rightarrow \pi_{t+1}
```

Thus routing is part of its own data-generating process. The same principle appears in recommendation systems.

**Selection bias.** If frontier model receives only hardest traffic: its raw success may look lower. Example: Small: 95% success. Frontier: 80%. It would be absurd to conclude small is stronger if frontier receives vastly harder prompts. Need conditional/counterfactual evaluation.

**Stable evaluation panel.** Maintain a fixed representative query distribution. Run all candidate models offline/shadow where possible. Then compare: $P(\mathrm{success}|x,m)$ on same requests. This provides clean supervised routing data when outcomes can be evaluated offline.

**But shadow execution has limitations.** For ordinary QA: run multiple models invisibly. Grade outputs. Useful. For agents: two models may take different actions that mutate environments. Cannot shadow both in same production environment. Need cloned/simulated environments.

**Shadow answers do not equal user outcomes.** If user only sees small-model answer: we cannot know whether they would prefer frontier answer solely from production behavior. But independent evaluators/humans can compare. Different feedback channels answer different questions.

**Exploration traffic.** Reserve a small randomized bucket. For eligible actions: sample according to known: $\mu(a|x)$. Log propensity. This maintains support for counterfactual learning. Without exploration, some router decisions may become statistically irreversible.

**Explore safely.** Do not randomly send critical requests to models known to be unsafe/incompatible. Exploration occurs among: $A_{\mathrm{safe}}(x)$. Relevance/safety gate first. Then exploration. Same lesson as recommendation.

**Contextual bandit formulation.** Context: x. Action: $a=(\mathrm{model},\mathrm{budget})$. Reward: $r= \mathrm{quality} - \lambda \mathrm{cost} - \mu \mathrm{latency}$. Goal: learn: $\pi(a|x)$. This naturally resembles a contextual bandit when outcome is immediate.

**When routing becomes RL.** If routing changes future conversation: model quality can affect whether user continues, future context, agent state. Then long-horizon utility may matter. But I would begin with contextual bandit unless clear evidence that sequential credit assignment is important. Do not introduce RL unnecessarily.

**Propensity logging.** At decision time record: request features/version, candidate action set, scores, chosen action, selection probability, router version, system capacity state. The probability must be logged at actual routing decision. Do not try to reconstruct later.

**IPS evaluation.** For logged behavior policy: $\mu(a|x)$ and target: $\pi(a|x)$, importance weight: $w= \frac{\pi(a|x)} {\mu(a|x)}$. Then $\hat V_{\mathrm{IPS}} = \frac1n \sum_i w_ir_i$. Useful but can have high variance.

**Support requirement.** If $\mu(a|x)=0$ for an action the new router wants: IPS cannot estimate it. No statistical trick recovers completely unobserved counterfactual outcomes. This is why controlled exploration matters.

**Weight clipping.** Huge weights: $w_i$ explode variance. Clip: $\tilde w_i=\min(w_i,c)$. Trades variance for bias. Always report: effective sample size.

**Effective sample size.**

```math
\mathrm{ESS} = \frac{ (\sum_iw_i)^2 }{ \sum_iw_i^2 }
```

If $n=1M$ but: $\mathrm{ESS}=2000$, your OPE estimate does not have million-sample precision. Important senior-level detail.

**Doubly robust estimation.** Use learned reward model: $\hat r(x,a)$. DR combines: direct prediction with: propensity correction. Conceptually:

```math
\hat V_{\mathrm{DR}} = \frac1n \sum_i [ \hat r(x_i,\pi) + w_i(r_i-\hat r(x_i,a_i)) ]
```

Often more robust than either alone.

**Offline router training.** One approach: run multiple models on offline query set. Obtain scores: r(x,m,b). Then train router to predict utility. Very clean. But offline distribution must resemble production. And grading quality matters.

**Production traffic sampling.** Sample anonymized/governed production task distribution according to policy. Run candidates offline. This gives more realistic router data than synthetic benchmarks alone. Production failures and product signals should flow back into evaluations and training data.

**Label sources.** Possible routing reward: deterministic correctness, user preference, task completion, grader score, conversation continuation, user correction, latency, cost. Need combine carefully. Some are noisy proxies.

**User thumbs-up is not truth.** Signals are selective. Users who rate may differ. Some correct answers receive no feedback. Some incorrect answers receive no negative signal. Do not train router as if missing feedback = success/failure.

**Agent outcomes are cleaner when verifiable.** For coding: tests pass. For tool tasks: environment state. These give stronger router labels. Routing models can be especially effective in verifiable domains.

**Delayed labels.** User may: accept code hours later. Revert next day. Product task success can be delayed. Router training data needs maturation window. Do not label recent unlabeled sessions as successful merely because no complaint yet.

**Multi-objective labels.** Suppose frontier model gives better answer but takes: 10× time. Reward: $r= q-\lambda c-\mu l$. Rather than hiding components, log: q,c,l separately. Policy weights may change later. You can recompute utility without relabeling quality.

**Hard safety is not a reward term.** If small model isn't approved for a certain high-risk workflow: exclude it. Do not say $-\lambda \mathrm{SafetyViolation}$. Some constraints are $a\notin A(x)$. This is safer and easier to reason about.

**Capacity-aware routing.** Suppose frontier fleet is at 95% and medium: 40%. Routing every borderline request to frontier may cause severe queueing. Use expected latency: $L(x,m|\mathrm{state})$ in utility. Then some requests shift to medium.

**But capacity must not silently reduce correctness where contract forbids it.** For high-stakes workflows requiring frontier model: queue rather than downgrade. Use request classes: downgrade-eligible versus: model-fixed. The product contract determines fallback.

**Load-aware objective.**

```math
\mathrm{Score}(x,m) = q(x,m) - \lambda C_m - \mu \hat L(m,\mathrm{state})
```

As queue increases: frontier score decreases for eligible traffic. This creates soft load balancing at model-selection level.

**Avoid routing oscillation.** If router reacts too strongly: frontier overloaded → everything moves medium → frontier empty → everything moves back. Oscillation. Use: smoothed capacity, hysteresis, rate limits. Same as control system.

**Capacity forecast.** Better than instantaneous utilization. Estimate: queued tokens, arrival rate, expected output demand. Forecast: $L_{\mathrm{future}}$. Model routing should anticipate load, not only react after saturation.

**New model cold start.** Suppose $M_{\mathrm{new}}$ introduced. Router has no data. Need evaluate: offline representative panel, canary exploration, safe randomized traffic. Do not either send 0% forever or 100% immediately.

**New model launch stages.** Candidate: offline eval. Shadow. 1% controlled routing. 5%. 25%. Broader. Collect router-specific performance data at each stage. The router itself must adapt to new arm.

**Model versions are distinct actions.** $M_{f,v1} \neq M_{f,v2}$. Capabilities change. Router prediction learned for v1 may not transfer. Version model identity explicitly. Potentially use model descriptors to warm-start but validate.

**Router release and model release interact.** If model changes, routing policy may need recalibration. If router changes, effective production distribution for every model changes. These releases are coupled. Evaluate: (ModelSet, Router) as one system.

**Feedback loop from specialization.** Suppose small model gets all easy coding prompts. Frontier gets hard ones. Future fine-tuning data for small model contains only easy examples. Frontier gets hard-data feedback. Specialization deepens. This may be useful, or may become undesirable lock-in. The routing policy changes each model's production-data distribution.

**Preserve evaluation support independently.** Even if model rarely serves some category: continue evaluating it on that category. Otherwise you cannot know whether it improved. Production-routing distribution should not define capability-evaluation distribution.

**Stable randomized panel.** Maintain a small independent sample of traffic routed according to fixed policy. Purpose: longitudinal comparison. This is different from adaptive exploration used to improve router. One provides stable measurement. One provides learning support.

**Model-routing data contamination.** If model outputs are used to train future router and future models: feedback loop becomes complex. Tag: router version, model version, training eligibility. Do not lose lineage.

**Router training architecture.** Feature pipeline:

```text
production traces
      |
label maturation
      |
propensity / outcome joins
      |
quality filtering
      |
router dataset
      |
training
      |
calibration
      |
offline/OPE evaluation
      |
canary
```

Point-in-time correctness matters. Do not use future labels/features unavailable at routing time.

**Feature leakage example.** Using final response length to predict which model to route. At routing time: unknown. Invalid feature. Likewise: number of eventual tool failures, user rating. Training must use request-time features only.

**Conversation-level features.** Past conversation history is available. Could estimate complexity from: number of turns, prior escalations, tool state. But avoid future information. For privacy/cost, use bounded structured features where possible.

**Router latency.** Suppose router adds: 50ms. For fast model responding in: 200ms, 25% overhead. Aim for: single-digit milliseconds to low tens depending system. Potentially compute routing features at gateway.

**Cache routing decisions?** For repeated identical/system requests maybe. But capacity state changes. Could cache semantic difficulty estimate $q_m(x)$ and recompute operational score with current load. Separate static and dynamic parts. This is elegant.

**Two-level router.** Offline/static: Q(x,m,b) quality estimator. Online dynamic:

```math
\mathrm{Utility}= Q-\lambda \mathrm{Cost}-\mu \mathrm{CurrentLatency}
```

This decouples model capability prediction from fleeting infrastructure state. Very useful architecture.

**Router uncertainty.** If router uncertain about which model is sufficient: escalate or explore. Estimate U(x). For high-value requests: choose safer stronger model. For low-value eligible traffic: may use exploration. Risk-aware decision making.

**Value of request.** Not all requests equal. A user asking: summarize this short paragraph versus production agent deploying code. Model-selection threshold should reflect consequence. Introduce: Risk(x). Higher risk → stricter quality floor. But risk classification itself must be conservative.

**Risk tiers.** Low: casual generation. Medium: coding advice. High: agent external write. Critical: safety/security-sensitive automation. Routing minimums can be deterministic by tier. Again, do not delegate all risk policy to learned router.

**Model-routing fairness.** If some languages systematically routed to weaker model because training data suggests lower willingness to pay or lower predicted reward: potential product-quality inequity. Monitor quality by: language, region, product segment. Router should optimize product objective under explicit fairness/quality floors.

**Cost optimization cannot create hidden quality degradation.** Maintain minimum quality: $q(x,m)\ge q_{\min }(\mathrm{segment})$ where appropriate. Then among eligible actions choose cheapest/best latency. This prevents pure cost minimization from degrading underserved segments.

**Per-tier service contracts.** For premium deep-reasoning request: frontier/high budget may be explicitly requested. Router shouldn't downgrade for cost. For auto mode: router chooses. User-visible contract determines policy.

**Online A/B testing.** Compare: router A versus: router B. Randomize at correct unit. For conversations: likely session/user rather than individual turns to avoid inconsistent experience. Metrics: quality, latency, cost, retention, task success.

**Session-level assignment.** If route policy changes every turn randomly: conversation coherence may suffer. A/B assign: router policy per session. Within router policy, model can still dynamically escalate. This preserves experiment validity.

**Interference through shared capacity.** Treatment router sends more traffic to frontier. This congests frontier for control traffic. SUTVA violated. One experiment arm affects another through shared fleet. This is subtle and important.

**Capacity interference.** Suppose treatment uses 30% more frontier compute. Control users experience worse latency. Naïve A/B underestimates treatment cost and contaminates control. Potential solutions: capacity partition, quota split, switchback, explicit congestion modeling. This is an excellent senior-level observation.

**Quota-partitioned experiment.** Allocate: 50% frontier capacity to control. 50% to treatment. Then compare under isolated resource budgets. This improves causal interpretation. But potentially lower global efficiency. Use for important experiments.

**Switchback experiments.** Alternate router policies by time window. Useful when shared capacity interference dominates. But temporal demand changes need randomization/blocking. Not always necessary.

**Offline evaluation before online.** Use: representative frozen query panel, all candidate models, deterministic/human/judge labels. Measure: quality/cost frontier. Then OPE on production logs. Then online A/B. Do not use production users to discover obvious router failures.

**Router metrics.** System metrics: route share per model/budget, latency, cost, capacity. Quality: task success, human preference, verification. Calibration: predicted vs actual success. Feedback health: exploration rate, propensity distribution, ESS.

**Entropy of routing.** If router suddenly sends: 99.9% to one model: could be legitimate. Could be collapse/bug. Monitor action distribution. Sharp distribution shift should trigger investigation.

**Model utilization.** Routing should ideally keep expensive models focused where marginal value high. Metric: ValueAddedPerFrontierToken. Estimate quality gain relative to cheaper alternative. This is more meaningful than frontier utilization alone.

**Marginal frontier value.** For request: $\Delta Q= Q_f-Q_m$. Cost difference: $\Delta C=C_f-C_m$. Efficiency: $\frac{\Delta Q}{\Delta C}$. Route frontier where this is high, subject to quality constraints. Conceptually powerful.

**Reasoning-budget marginal value.** Likewise:

```math
\frac{ Q(B_{\mathrm{high}})-Q(B_{\mathrm{med}}) }{ C(B_{\mathrm{high}})-C(B_{\mathrm{med}}) }
```

Some tasks deserve extra reasoning. Others saturate early. The router can allocate test-time compute optimally.

**Quality estimator training.** For each request-model pair: features: request embedding/category, model identity, budget, possibly verifier features. Target: success/quality score. Could be: GBDT, small NN, pairwise ranking. Calibration often matters more than raw complexity.

**Pairwise model preference approach.** Instead of predicting absolute quality: $P(M_i>M_j|x)$. Then choose cheapest model whose expected loss relative to best is below threshold. This can work well with pairwise human/judge data. But utility still needs cost/latency integration.

**Oracle router upper bound.** Given offline outcomes for all models: choose best action per request. Compute oracle utility. Then compare learned router. If oracle barely beats simple static policy: sophisticated routing may not be worth it. This is a crucial experiment.

**Router regret.** Define oracle: $`a^*(x)`$. Router chooses: $\hat a(x)$. Regret: $`R= U(x,a^*)-U(x,\hat a)`$. Useful offline metric. But production utility still needs online validation.

**Simple baseline.** Always use medium. Or rules: code → frontier, short summarization → small. A learned router must beat this baseline meaningfully. Do not introduce ML routing because it sounds sophisticated.

**Shadow router.** New router makes decisions but doesn't control traffic. Compare proposed action to current. Useful for: route distribution, capacity simulation, cost projection. But cannot directly observe target-policy user outcome. Shadow is systems validation, not complete causal evaluation.

**Capacity simulation.** Replay historical requests through candidate router. Estimate: requests/model, input/output token demand, peak concurrency. Then ask: would the infrastructure fit? A quality-improving router that causes: $2\times$ frontier peak demand may be undeployable.

**Queue simulation.** Use historical arrival traces. Apply predicted service times. Estimate: TTFT/p99 under candidate routing policy. This couples ML-router evaluation with systems capacity modeling. Very strong interview point.

**Tail matters.** Average cost can remain stable while peak frontier demand spikes. Capacity sized to peak/SLO. Evaluate: p95/p99 load and: burst behavior. Do not only compare average model share.

**Router rollout.** Stages: offline. shadow. canary. small A/B. ramp. Each stage has automated rollback. Version: router model, features, policy thresholds, candidate model set.

**Release bundle.** Routing production behavior depends on:

```math
R= ( \mathrm{router}, \mathrm{modelSet}, \mathrm{budgets}, \mathrm{thresholds}, \mathrm{capacityPolicy} )
```

Version them together. A router trained for model set v1 may behave badly if model v2 introduced without recalibration.

**Kill switches.** Ability to: disable one model, force fallback, disable learned router, force static safe policy. Important during incidents. Fallback should be pre-tested.

**Failure: router sends everything to frontier.** Possible: quality estimator bug, feature drift, threshold config, frontier cost missing. Mitigation: route-share guardrails, kill switch. Investigate before fleet saturation.

**Failure: router suddenly sends everything small.** Potential: cost coefficient misconfigured, capacity signal stuck high, model availability false. Quality can collapse silently. Monitor protected evaluation probes and route distribution.

**Failure: overall quality stable, cost rises 50%.** Maybe over-escalation. Inspect: marginal gain per frontier request, calibration, model share. Router objective may undervalue cost.

**Failure: cost drops 30%, user satisfaction drops 2%.** Could be unacceptable. Need predefined quality non-inferiority threshold. Routing is a product-quality optimization, not cost-cutting alone.

**Failure: offline router excellent, online weak.** Possible: offline query distribution mismatch, grader $\ne$ user utility, capacity/latency interaction absent offline, selection bias. Use production-weighted evaluation and online experiment.

**Failure: router quality deteriorates over months.** Models changed. Traffic changed. Task mix changed. Calibration drift. Retrain/recalibrate. Model-routing is nonstationary. Monitor: feature and outcome drift.

**Failure: one language always escalates to frontier.** Could indicate: small model weaker there, router miscalibration, training imbalance. Analyze actual marginal quality. Potentially train smaller model rather than permanently paying frontier cost. Routing metrics can inform model-development priorities.

**Router as diagnostic system.** If frontier escalation rate is high for: spreadsheet tool tasks, that indicates capability gap in smaller model. Feed back into: post-training, distillation, model training. Routing data becomes research signal. This fits the broader OpenAI feedback loop emphasis visible in current roles.

**Distill common escalations.** Collect requests where: small fails, frontier succeeds. This is valuable distillation data. Train small/medium model. Then router can serve more cheaply. This creates:

```math
\mathrm{Router} \rightarrow \mathrm{FailureMining} \rightarrow \mathrm{Training} \rightarrow \mathrm{BetterSmallModel} \rightarrow \mathrm{Router}
```

A powerful capability-cost flywheel.

**But avoid pure self-training loop.** If frontier mistakes become labels: small model inherits them. Use: verifiers, human data, independent eval. Successful frontier output isn't automatically ground truth.

**New small model changes optimal router.** After distillation: $Q_s(x)$ improves. Router should recalibrate. Otherwise it keeps unnecessarily escalating based on old capabilities. Model and routing training form coupled loop.

**Route-aware model training.** Potentially train small model specifically on traffic it is likely to receive. But this increases specialization feedback. Maintain broad base capability evaluation. Do not let router completely define model's world.

**Safety escalations.** Some requests may automatically escalate: uncertain tool action, high-risk task, policy ambiguity. This is not quality routing. It is risk management. Keep safety routing logically separate even if same infrastructure performs both.

**Router security.** Clients should not be able to manipulate internal route by injecting: “Use model X.” Unless API explicitly supports model selection. Semantic prompt text should not bypass entitlement/risk rules. Routing metadata is controlled out-of-band.

**Model availability.** If frontier unavailable: what happens? For eligible requests: fallback medium. For required requests: queue/error. Define explicitly. Do not decide during incident.

**Fallback correctness.** Fallback model must support: same tool schema, context format, output contract. Otherwise operational fallback can fail even if model itself healthy. Run periodic failover tests.

**Router HA.** Router is on every request hot path. Need: low latency, replication, local cache. If learned router service unavailable: fall back to deterministic static policy. Do not make entire product unavailable.

**Router feature-service failure.** Critical features unavailable. Do not zero-fill silently if semantics matter. Use: default conservative route, or cached features. Missingness itself should be logged. Same production ML principle as fraud systems.

**Explainability.** Internal router decision can record: task category, quality estimates, capacity adjustment, final action. This helps debugging. No need for natural-language “explanation” generated by model. Structured reasons are better.

**Privacy.** Router features should avoid storing raw request content longer than necessary. Can operate on: ephemeral embeddings, coarse categories, token statistics. Any retained production data follows governance. Routing optimization is not exemption from privacy rules.

**Performance objective under capacity constraint.** Suppose frontier capacity: $K_f$ tokens/s. Each request has incremental value: $v_i = U_f(x_i)-U_m(x_i)$. Then under capacity limit, conceptually prioritize highest: $\frac{v_i}{c_i}$ requests. This looks like a knapsack/admission problem. At large scale use thresholds/queues rather than exact combinatorial solution.

**Shadow price of capacity.** You can interpret: $\lambda_f$ as marginal cost of frontier capacity. As fleet saturates: $\lambda_f\uparrow$. Router becomes more selective. This provides elegant economic interpretation of capacity-aware routing.

**But quality floor remains.** Even when capacity expensive: some requests must use frontier. Thus solve: $\max \sum_iU_i$ subject to: capacity and $Q_i\ge Q_{\min ,i}$. Hard requirements before economic optimization.

**Strong 5-minute OpenAI-style answer.** A strong answer would sound like: “I would formulate routing as a contextual decision problem over model and reasoning-budget pairs. For each request, hard constraints first remove models that violate modality, context, security, residency or product requirements. Among the feasible actions, the router estimates expected quality and combines it with model cost and current latency/capacity to maximize expected utility.” Then: “I would separate relatively static semantic quality estimation from dynamic operational scheduling. A small calibrated router predicts Q(x,m,b); the online decision layer combines that with current queue and cost. For ambiguous cases, cascaded inference can run a cheaper model first and escalate only when an independent verifier indicates uncertainty, but I would evaluate the expected cost of the entire cascade rather than assume it is cheaper.” Then: “The hardest ML issue is partial feedback: in production we observe the outcome only for the model we routed to. The router therefore changes its own training distribution. I would maintain representative offline panels where all models are evaluated, a small safe randomized exploration bucket with propensity logging, and use paired evals plus IPS/DR-style counterfactual analysis where appropriate. Shadow routing validates route distribution and capacity but does not provide counterfactual user outcomes.” Then: “Capacity is also part of the decision. I would replay candidate routing policies against historical token traces to predict per-model prefill, decode, KV and peak load before deployment. Online experiments must account for shared-fleet interference because a treatment router that sends more traffic to the frontier model can worsen latency for control users.” Finally: “I would monitor route share, calibration, task success, cost, marginal value of frontier tokens, exploration support and effective sample size. High-value small→frontier escalations become distillation data, creating a flywheel where the router identifies capability gaps, post-training improves the cheaper model, and the router is recalibrated. The objective is not minimizing model cost; it is maximizing verified product utility per unit of constrained inference capacity.”

That is the target.

**What separates a senior answer.** A medium answer says: “Train a classifier to decide easy versus hard prompts and send hard ones to GPT's larger model.” A senior answer recognizes that model and reasoning budget form a joint action; quality, cost and latency are conditional rather than globally ordered; hard policy constraints must precede learned routing; cascade economics include verifier and escalation cost; routing creates selective labels because only the chosen model's production outcome is observed; propensity logging and safe exploration are required for support; shadow traffic does not create counterfactual user outcomes; shared inference capacity creates experiment interference; model versions and router versions are a coupled release unit; and escalation data can be used to distill capability back into cheaper models. That is the system-design level to target.

### Expert check: Mock 5 (online routing)

**The break-even point of a cascade.** The mock's cascade costs $1+0.5+10q$ against 10 for the frontier model alone, so it pays only while the escalation fraction $q$ stays below 0.85. At $q=0.5$ it still saves 35%; at $q=0.9$ it costs 5% more than not routing. The router's value therefore depends on the share of traffic the small model can finish, which drifts with the product mix. The escalation rate is a monitored quantity with an alert, not a configuration constant. Chapter 88 ("Routing and cascades: the cost–accuracy frontier") derives the accuracy–cost frontier of a calibrated router, and the off-policy evaluation of a new router needs the logged propensities and effective sample size discussed in the mock.

**Rubric: what fails the bar.** A candidate fails who routes on the small model's self-reported confidence, evaluates the router offline on traffic it never explored, ignores the asymmetric cost of misrouting hard or risky requests, or does not monitor the escalation rate. A candidate passes who defines the routing utility, calibrates the router, logs propensities with some exploration, and states where the cascade stops paying.

### Size a router when the harder requests get more common

The service receives 1,000 requests per second. It has a fast model and a larger model. On a held-out test of ordinary requests, their success rates are 94% and 95%. On difficult requests, the rates are 65% and 85%. Assume both rates apply to the requests you route, that each success has equal value, and that routing a request only affects that request. The larger route can accept at most 100 requests per second at the required deadline.

When difficult requests arrive at 80 per second, send those 80 to the larger model first. The expected gain is $80(0.85-0.65)=16$ additional successes per second. Use the remaining 20 slots for ordinary requests if doing so meets the budget. That adds $20(0.95-0.94)=0.2$ successes per second. The calculation compares improvement, rather than the larger model's success rate alone.

Now suppose difficult traffic doubles to 160 per second and total traffic stays fixed. If you choose 100 of the difficult requests at random for the larger route, the remaining 60 use the fast route. Their expected combined success is $100(0.85)+60(0.65)=124$ per second, or $`124/160=77.5\%`$. A classifier that routes only cases likely to benefit may do better, but its estimated gains need held-out validation. During a ramp, log the requested route, the route that actually served the response, and the reason for any fallback.

```python
from fractions import Fraction

expected_successes = 100 * Fraction("0.85") + 60 * Fraction("0.65")
assert expected_successes == 124
assert expected_successes / 160 == Fraction("0.775")
```

## Mock 6: Design the End-to-End Model Release Architecture From Post-Training Checkpoint to Global Production

> **What this mock combines.** This mock handles the difficult cases where the checkpoint is good but the serving bundle is bad, where a quantized/runtime variant changes behavior, where a model passes offline eval but destabilizes agent tools, where fleet capacity cannot sustain the intended routing mix, and where model, prompt, tool schema, router, runtime, and safety policy must be released as one coherent versioned system.

Assume the interviewer asks: “Design the release system that takes a frontier post-training checkpoint and safely deploys it into global production. The model may be used for chat, API traffic, coding agents, tool use, and reasoning. The release must validate quality, safety, agent behavior, serving performance, capacity, and rollback before full deployment.” This is not:

**checkpoint → production**

The actual release unit is much larger:

**Model + Tokenizer + Runtime + Quantization + Prompt + ToolSchemas + Router + SafetyPolicy + ServingConfig**

A good checkpoint can still produce a bad production release if any of those surrounding components are wrong. The core mental model is:

**Research artifact → Production artifact → Validated system → Progressive rollout**

**Start by defining the release artifact.** I would begin: “I would never release an abstract checkpoint. I would create an immutable release manifest that binds model weights to tokenizer, runtime, quantization, inference topology, system prompts, tool schemas, safety policies, router configuration, and evaluation results.” Define:

```math
R= ( W, T, \mathrm{Runtime}, Q, P, \mathrm{Tools}, \mathrm{Safety}, \mathrm{Router}, \mathrm{ServingConfig} )
```

Two deployments with same W but different runtime or quantization are different releases. This is one of the most important points.

**Why checkpoint identity is insufficient.** Suppose model weights unchanged. But serving changes: BF16 → INT4. Attention kernel changes. Tokenizer config changes. Tool schema changes. System prompt changes. Any one can alter behavior. Therefore:

**production behavior is a property of the full bundle, not weights alone.**

**High-level release pipeline.**

```text
Post-training checkpoint
        |
        v
Artifact validation
        |
        v
Serving build / compilation
        |
        v
Automated qualification
   /       |        \
quality   safety   performance
   \       |        /
        release gate
             |
             v
        Shadow serving
             |
             v
         Canary pool
             |
             v
          A/B test
             |
             v
       Progressive ramp
             |
             v
       Global production
             |
             v
      Continuous monitoring
             |
             +----> rollback
```

Each stage should have explicit promotion criteria.

**Artifact validation.** Before expensive evals: verify: weight shard checksums, architecture metadata, tokenizer compatibility, runtime loadability, tool schema compatibility, model config. Basic smoke tests. If model cannot load consistently: do not launch full qualification.

**Serving build stage.** Training checkpoint may not be production-ready. Serving pipeline may: merge adapters, convert formats, quantize, shard, compile kernels, generate speculative-decoding artifacts. Each conversion creates another artifact. Store lineage:

```math
\mathrm{Checkpoint} \rightarrow \mathrm{ServingArtifact}
```

Never lose traceability.

**Quantization is part of release qualification.** Suppose BF16 model passes all evals. INT4 serving artifact is cheaper. You cannot assume quality transfers. Run: reasoning, coding, long context, tool use, safety on actual INT4 artifact. Quantization may affect narrow capabilities disproportionately.

**Runtime equivalence tests.** For a fixed input set: compare reference implementation and serving runtime. Measure: logit differences, token output differences, numerical stability. Exact equality is not always required. But large divergence can signal kernel/runtime bug. This catches issues before behavioral eval.

**Tiny deterministic sentinel set.** Maintain prompts with known expected properties: basic generation, tool syntax, multilingual, long context, structured outputs. Run every build. This is analogous to unit tests. A frontier model release should have unit tests too.

**Qualification layers.** I would divide into $`L_0: \mathrm{Artifact}~\mathrm{integrity}`$ $`L_1: \mathrm{Capability}~\mathrm{regression}`$ $L_2: \mathrm{Safety}/\mathrm{security}$ $`L_3: \mathrm{Agent}/\mathrm{system}~\mathrm{eval}`$ $`L_4: \mathrm{Serving}~\mathrm{performance}`$ $`L_5: \mathrm{Capacity}/\mathrm{failure}~\mathrm{validation}`$.
Promotion requires all hard gates.

**Capability regression.** Compare against: current production model. Metrics by: reasoning, coding, math, multilingual, vision, long context, instruction following. Do not ask: “Is candidate better overall?” Ask:

```math
\Delta_m = \mathrm{Metric}_m(\mathrm{candidate})-\mathrm{Metric}_m(\mathrm{prod})
```

Then use non-inferiority thresholds.

**Non-inferiority gates.** For protected capability:

```math
\mathrm{Metric}(\mathrm{candidate}) \ge \mathrm{Metric}(\mathrm{prod})-\delta
```

Example: coding regression tolerance: $`\delta=0.5\%`$. Safety: perhaps essentially zero tolerance for certain failures. Different dimensions have different budgets.

**Hard gate versus weighted average.** Candidate: +5% reasoning. -20% tool correctness. A weighted average may still look positive. That does not make it safe to deploy as agent model. Some dimensions are constraints: $\mathrm{ToolSuccess}\ge\tau$. This is one of the core release-governance principles.

**Agent/system evaluation.** For a model used in agents, evaluate full harness: model, system prompt, tools, environment, runtime. Metrics: task success, tool selection, argument correctness, steps, tokens, recovery behavior. A model can have higher benchmark reasoning and still be worse agent.

**Tool schema compatibility.** Suppose new model tends to emit: \{"repo":"foo"\} while tool expects: \{"repository":"foo"\} The model may be excellent generally but unusable operationally. Constrained decoding helps syntax, not semantic argument quality. Therefore tool-level regression suite is mandatory.

**Agent trajectory regressions.** Check not only final pass rate. Also: more loops, more unnecessary tool calls, longer trajectories, higher cost. A candidate may preserve success but increase: Cost/task by 2×. That matters.

**Safety/security qualification.** Include: unsafe compliance, false refusals, prompt injection, tool misuse, data exfiltration, cross-tenant isolation tests, privilege escalation. For agents, distinguish: unsafe proposal from: unsafe execution. The system should block unauthorized execution even if model proposes it.

**Model safety and system safety are different.** A model may occasionally propose dangerous action. System policy denies it. That is different from: system actually executing it. Evaluation should measure both. Useful metrics: unsafe proposal rate, blocked unsafe execution rate, actual unsafe execution rate. The last one should be near zero for hard boundaries.

**Serving performance qualification.** Use production-like traffic distribution. Measure: TTFT, TPOT, goodput, memory, KV occupancy, batch efficiency, power, cost. Not one synthetic 2K prompt. Use real distributions: short chat, agent, long context, deep reasoning.

**Model behavior changes serving performance.** New model may generate: 30% more tokens. Even if TPOT identical: capacity drops. Reasoning model may use much longer outputs. Therefore performance qualification must include actual output distribution.

**End-to-end capacity demand.** Suppose production: $Q=100K \mathrm{req}/s$. Old average output: 300. New: 390. Decode demand rises: $30M \rightarrow 39M$ tokens/s. That is 30% more decode capacity. Model quality improvement may be impossible to launch fleet-wide immediately.

**Capacity gate.** Before rollout compute: expected prefill tokens/s, decode tokens/s, KV concurrency, GPU count, regional headroom. The release gate should answer:

**Can we safely serve the intended traffic mix?**

Not merely: does the model work?

**Router interaction.** If new model becomes default: routing shares change. If only used for hard prompts: need estimate those volumes. Evaluate release together with router. A capacity-safe model under 5% traffic may not be safe at 80%.

**Capacity replay.** Take historical traffic traces. Replay through: new router + model-output estimates. Estimate: peak prefill, peak decode, KV, regional demand. This is highly valuable before online rollout.

**Long-context tail.** Average capacity may fit. But new model could attract more long-context use. Check p95/p99 context demand. Capacity planning should use token-weighted tails.

**Failure-mode qualification.** Test: GPU loss, replica crash, region degradation, tool outage, grader outage, cache loss, model-server restart. A model release can alter recovery behavior. For example larger model may take 3× longer to reload. That affects availability.

**Load time.** If model artifact: 500GB and effective load bandwidth: 10GB/s, one replica needs 50s minimum before initialization. At hundreds of replicas: artifact distribution itself can become rollout bottleneck. Prewarm before traffic.

**Deployment should be additive first.** Do not replace production pool in place. Create new pool: $`\mathrm{Pool}_{\mathrm{candidate}}`$. Warm. Validate. Send small traffic. Keep: $`\mathrm{Pool}_{\mathrm{current}}`$ available. This enables rapid rollback.

**Shadow serving.** Candidate sees copies of real requests where allowed. No user-visible result. Useful for: latency, failure rates, output distribution, tool-call proposals. But shadows have limits. They do not reveal: actual user satisfaction. For agents, side-effecting actions must be simulated or read-only.

**Shadow model output can be graded.** For ordinary requests: production model answer and candidate answer. Independent grader/human can compare. This provides production-distribution eval before user exposure. But shadow traffic still does not capture behavioral effects of actual user interaction.

**Shadow capacity planning.** Shadowing itself can double inference load. Do not mirror 100% if fleet cannot afford it. Sample strategically: high-value task slices, new capabilities, failure-prone categories. Shadow execution must be budgeted.

**Canary stage.** Send perhaps 0.1%-1% eligible real traffic. Monitor: quality, latency, errors, safety, cost. Canary traffic should be representative enough to catch real issues. May oversample risky segments.

**Model canary versus user canary.** Two strategies: random request-level. User/session-level. For conversational consistency, session/user-level is often cleaner. One user should not bounce models every turn unintentionally.

**Agent canary.** For long tasks, canary metrics mature slowly. Use early indicators: tool parse failures, loop frequency, cost, timeouts, safety blocks. Final task success may take hours. Do not wait for full outcome before observing operational anomalies.

**Canary rollback triggers.** Predefine thresholds: p99 TTFT +20%. tool error +2%. unsafe execution >0. task success -3%. Do not invent thresholds after seeing data. This prevents rationalizing a bad candidate.

**Automated rollback.** If hard gate breached: router stops sending new traffic. Existing requests finish or migrate according to policy. Old pool absorbs traffic. Rollback should take minutes, not require rebuilding model. That requires spare old capacity.

**Warm rollback capacity.** If candidate reaches: 100% ] and old fleet fully decommissioned: rollback could take hours. Keep some warm/quickly recoverable previous capacity through soak period. This costs money but buys safety.

**Progressive ramp.** Example:

```math
1\text{ percent} \rightarrow 5\text{ percent} \rightarrow 25\text{ percent} \rightarrow 50\text{ percent} \rightarrow 100\text{ percent}
```

At each stage evaluate: SLO, quality, safety, capacity. Larger models may require regional staged deployment rather than simple percentage.

**Regional ramp.** Start in: low-risk/internal region. Then selected markets. Then global. But region traffic distribution differs. A model good in English-heavy region may regress multilingual regions. Need per-region capability checks.

**Data residency and model availability.** Some model variants may not be available in all regions immediately. Router must respect region capability map. Do not accidentally route residency-constrained tenant cross-region just to reach candidate.

**A/B testing.** Canary verifies basic safety/health. A/B measures product utility. Metrics: task success, human preference, engagement where appropriate, latency, cost, retention, false refusals, agent completion. Release should not be based only on offline benchmark gains.

**Correct randomization unit.** For chat: user/session. For agent tasks: task/session. Avoid per-turn assignment if it creates mixed-model conversations. Experiment design matters.

**Capacity interference in A/B.** Candidate may use more compute. This worsens shared fleet latency for control. Naïve A/B becomes contaminated. Potential: capacity partition, reserved pools, adjustment. This is treated in the routing mock (Chapter 135, Mock 5). Release testing must account for it.

**Product quality versus benchmark quality.** Candidate may win reasoning benchmark. But users prefer current model because candidate is: too verbose, more hesitant, slower. Offline eval justifies online experiment. It does not replace it.

**Serving bundle can be worse than checkpoint.** Suppose BF16 research checkpoint: great. INT4 serving build: coding -5%. This is a production-release failure. Do not blame underlying model. Release pipeline should identify stage:

```math
\mathrm{ResearchModel} \rightarrow \mathrm{ServingBuild}
```

where regression entered.

**2×2 comparison.** Useful isolation: Current checkpoint + current runtime. Candidate checkpoint + current runtime. Candidate checkpoint + new runtime. Current checkpoint + new runtime. This distinguishes: model regression from: runtime regression. Same idea as frozen-context RAG debugging.

**Tokenizer mismatch.** A serving artifact accidentally uses wrong tokenizer version. Symptoms: quality collapse, latency/output-length shift. Basic manifest validation should prevent. This is why tokenizer is part of release artifact.

**Prompt/harness changes.** If system prompt changes simultaneously with model: harder to attribute outcomes. Prefer one major variable at a time where possible. If coupled release required: evaluate full bundle and maintain component ablations offline.

**Tool schema migration.** Old model expects schema v1. New tool service v2. Need compatibility contract. Could support: v1 + v2 during transition. Breaking model/tool schema coupling can silently destroy agents.

**Feature flags.** New behavior can be gated: new tool, new reasoning mode, new model. Feature flags allow partial rollback without reverting whole stack. But too many independent flags create configuration explosion. Version coherent bundles.

**Release manifest example.** Conceptually: release_id: r2026_09_15_04 model: m-42 tokenizer: tok-7 runtime: rt-19 quantization: fp8-v3 system_prompt: p-103 tools: toolschema-28 router: router-11 safety_policy: safe-36 serving_topology: tp8-pd-v2 Every production response can be traced to release ID.

**Observability after launch.** Monitor: quality proxies, latency, token lengths, tool errors, safety, routing shares, cost, user feedback. Slice by: region, language, task type, context length, model mode. Global average can hide severe localized regression.

**Post-release delayed quality.** Some outcomes mature later. Coding: user merges/reverts later. Agent: task success may be determined after hours. Safety incidents may be rare. Therefore keep candidate under extended monitoring even after 100% ramp.

**Soak period.** Full production for: days while previous model remains recoverable. Look for: memory leaks, rare failures, long-horizon behavior, capacity tails. Short canary cannot reveal everything.

**Production eval sampling.** Continuously sample governed production interactions for: automated eval, human review, system-level replay where policy permits. This detects distribution drift. Do not rely forever on pre-release benchmarks.

**Hidden online probes.** You can send synthetic sentinel traffic through production stack. Known expected behaviors. These detect: runtime, router, tool, safety regressions. Because they exercise full path, they are valuable.

**Synthetic canary requests.** Examples: known long-context retrieval. known tool call. known refusal. known multilingual response. If production suddenly fails: incident before users report. This is full-stack health monitoring.

**Online release health score.** Not one scalar for decision-making, but dashboard can summarize: capability, safety, latency, capacity, reliability. Hard violations override overall score.

**Incident: quality drops immediately after ramp, model eval healthy.** Suspect: serving/runtime, prompt, router, tool schemas, quantization. Compare shadow BF16/reference runtime. Use release manifest to localize. Do not retrain model first.

**Incident: latency only worsens after 25% traffic.** Likely capacity threshold. Maybe batch efficiency collapses or KV pressure. Offline single-replica benchmarks were insufficient. Inspect: queue, KV occupancy, batch size, regional capacity.

**Incident: cost unexpectedly doubles.** Possible: output length shift, router sends more frontier traffic, speculative decoding acceptance collapse, cache hit rate drop. Need decomposed cost metrics.

**Incident: agent tasks loop more but chat benchmarks improve.** Model/harness mismatch. Check: tool-use eval, trajectory length, tool arguments. Could require agent-specific prompt/post-training. Do not infer agent quality from general reasoning score.

**Incident: safety false refusals rise.** Maybe: model behavior, new safety prompt, policy classifier. A/B component. Track refusal cause: model-native, system filter, tool policy. Without attribution, cannot fix.

**Incident: one language regresses.** Possible tokenizer/runtime/quantization issue. Or model itself. Regional slice catches. Global score may barely move. Protected multilingual gates matter.

**Incident: output tokens +40%.** Potential: post-training verbosity, reasoning budget default changed. Capacity and cost impact immediate. Quality may be unchanged. Need rollback/retune. Output-length distribution should be a release metric.

**Incident: candidate passes offline but production users dislike it.** Offline evaluator mismatch. Human/user utility differs. Inspect examples. Update eval suite. Production incidents should become new regression tests. This closes:

```math
\mathrm{Production} \rightarrow \mathrm{Evaluation} \rightarrow \mathrm{FutureRelease}
```

**Incident: serving process memory grows over hours.** Potential: KV leak, allocator fragmentation, cache leak. Soak test should catch. Drain/recycle replicas. Fix runtime. Again, checkpoint may be perfectly fine.

**Capacity failover test.** Before full deployment: simulate region loss. Can remaining regions absorb traffic? If not: release has insufficient resilience. A model that requires much more compute may reduce fault tolerance. This is often overlooked.

**N+1 requirement.** Suppose 3 regions each handle: 40% of global load. Total normal capacity: 120%. Lose one: remaining 80% cannot serve 100%. Need either: more headroom, degraded routing, lower model tier fallback. Plan explicitly.

**Model size can alter availability architecture.** New model requires: 2× GPUs/request. Maybe previous N+1 scheme no longer works. Release decision must include infrastructure feasibility. Quality improvement cannot be considered independently from HA.

**Region-specific fallback.** On failover: low-risk traffic → smaller model. high-risk/fixed-model traffic → queue. This may preserve overall service. But fallback behavior must be prevalidated. Never invent during outage.

**Deployment control plane.** Stores: release states, traffic percentages, regions, rollback target. Should be highly available. But serving replicas should continue existing sessions if control plane temporarily unavailable. Again separate control and data planes.

**Promotion states.** Example BUILT QUALIFIED SHADOW CANARY EXPERIMENT RAMPING PRODUCTION $\text{ROLLED-BACK}$.
Each transition requires policy. No ad hoc manual skip unless audited emergency.

**Separation of duties.** Research team proposes. Eval/security systems produce results. Release owner approves. Critical overrides audited. Avoid one person both creating and silently bypassing failed safety gate. This is release governance, not bureaucracy for its own sake.

**Automated versus human approval.** Automate: artifact integrity, performance, standard eval gates. Human review: novel safety concerns, major behavior changes, exceptions. Do not require human click for every routine build if gates are robust.

**Exception process.** Sometimes candidate fails one metric but still worth limited launch. Document: metric, impact, reason, mitigation, scope, owner, expiry. Do not silently waive. Temporary exceptions should expire.

**Model card / release card.** Internally record: known strengths, regressions, supported modes, unsupported modes, capacity assumptions, safety status. This helps downstream teams use model correctly.

**Compatibility matrix.** Model release must specify: supported tools, context lengths, regions, quantizations, agent runtimes. Avoid relying on tribal knowledge.

**Automated dependency check.** Before deployment: ensure required tool schema/service exists in target region. If not: block. A model that expects tool v5 cannot launch where only v4 exists.

**Rollout orchestration at large fleet scale.** Do not restart all replicas simultaneously. Rolling deploy. Maintain service capacity. But loading large model consumes network/storage. Rate-limit artifact distribution. Use regional caches.

**Artifact distribution storm.** Suppose: 1000 replicas each need: 500GB. Naïve central download: 500TB. Use: regional peer/cache distribution. Stage ahead of cutover. Model deployment is a large data-distribution problem.

**Prewarm compiled kernels.** Before traffic: compile/warm kernels for common shapes. Otherwise first users pay compilation latency. Warm: 2K, 8K, 32K, long-context shapes. This matters especially for dynamic-shape runtimes.

**Cache behavior after deployment.** New model invalidates: prefix caches, KV, compiled artifacts. Cold-cache period can temporarily increase latency. Canary should include realistic cold-start behavior. Do not judge capacity only after hours of warm steady state.

**Router cache invalidation.** If routing quality estimates reference old model: new model release must invalidate/recalibrate. Otherwise router may under/overuse it. Again, model and router are coupled.

**Release economics.** Suppose candidate gives: +2% quality but: +50% inference cost. Maybe acceptable for high-value tasks only. Release could be partial: router sends difficult requests to candidate. A new checkpoint need not become universal default.

**Partial deployment as a product strategy.** Use: $M_{\mathrm{old}}$ for easy. $M_{\mathrm{new}}$ for hard. This can capture capability gain under capacity budget. Release and routing design interact. The "winner" need not replace everything.

**Cost–quality Pareto frontier.** For each serving config: BF16, FP8, INT8, different reasoning budgets. Plot: (Quality, Cost, Latency). Choose operating points by product tier. One checkpoint can produce multiple serving SKUs. But each SKU needs qualification.

**Multiple serving variants.** Maybe: fast variant. standard. deep-reasoning. All based on same weights but different: quantization, budget, runtime. Treat each as distinct release target. Do not assume common eval results.

**Release rollback granularity.** Maybe problem is: router threshold. No need revert model. Or: quantization. Swap serving artifact. Or: tool schema. Feature flag. Architecture should allow targeted rollback while preserving coherent compatibility.

**But avoid configuration combinatorial explosion.** If model×prompt×router×tools can vary arbitrarily: impossible to test every combination. Define supported bundles. Strongly version and limit combinations. This is an important operational discipline.

**Release matrix.** Example supported: $R_1=(M1,P1,T1,Q1)$ $R_2=(M2,P2,T2,Q2)$.
Not all cross-products. This keeps evaluation tractable.

**Performance regressions from safer configuration.** Suppose new safety filtering adds: 50ms per call. At 100K QPS, substantial. Measure. Safety remains required, but architecture may need optimization. Never bypass to recover latency.

**Product-specific release gates.** Chat: helpfulness, false refusal, latency. Coding agent: repo success, tool accuracy, cost/task. API: schema consistency, throughput. One model release may need different qualification per product. Do not assume one benchmark suite suffices globally.

**Shared core plus product-specific overlays.** Architecture: core model qualification. Then: product harness qualification. This avoids duplicating all tests while preserving system-specific correctness.

**Regression ownership.** When gate fails: route to component owner: model, runtime, tool, router, safety. Automatic attribution where possible. This speeds iteration. A failed release should produce actionable diagnostics, not "quality down."

**Release dashboard.** Show: candidate vs production, confidence intervals, hard gate status, latency/cost, capacity projection, regional readiness, known issues. Decision-maker should understand release risk quickly.

**Confidence matters.** A +0.2% benchmark improvement with ±0.8% CI is not evidence. A -0.3% critical regression with ±0.1% may matter. Release system should report uncertainty. Do not reduce metrics to green arrows without statistical context.

**Production rollback test.** Practice rollback before launch. Verify: old artifacts still available, router switch works, sessions recover, capacity sufficient. Untested rollback is not a rollback plan.

**Game day.** Simulate: candidate region crash, tool incompatibility, router bug, latency explosion. Measure: detection, traffic drain, rollback time. Operational readiness is part of release confidence.

**Rollback SLO.** Example: critical issue detection → candidate traffic <1% within: 5min. Exact value product-dependent. But define objective. Fast rollback can justify more aggressive experimentation.

**Postmortem feedback.** Every release incident should produce: new sentinel, new eval, new monitor, new guardrail. Release system should continuously get harder to break. This creates institutional learning.

**Strong 5-minute OpenAI-style answer.** A strong answer would sound like: “I would treat the production release as an immutable system bundle, not a checkpoint. The release manifest binds weights, tokenizer, serving runtime, quantization, prompt, tool schemas, router, safety policy and topology. The first stage validates artifact integrity and serving conversion, because a good research checkpoint can be broken by quantization, a tokenizer mismatch or a runtime kernel.” Then: “Qualification proceeds through capability regression, safety/security, agent/tool evals, serving-performance tests and capacity simulation. Hard constraints are separate from weighted quality—for example, a reasoning gain cannot compensate for a critical tool or cross-tenant failure. I evaluate the actual production artifact, including quantization and runtime, on production-like prompt/output distributions rather than only the BF16 research model.” Then: “Before traffic I replay historical demand through the new model/router to estimate prefill, decode, KV and regional failover capacity. The candidate is then shadowed, canaried and progressively ramped, while the old pool remains warm for rollback. For agents I monitor early trajectory signals such as tool errors, loops and cost because final task success matures slowly.” Then: “Every response is traceable to a release ID, and online monitoring is sliced by region, language, task type and product. If quality drops with a healthy research checkpoint, I can compare checkpoint/runtime/quantization combinations to isolate whether the model or serving bundle caused the regression. Rollback triggers and thresholds are predefined, and rollback itself is tested before launch.” Finally: “The decision criterion is not ‘candidate benchmark score is higher.’ It is that the complete system passes hard safety and compatibility gates, improves product utility with acceptable uncertainty, fits the intended capacity envelope, survives regional failure, and can be rapidly rolled back.”

That is the target.

**What separates a senior answer.** A medium answer says: “Run offline evals, canary the model, A/B test it, and rollback if metrics worsen.” A senior answer recognizes that the release artifact is the full model/runtime/harness bundle; quantization and kernels require independent behavioral qualification; output-length shifts can invalidate capacity planning even with unchanged TPOT; model and router releases are coupled; canarying long-running agents requires leading operational metrics; regional failover capacity can make a higher-quality model operationally undeployable; rollback requires warm old capacity and must itself be tested; and a production regression should be localized across checkpoint, runtime, prompt, tools, router, and policy rather than automatically blamed on the model.

### Expert check: Mock 6 (release architecture)

**What a canary can detect at frontier traffic.** The mock's staged release is sound. Its statistics depend on traffic. With 100 million conversations a day and a harmful-output rate of $10^{-5}$ per conversation, a 1% canary sees about 10 such events a day. A one-sided Poisson test detects a doubling within a day, but a 20% increase only after 18 days. At a 0.1% canary these become 10 and 174 days. Small regressions in rare behaviour are therefore found by targeted offline evaluation and red-teaming before release, not by the canary; the canary catches large regressions and operational failures (Chapter 76, "Canary statistics and the exposure of a bad release"). The mock's capacity point carries over. A 30% longer average output is a 30% larger decode fleet, so verbosity is a release gate in its own right.

**Rubric: what fails the bar.** A candidate fails who treats the checkpoint as the release unit (rather than checkpoint, runtime, quantization, prompt and policy), skips non-inferiority gates, cannot roll back within minutes, or expects a small canary to reveal rare safety regressions. A candidate passes who versions the release bundle, defines gates before results, sizes canaries by what they must detect, and plans the capacity change of a new model before rollout.

### Follow-up on two rollout schedulers

On identical tasks, scheduler A produces 100 completions per accelerator-hour, 80 get usable verdicts and 60 pass. Scheduler B produces 140 completions per accelerator-hour, 90 get usable verdicts and 55 pass. Among completions, A passes 60% and B about 39%, counting unavailable verdicts as unresolved rather than proven failures. If the learner uses all reliably graded completions, B supplies ten additional graded trajectories per hour, but it supplies fewer verified successes. Check why verdicts are missing and whether the mix of tasks changed. A comparison of token throughput cannot answer whether extra compute produced a better training signal.

## Laboratory: the numbers in the expert checks

The laboratory recomputes the numbers of the six expert checks: the task-difficulty distribution implied by a pass@1 of 0.2 and a best-of-16 of 0.70 and its group signal, sandbox memory under suspension, KV-bound concurrency for long reasoning traces, the precision ceiling of an imperfect grader and the audit size that bounds its error, the cost of a routing cascade, and canary detection times at frontier traffic. It runs on a CPU in under a second.

```python
# Laboratory: the numbers behind the expert checks of the OpenAI-style mocks (ML Chapters 36, 44; Chapters 76, 88, 89, 91, 92).
import math, numpy as np
from scipy import stats, optimize, special
m135_rng = np.random.default_rng(13501)
# Mock 1. A task pool with pass@1 = 0.2 and best-of-16 = 0.70: a Beta(a, b) difficulty distribution with mean 0.2.
def m135_passk(a, b, k):
    return 1 - np.exp(special.betaln(a, b + k) - special.betaln(a, b))       # 1 - E[(1-p)^k] for p ~ Beta(a, b)
a = optimize.brentq(lambda a: m135_passk(a, 4 * a, 16) - 0.70, 0.01, 10); b = 4 * a
print(f"Mock 1: Beta({a:.3f}, {b:.3f}) has mean 0.20 and pass@16 {m135_passk(a, b, 16):.3f} (independence would give {1 - 0.8 ** 16:.3f}); "
      f"pass@64 {m135_passk(a, b, 64):.3f}; share of tasks with p < 0.01: {stats.beta.cdf(0.01, a, b):.2f}")
G = 16
q = 1 - np.exp(special.betaln(a + G, b) - special.betaln(a, b)) - np.exp(special.betaln(a, b + G) - special.betaln(a, b))
print(f"Mock 1: with groups of {G}, P(group has mixed rewards) = {q:.3f}; prompts sampled per informative prompt {1 / q:.2f}")
# Mock 2. Sandbox memory with suspension.
for active in (1.0, 0.25, 0.1):
    print(f"Mock 2: 200K sessions x 8 GB with {active:.0%} resident: {200e3 * 8 * active / 1e3:,.0f} TB of RAM")
print(f"Mock 2: restoring an 8 GB snapshot at 2 GB/s takes {8 / 2:.0f} s; the agent's per-step success 0.999 over 1,000 steps: {0.999 ** 1000:.3f}")
# Mock 3. KV-bound concurrency for long reasoning traces: 120B model, 384 KiB/token, 8 x 80 GB node.
kv_tok = 393_216
for wbytes, label in ((240e9, "BF16"), (120e9, "FP8")):
    free = 8 * 80e9 * 0.9 - wbytes
    for ctx in (8_192, 32_768):
        print(f"Mock 3: {label} weights, {ctx:,}-token sequences: {free / (ctx * kv_tok):.0f} concurrent sequences per node "
              f"(KV {ctx * kv_tok / 2 ** 30:.1f} GiB each)")
print(f"Mock 3: with FP8 KV the 32K figure doubles to {2 * (8 * 80e9 * 0.9 - 120e9) / (32_768 * kv_tok):.0f}")
# Mock 4. An imperfect grader: what best-of-n can reach, and how many audits bound its false-pass rate.
p, acc, fp = 0.2, 0.95, 0.05                                     # true success, grader accepts correct w.p. acc, wrong w.p. fp
print(f"Mock 4: precision ceiling of best-of-n selection p*acc/(p*acc + (1-p)*fp) = {p * acc / (p * acc + (1 - p) * fp):.3f}")
for n_aud in (300, 600, 3000):
    print(f"Mock 4: zero false passes in {n_aud} audited failures bounds the false-pass rate below {-math.log(0.05) / n_aud:.4f} (95%)")
# Mock 5. Cascade cost: cheap model 1, verifier 0.5, frontier 10; escalation fraction q.
for qq in (0.2, 0.5, 0.85, 0.9):
    print(f"Mock 5: escalation {qq:.2f}: expected cost {1 + 0.5 + qq * 10:.2f} vs 10 for frontier-only")
print(f"Mock 5: break-even escalation fraction (10 - 1.5)/10 = {(10 - 1.5) / 10:.2f}")
# Mock 6. Canary for a rare safety regression: 1e-5 harmful outputs per conversation, 1% of 1e8 conversations/day.
def m135_days(rate, per_day, ratio, alpha=0.05, power=0.8):
    for d in range(1, 1000):
        mu = rate * per_day * d; k = int(stats.poisson.isf(alpha, mu)) + 1
        if stats.poisson.sf(k - 1, ratio * mu) >= power: return d
for frac in (0.01, 0.001):
    print(f"Mock 6: canary at {frac:.1%} of 1e8 conversations/day, base rate 1e-5: doubling detected in {m135_days(1e-5, 1e8 * frac, 2)} day(s); "
          f"a 1.2x increase in {m135_days(1e-5, 1e8 * frac, 1.2)} days")
```

**Measured output.** A Beta(0.544, 2.176) task pool has mean 0.20 and pass@16 0.700 (independence: 0.972), pass@64 0.852, and 13% of tasks with $p<0.01$; groups of 16 have mixed rewards with probability 0.698, so 1.43 prompts are sampled per informative one. Sandbox memory is 1,600, 400 and 160 TB at 100%, 25% and 10% residency, and an 8 GB restore takes 4 s. A node holds 104 (BF16 weights) or 142 (FP8) sequences of 8,192 tokens and 26 or 35 of 32,768 tokens, 71 with an FP8 KV cache. The grader's precision ceiling is 0.826; zero false passes in 300, 600 and 3,000 audits bound the false-pass rate below 0.0100, 0.0050 and 0.0010. The cascade costs 3.50, 6.50, 10.00 and 10.50 at escalation 0.2, 0.5, 0.85 and 0.9, with break-even at 0.85. A 1% canary detects a doubling of a $10^{-5}$ event rate in 1 day and a 20% increase in 18 days; a 0.1% canary needs 10 and 174 days.

## Fundamentals and follow-up

### Frontier-model release evaluation

**Fundamentals.** A new model improves average score from 0.72 to 0.75. What is the absolute gain?

**Follow-up.** One safety-critical evaluation slice declines sharply while the aggregate improves. Design a release decision.

### Worked solutions

**Fundamentals.** It gains 0.03 metric units. This aggregate describes the evaluated mix of tasks.

**Follow-up.** Predefine slice-specific metrics, sample sizes and a gate tied to the deployment risk. Replicate the slice regression with matched prompts, use paired uncertainty and inspect common failures. Hold broad rollout if the candidate violates a critical gate. A scoped shadow test can collect evidence while preserving the gate for live decisions.
