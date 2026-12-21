# Integrated mocks II: robot learning, global inference and a training-run incident

A robot has to keep responding to its surroundings, an inference service has to admit and finish live requests, and a training run has to recover after losing a worker. For each case, first name the part of the system that owns the state and the evidence you would keep if it failed.

The cases below let you practise following that failure through the entire system, from the first symptom to the decision about whether to resume, reroute or wait.

| Mock | Prompt | Related chapters |
|---|---|---|
| Integrated 5 | Vision-language-action model and training platform for 10,000 robots | Chapters 26, 30, 94 |
| Integrated 6 | Design and debug a global inference platform | Chapters 44, 76, 89 |
| Integrated 7 | A 100B training run: loss spike, MFU collapse and NCCL timeouts | Chapters 40–43, 77, 98 |

The practice routine of Chapter 130 applies. For the incident mock, practise the first five minutes separately: what you preserve, what you measure, and which two hypotheses you test first.

## Integrated Mock 5: Design a Vision-Language-Action Model and Training Platform for 10,000 Robots

> **Interview prompt.** Design a vision-language-action model and the training platform for a fleet of 10,000 robots using both real and simulated trajectories.

> **What this mock combines.** This mock combines multimodal data ingestion, timestamp alignment, teleoperation, simulation, action chunking, behavior cloning, offline/online RL, world models, real-time inference constraints, safety controllers, edge/cloud serving, fleet data selection, actor–learner infrastructure, sim-to-real transfer, canary deployment, and failure recovery into one design.

Assume the interviewer asks: “Design a system that trains a general-purpose vision-language-action model using data from 10,000 physical robots and large-scale simulation. The model should understand natural-language instructions and control several robot embodiments safely.” This is much more than a multimodal-model question. You need to design five coupled systems:

**fleet data → multimodal training → simulation/RL → real-time inference → safety + continual improvement**

The central difficulty is that robotics is closed-loop:

```math
a_t \rightarrow s_{t+1} \rightarrow o_{t+1} \rightarrow a_{t+1}
```

Prediction errors change the future input distribution. An offline model with excellent action MSE can still be a terrible robot controller.

**Start by fixing the control contract.** I would begin the interview with: “Before choosing the model, I want to know the robot control frequency, what actions the learned model is responsible for, which safety constraints are hard-coded, what sensor modalities exist, whether the fleet contains multiple embodiments, and how much inference compute is available onboard.” Assume the following design target. There are 10,000 robots distributed across warehouses and manipulation environments. Each robot has RGB cameras, joint position/velocity, gripper state, force/torque sensing, and optionally depth. Users give natural-language instructions such as: “Pick the blue carton from the second shelf and place it in bin three.” The low-level motor controller operates around: 500-1000Hz. The VLA model cannot realistically close that loop directly. Instead, suppose the learned policy operates around: 5-10Hz and predicts short action chunks or end-effector targets. This distinction is fundamental. A strong opening is: “I would separate semantic visuomotor planning from high-frequency stabilization. The VLA model operates at a few hertz and predicts action chunks or Cartesian targets, while a deterministic low-level controller runs hundreds of times per second and enforces dynamics and safety constraints.” That already prevents one of the most common bad robotics designs.

**The control hierarchy.** A useful architecture is language + vision + robot state $\downarrow$ VLA policy $\downarrow$ $a_{t:t+H}$ $\downarrow$ trajectory / motion controller $\downarrow$ joint controller $\downarrow$ motors. The VLA may output:

```math
\Delta x,\Delta y,\Delta z, \Delta r_x,\Delta r_y,\Delta r_z, g
```

for end-effector displacement and gripper command. The low-level control stack translates that into valid torques. This gives the learned model semantic flexibility without asking it to solve millisecond-scale stability.

**Why action chunks are important.** Suppose model inference takes: 100ms. A one-action-per-forward-pass policy can operate at at most: 10Hz. If we instead predict $a_t,a_{t+1},\dots,a_{t+15}$, we amortize one expensive model call across multiple low-level actions. But executing all 16 open-loop is risky. A better strategy is receding-horizon execution. Predict $H=16$ actions. Execute: $K=4$ of them. Observe the world again. Replan. So:

**action chunking + receding horizon**

gives both computational efficiency and closed-loop correction.

**Hard safety should remain outside the VLA.** Suppose the policy outputs action: $a_t$. A deterministic safety layer computes:

```math
a_t^{\mathrm{safe}} = \Pi_{\mathcal A_{\mathrm{safe}}(s_t)}(a_t)
```

where $\mathcal A_{\mathrm{safe}}(s_t)$ is the set of actions allowed from the current physical state. Constraints might include joint limits, maximum velocity, maximum acceleration, maximum force, collision avoidance, workspace boundaries, and forbidden zones around humans. If no valid action exists:

**safe stop.**

The VLA should never be the final authority on whether a physical action is allowed. This mirrors the secure-agent architecture from the previous mock:

```math
\text{model proposes} \rightarrow \text{deterministic policy validates} \rightarrow \text{system executes}
```

**Define the observation precisely.** At time t, the model might consume:

```math
o_t= ( I_t^{\mathrm{head}}, I_t^{\mathrm{wrist}}, D_t, q_t, \dot q_t, f_t, g_t, l )
```

where I are camera frames, D depth, q joint angles, $\dot q$ velocities, f force/torque, g gripper state, and l language instruction. But these sensors are not sampled at the same rate. For example: camera: 30Hz, proprioception: 200Hz, force: 500Hz, VLA decision: 10Hz. You cannot naively concatenate “sample number 100” from every stream. They must be aligned temporally.

**Timestamp alignment is one of the most important data problems.** Every observation needs capture time: $t_{\mathrm{capture}}$, and often availability time: $t_{\mathrm{available}}$. They are different. A frame captured at 10.000s may only reach the policy at 10.050s. For the action chosen at 10.020s, that frame was not actually available. If the offline training pipeline uses it anyway, you have created temporal leakage. Therefore, when constructing a training example for decision time t:

**include only sensor information that would have been available before t.**

This is robotics' version of point-in-time feature correctness.

**A practical alignment rule.** For action timestamp $t_a$, select the latest camera frame satisfying: $`t^{\mathrm{camera}}_{\mathrm{available}}\le t_a`$. For high-rate proprioception, construct a short window: $q_{t_a-\Delta:t_a}$ and either downsample or encode it temporally. You do not need to duplicate the latest camera frame 20 times just because joint state arrives faster. Use modality-specific temporal encoders. For example $z_{\mathrm{prop}} = f_{\mathrm{prop}} (q_{t-200\mathrm{ms}:t})$. The model sees compact state history rather than every raw sample.

**Fleet data architecture.** At 10,000 robots, raw logging becomes a serious data-engineering problem. Suppose each robot generates compressed video at only 10Mbps. Aggregate: $10,000\times10\mathrm{Mbps} = 100\mathrm{Gbps}$. Per day:

```math
100\mathrm{Gbps} \times86,400s \approx1.08\mathrm{PB}/\mathrm{day}
```

And that excludes depth, proprioception, logs, and multiple cameras. So:

**upload everything forever**

is not a serious architecture.

**Edge logging and selective upload.** Each robot should maintain a local ring buffer. For example 60s of full-resolution multimodal history. Normal successful repetitive operation can be logged at reduced fidelity or sampled. High-value events trigger preservation/upload: failed grasp, human takeover, collision near-miss, OOD event, rare task, unusual force profile, new object, novel scene, successful completion of rare behavior. This produces:

**event-triggered fleet learning.**

You still retain a random sample of ordinary traffic to avoid selection bias. If you upload only failures, you no longer know the true operating distribution. So use two streams:

```math
\text{unbiased random sample} + \text{high-value event sample}
```

**Episode schema.** A robotics trajectory should not just be “video + action.” A robust episode record includes robot embodiment, hardware version, firmware version, camera calibration, sensor calibration, timestamps, task instruction, observations, actions, control mode, policy version, human interventions, safety events, reward/success labels, environment metadata, and provenance. Without these, you cannot answer: “Did grasp success fall because the policy changed or because camera calibration drifted?” Robotics telemetry must combine ML and hardware observability.

**Dataset validation.** Before training, validate temporal monotonicity, missing-frame rate, camera frame rate, calibration version, action ranges, sensor saturation, corrupted video, and episode completeness. For example $|\Delta q|>\Delta q_{\max}$ could indicate corrupted encoder values. If one camera suddenly flips vertically because of hardware maintenance, the model should not quietly train on millions of inconsistent frames. Per-robot data-quality dashboards are essential.

**Data mixture.** We probably have several sources:

```math
D = D_{\mathrm{teleop}} \cup D_{\mathrm{autonomous}} \cup D_{\mathrm{simulation}} \cup D_{\mathrm{internet}~\mathrm{vision}-\mathrm{language}}
```

They solve different problems. Internet multimodal data teaches broad semantics. Teleoperation teaches successful action grounding. Autonomous fleet data teaches states induced by the current policy. Simulation gives scale and unsafe/rare scenarios. Do not sample only proportional to volume. If simulation can generate: $10^{10}$ steps, it could overwhelm the much more valuable real-world data. Define explicit mixture weights:

```math
w_{\mathrm{real}}, w_{\mathrm{sim}}, w_{\mathrm{teleop}}, w_{\mathrm{general}}
```

**Model architecture.** A reasonable VLA architecture has modality-specific front ends. Vision: $z_v=f_v(I)$. Language: $z_l=f_l(\mathrm{text})$. Proprioception: $z_p=f_p(q,\dot q,f,g)$. These are projected into a shared hidden dimension and fused through a Transformer or cross-attention architecture. Then the action head predicts $a_{t:t+H}$. Conceptually:

```math
\pi_\theta( a_{t:t+H} \mid I_{\le t}, s_{\le t}, \mathrm{instruction} )
```

where $s_t$ denotes structured robot state.

**Visual token compression.** Naively sending many camera frames into a Transformer is too expensive. Suppose each camera frame becomes 576 vision tokens. Two cameras. Eight frames of history. That's: $576\times2\times8 = 9216$ visual tokens before adding language/state. A resampler might compress each frame or clip to 64 tokens. Now: $64\times2\times8=1024$. That is a major compute reduction. Trade-off: fine spatial information may be lost. For precision manipulation, the wrist camera may need higher-resolution representation than the global scene camera. Token budgets can be modality- and camera-specific.

**Multi-rate fusion.** A sensible design might encode recent video clips with a temporal vision encoder, proprioception through a small temporal Transformer/MLP, and instruction through language tokens. Then fuse:

```math
Z= [ Z_{\mathrm{language}}; Z_{\mathrm{vision}}; Z_{\mathrm{proprioception}} ]
```

Camera-ID embeddings distinguish: head camera from: wrist camera. Robot embodiment token identifies hardware. This gives one general policy across multiple platforms.

**Embodiment conditioning.** Suppose robot A has 7 joints. Robot B has 6. Joint-space actions are not directly compatible. A shared canonical control representation is valuable. For example:

```math
a = ( \Delta x, \Delta y, \Delta z, \Delta R, \mathrm{gripper} )
```

in end-effector coordinates. Then robot-specific controller converts this to joint commands. Also provide embodiment descriptor: $e_r$ to policy: $\pi(a|o,l,e_r)$. This promotes cross-robot transfer without pretending hardware is identical.

**Behavior cloning is the first baseline.** Given demonstration trajectories: $(o_t,a_t)$, train:

```math
L_{\mathrm{BC}} = -\sum_t \log\pi_\theta(a_t|o_{\le t},l)
```

For Gaussian continuous action model:

```math
L = -\log \mathcal N( a_t;\mu_\theta,\Sigma_\theta )
```

A deterministic MSE baseline: $L = \Vert a_t-\hat a_t\Vert^2$ is useful but can fail for multimodal action distributions.

**Why MSE can be dangerous.** Imagine an obstacle can be passed on the left or right. Demonstrations contain: $a=-1$ and $a=+1$. MSE optimum may be $a=0$. That is exactly the invalid trajectory through the obstacle. So action distribution may need: mixture density, discrete action tokens, diffusion/flow policy, or another multimodal generative head.

**Diffusion policy.** A diffusion-style action head models an entire short trajectory: $a_{t:t+H}$. Start from noisy action sequence and condition denoising on: vision, language, state. Advantages: multimodal continuous action distributions, smooth coherent chunks. Disadvantages: multiple denoising iterations, latency. For edge deployment, you may distill to fewer denoising steps or use another faster generative policy. This is a quality-latency trade-off, not a universally superior architecture.

**Behavior cloning's main weakness: covariate shift.** Expert demonstrations are drawn from $P_{\mathrm{expert}}(s)$. Deployment policy induces: $P_{\pi}(s)$. After one small mistake, the policy may reach state: $s' \not\sim P_{\mathrm{expert}}$. It has never seen how to recover. Over long horizon, small errors compound. This is the central limitation of pure BC.

**Human intervention data is extremely valuable.** When operator takes control, log: $(s_t,a_{\mathrm{policy}},a_{\mathrm{human}})$. The preceding few seconds are particularly informative. This directly identifies a state where current policy is failing. Training can learn: $s_t \rightarrow a_{\mathrm{human}}$. This is DAgger-like data collection. At fleet scale, human interventions can become a highly efficient active-learning signal.

**But intervention data is biased.** Humans intervene disproportionately in difficult states. Therefore it cannot represent overall deployment distribution. Use it as targeted failure data. Combine with unbiased successful trajectories. The general dataset should include:

```math
\mathrm{normal}~\mathrm{operation} + \mathrm{successes} + \mathrm{failures} + \mathrm{interventions} + \mathrm{recovery}
```

Training only on clean success trajectories teaches neither robustness nor recovery.

**Simulation architecture.** Simulation provides the scale physical robots cannot. Suppose you have 100K parallel simulated environments. Each simulator outputs: vision, depth, state, reward. A shared policy-serving fleet generates actions. This architecture closely resembles the coding-agent actor–learner system:

```text
simulation workers
        |
        v
observation queue
        |
        v
GPU policy servers
        |
        v
actions
        |
        v
simulation workers
        |
        v
trajectory / replay
        |
        v
distributed learner
```

The environment type changed; the distributed RL pattern did not.

**Vectorized simulators.** Simulation workers should run many environments in parallel. Instead of 1 simulator/process, use batched GPU or CPU simulation where physics supports it. This amortizes physics and rendering overhead. But complex contact-rich manipulation may make simulation itself expensive. You need to measure both: $\mathrm{steps}/s_{\mathrm{simulation}}$ and $\mathrm{actions}/s_{\mathrm{policy}}$. The slower stage determines pipeline throughput.

**Sim-to-real gap.** A policy that reaches 99% success in simulation can still fail badly in reality. Differences include lighting, texture, camera calibration, friction, mass, actuator delay, contact dynamics, sensor noise, and object deformation. Therefore simulation should intentionally randomize these factors. Let: $\phi$ denote simulator parameters. Train under $\phi\sim P(\phi)$. The goal is to make the real environment likely to lie inside the training distribution.

**Domain randomization.** Randomize camera poses, lighting, textures, object dimensions, mass, friction, control latency, observation noise, and actuator parameters. But “randomize everything massively” is not automatically good. If simulated physics becomes unrealistically broad, learning becomes harder. Use real-world fleet telemetry to estimate realistic ranges. This creates a feedback loop:

```math
\mathrm{real}~\mathrm{data} \rightarrow \mathrm{estimate}~\mathrm{simulation}~\mathrm{distribution} \rightarrow \mathrm{train} \rightarrow \mathrm{real}~\mathrm{deployment}
```

**System identification.** Estimate real-world parameters from measured trajectories. For dynamics: $s_{t+1} = f_\phi(s_t,a_t)$. Find:

```math
\phi^* = \arg\min_\phi \sum_t \| f_\phi(s_t,a_t)-s_{t+1}^{\mathrm{real}} \|^2
```

Then center randomization around: $`\phi^*`$. This reduces arbitrary sim-to-real mismatch.

**Offline RL.** Real interaction is expensive and risky. So use logged dataset: $D= \lbrace (s_t,a_t,r_t,s_{t+1})\rbrace$. Offline RL can optimize beyond imitation. But it faces out-of-distribution action problem. If the Q-function overestimates: a' never present in data, the policy may choose unsafe action based on extrapolation error. For physical systems, conservative objectives are particularly valuable.

**Conservative policy improvement.** Constrain new policy near behavior policy:

```math
D_{\mathrm{KL}} ( \pi_{\mathrm{new}} \| \pi_{\mathrm{behavior}} ) \le\epsilon
```

Or penalize high-value estimates on unsupported actions. This sacrifices some theoretical improvement for safety. The farther you move outside dataset support, the less trustworthy offline estimates become.

**Online RL.** Online physical RL should be the final step, not the first. A safe progression is:

```math
\text{BC} \rightarrow \text{offline improvement} \rightarrow \text{simulation RL} \rightarrow \text{shadow} \rightarrow \text{small real-world exploration}
```

Real-world exploration should occur only inside: $\mathcal A_{\mathrm{safe}}$. For uncertain/high-risk states, stop or request human intervention.

**Reward design.** Possible task reward:

```math
R= \mathbb{1}[\text{task completed}]
```

Strong but sparse. Dense proxies: distance to target, grasp stability, object placement error. These accelerate learning but can be exploited. For example, minimizing distance to object is not equivalent to successfully grasping it. A good architecture keeps the final success verifier separate from dense shaping reward.

**Reward verification.** Where possible, success should come from objective sensors/state. For “place item in bin,” perhaps: object pose inside target region. Better than asking a VLM: “Does this look successful?” VLM-based reward is useful where state cannot be directly measured, but it is less authoritative. Use deterministic geometric/sensor verification whenever possible.

**World models.** A world model learns: $p_\phi(z_{t+1}\mid z_t,a_t)$. Potential benefits include model-based planning, imagined rollouts, representation learning, and data-efficient RL. But long-horizon rollout compounds model error. If one-step error is small: $\epsilon$, after many imagined transitions prediction can drift significantly. So model predictive control replans frequently rather than trusting long open-loop imagined futures.

**World model plus MPC.** At state $z_t$, sample candidate action chunks: $A^{(1)},\dots,A^{(K)}$. Predict outcomes with world model. Score each:

```math
J(A) = \sum_{h=0}^{H} \gamma^h r(\hat z_{t+h},a_{t+h})
```

Choose best first chunk. Execute only a small prefix. Observe reality. Replan. This turns world model into planning aid rather than source of unquestioned long-horizon truth.

**Distributed training pipeline.** Now combine real and simulated trajectories. A high-level architecture:

```text
              REAL ROBOT FLEET
                     |
              selected uploads
                     |
                     v
              trajectory lake
                     ^
                     |
       +-------------+-------------+
       |                           |
       v                           v
teleoperation                simulation actors
       |                           |
       +-------------+-------------+
                     |
                     v
          validated episode store
                     |
                     v
         sampling / mixture service
                     |
                     v
          distributed VLA learner
                     |
                     v
             model registry
                     |
          +----------+----------+
          |                     |
          v                     v
 simulator policy fleet    deployment candidate
                                |
                                v
                       shadow / canary robots
```

Real and synthetic data meet only after validation and metadata normalization.

**Pretraining versus robot fine-tuning.** I would likely initialize vision/language components from broad multimodal pretraining. Then train robot policy using: $D_{\mathrm{robot}}$. Potential stages:

**multimodal pretraining → robot SFT/BC → offline RL → limited online RL.**

Broad internet data supplies semantics. Robot data supplies affordances and control grounding. A picture of a drawer teaches what it looks like. A trajectory teaches how force and motion open it. These are different kinds of knowledge.

**Frozen versus trainable vision encoder.** If robot dataset is modest, freeze the pretrained vision backbone initially. Benefits: less compute, less overfitting, option to precompute visual features. But robot imagery may differ substantially from internet images. Once enough data is available, unfreeze later layers or use adapters. This becomes an empirical transfer-learning decision.

**Precomputing vision embeddings.** If vision encoder is frozen: $z_v=f_v(I)$ can be computed offline. This dramatically reduces training GPU cost. But storage may explode. Suppose compressed feature per frame: 128KB. For 1B frames: 128TB. So even “precomputed embeddings” require capacity analysis. Sometimes decoding/recomputing vision features is cheaper than storing them.

**Training batch construction.** Each training sample might contain: K history frames, proprioceptive history, instruction, action target of horizon: H. To avoid overrepresenting long episodes, sample time windows carefully. One 10-minute trajectory should not automatically contribute 100× the training weight of a rare but important short episode simply because it has more frames. Sampling unit and weights matter.

**Temporal augmentation.** Possible augmentations include frame dropping, slight timing jitter, image lighting changes, sensor noise. But transformations must remain physically consistent. If an image is geometrically mirrored, corresponding action direction may need mirroring too. Multimodal augmentation must preserve cross-modal semantics. This is easier to get wrong than ordinary image augmentation.

**Hardware architecture for training.** Suppose VLA is 10B-50B parameters plus heavy vision encoder. Training may need: data parallelism, tensor parallelism, activation checkpointing. But multimodal data pipeline can become the bottleneck before GPUs. Video decoding is expensive. Use: compressed trajectory shards, indexed clip access, hardware video decode where available, prefetch, local NVMe caching. Monitor: GPU data wait. A 95% theoretical accelerator model is worthless if GPUs spend 30% of time waiting for video decode.

**Sequence packing is different from text.** You cannot arbitrarily concatenate robot episodes and pretend temporal continuity. Episode boundaries matter. Attention masks or explicit episode tokens must prevent unintended temporal interpretation. A batch can pack multiple episodes for compute efficiency, but their state trajectories remain independent.

**Real fleet as actors.** The physical fleet is also an actor system. Each robot runs a deployed policy version: $\pi_k$. It generates trajectories. Those trajectories enter central data pipeline. Policy updates are published back to robots. Thus:

**fleet → data → learner → fleet**

is a slow real-world actor–learner loop. Unlike simulation, however, physical actors cannot safely update every few minutes. Deployment requires extensive gating.

**Policy versioning.** Every episode records: policyVersion. Otherwise, when success rate changes, you cannot attribute it. You also need hardware/firmware version. For robot r:

```math
\mathrm{Outcome} = f( \mathrm{policy}, \mathrm{hardware}, \mathrm{environment}, \mathrm{task} )
```

The ML model is only one factor.

**Fleet rollout.** A safe release path:

```math
\mathrm{offline}~\mathrm{evaluation} \rightarrow \mathrm{simulation} \rightarrow \mathrm{hardware}\text{-}\mathrm{in}\text{-}\mathrm{loop} \rightarrow \mathrm{shadow} \rightarrow 1\text{ percent}~\mathrm{fleet} \rightarrow 5\text{ percent} \rightarrow 25\text{ percent} \rightarrow 100\text{ percent}
```

High-risk tasks may remain human-supervised longer. Policy must always be rollbackable.

**Shadow mode.** New model observes live sensors and predicts actions but does not control robot. Compare: $a_{\mathrm{candidate}}$ against: production policy/human actions. This detects obvious divergence and latency issues. But remember the counterfactual limitation: if candidate actually controlled the robot, future states would differ. So shadow is useful but cannot replace closed-loop trials.

**Hardware-in-the-loop.** Run real controller and compute hardware while environment is simulated or partially simulated. This validates: latency, control timing, sensor interfaces, deployment artifact. It catches problems pure simulator misses, such as runtime jitter. Very useful between simulation and physical canary.

**Real-time serving.** For onboard inference, performance is not just average latency. If policy loop target: 10Hz, deadline: 100ms. If average inference: 60ms but: p99=180ms, the controller misses deadlines. Therefore robotics needs:

**bounded tail latency**

even more strongly than many web workloads.

**Latency budget.** Suppose: camera preprocessing: 15ms. VLA inference: 55ms. safety validation: 5ms. control/communication: 10ms. Total 85ms. With 100ms loop: 15ms headroom. Thermal throttling or memory pressure can immediately break the contract. Measure performance under sustained operation, not one benchmark burst.

**Cloud versus edge.** Low-level control must be local. A possible hybrid: edge VLA: fast immediate action policy. Cloud model: slow high-level planning, map updates, complex task decomposition. Cloud might issue subgoal: “move box A to loading station B.” Edge policy performs manipulation/navigation. Network loss should not destabilize robot. If cloud disconnects: local controller must stop safely or continue bounded local task.

**Model compression.** Large teacher might be 30B. Edge device may support: 3B. Distill: teacher actions, intermediate representations, trajectory preferences. Then quantize. But evaluate: closed-loop success, not just: $\Vert a_{\mathrm{teacher}}-a_{\mathrm{student}}\Vert$. A small action discrepancy can be benign in one state and catastrophic in another.

**Quantization.** INT8/FP8 weight/activation quantization can reduce latency and power. But for robotics, evaluate force/contact-sensitive tasks explicitly. Some model components may remain higher precision. For example, vision backbone could quantize more aggressively than final action head if action precision is sensitive. The decision is empirical.

**Safety controller failure semantics.** If VLA service times out: do not replay stale arbitrary action indefinitely. The low-level controller should transition to defined safe state: hold position, reduce velocity, stop. If camera is stale: same. If force sensor unavailable during contact task: perhaps stop. Safety policies depend on sensor criticality.

**Observation freshness.** For each sensor:

```math
\mathrm{age}_i = t_{\mathrm{decision}} - t_{\mathrm{measurement}}
```

Set maximum acceptable age: $`\mathrm{age}_i\le \tau_i`$. If critical sensor exceeds threshold: reject policy action. This turns “freshness” into a hard real-time input contract.

**OOD handling.** A model should not confidently act in wildly novel state. OOD signals could include embedding-distance metrics, ensemble disagreement, unusual sensor distributions, or explicit environmental classifiers. But uncertainty estimation is imperfect. Operationally, combine learned uncertainty with simple safety heuristics. If $\mathrm{risk}>\tau$, stop or request human takeover.

**Human takeover.** Takeover itself becomes a high-value event. Save: 5-10s before intervention, policy proposals, human corrections, sensor state. This is excellent active-learning data. At fleet scale, you can prioritize those trajectories for annotation and retraining. The deployment system becomes part of the data-collection system.

**Fleet active learning.** You cannot label every hour of fleet video. Prioritize: policy uncertainty, novel state, human intervention, failed task, disagreement between candidate policies, rare object/task. Then use humans only where labels are most informative. Maintain random samples to estimate unbiased population performance.

**Evaluation hierarchy.** Offline supervised metrics: action likelihood/MSE. Useful but weak. Simulation: closed-loop task success. Better. Hardware-in-loop: timing/system integration. Real canary: true physical outcome. The closer you move toward real deployment, the more expensive but valid evaluation becomes. A proper release requires multiple layers.

**Core real-world metrics.** Primary: TaskSuccessRate. Safety: collision rate, excess-force events, emergency stops, human interventions. Efficiency: time-to-completion, path length, energy. Reliability: missed control deadlines, sensor faults. Generalization: unseen objects, unseen scenes, new task combinations. A single success percentage is not enough.

**Intervention rate.** Define:

```math
\mathrm{IR} = \frac{ \text{episodes requiring human takeover} }{ \text{episodes} }
```

Very useful practical metric. Suppose model B improves task success: $`92\%\rightarrow94\%`$ but intervention rate rises: $`1\%\rightarrow8\%`$. That is likely a worse production model. Success must be interpreted together with safety/human cost.

**Rare catastrophic events.** Suppose collision probability target: $<10^{-5}$ per episode. Randomly observing enough real episodes to estimate such rare events precisely is expensive. Use targeted stress testing. Generate difficult configurations in simulation: occlusion, humans entering workspace, slippery objects, sensor dropout, latency spikes. Use adversarial scenario search to find failures. Average-case evaluation is insufficient for safety.

**Adversarial scenario generation.** Let simulator parameters: x. Define failure indicator: $F(\pi,x)$. Search: $`x^* = \arg\max_x F(\pi,x)`$ subject to x remaining physically plausible. This is red-teaming the robot policy. Discovered failures become: evaluation cases, training data, regression tests.

**Failure case: simulation performance 98%, real world 65%.** First suspect sim-to-real gap, not necessarily model capacity. Slice real failures by: lighting, object material, camera, robot serial number, latency, contact type. Compare simulator distributions to real telemetry. Maybe friction randomization was too narrow. Maybe real camera exposure differs. Maybe control delay wasn't modeled. Then update simulation/system identification and retrain.

**Failure case: only one robot type degrades.** Check embodiment-specific action normalization, calibration, firmware, and robot-specific controller. Shared VLA may be fine. If only one embodiment fails: global retrain is not the first step. Inspect the embodiment interface. This is why hardware version is logged.

**Failure case: offline action loss improves, real success declines.** Classic BC trap. Possible causes: model averages multiple valid actions, training distribution overrepresents easy expert states, policy becomes less robust off-distribution, latency/action smoothness changed. Closed-loop metrics dominate offline action error. This answer should now be automatic.

**Failure case: robot oscillates near target.** Potential causes: VLA action chunks inconsistent, replanning horizon too short, low-level controller mismatch, latency compensation wrong. Inspect consecutive predicted chunks. Maybe each model call alternates left/right because multimodal policy samples different modes. Potential fixes: temporal action smoothing, chunk overlap, lower sampling randomness, better trajectory policy. Do not simply increase model size.

**Failure case: model ignores force sensor.** Perform ablation. If force removed and performance unchanged: model probably doesn't use it. Why? Perhaps vision is predictive enough in training data. Perhaps force normalization is poor. Perhaps fusion architecture weak. Create evaluation tasks where force is causally necessary. Potentially use modality dropout. A modality cannot become useful if dataset never requires it.

**Failure case: success falls only after 20 minutes of operation.** Possible: thermal throttling, memory leak, sensor calibration drift, recurrent-state drift. This is exactly why sustained deployment testing matters. Offline model metrics may remain unchanged. Physical systems have time-dependent hardware failure modes.

**Failure case: VLA meets average 60ms latency but p99 is 140ms.** At 10Hz this violates deadline. Investigate: dynamic shapes, thermal throttling, memory allocator, CPU preprocessing, camera pipeline, background tasks. Possible mitigations: static-shape compilation, preallocated buffers, smaller model, action chunking, real-time resource reservation. Web-style “average is good” is unacceptable.

**Failure case: camera drops frames.** Policy input should include timestamp/missingness. If one frame missing: use latest valid frame if age within bound. If prolonged: safe stop or fallback. Never silently replace missing image with zeros and expect model to infer semantics unless explicitly trained and validated.

**Failure case: new policy causes more human interventions despite higher success.** The model may be more aggressive. It completes more tasks but approaches unsafe boundaries. This illustrates why safety metrics should be hard guardrails rather than hidden inside weighted success. A deployment gate might require $`\mathrm{IR}_{\mathrm{new}} \le \mathrm{IR}_{\mathrm{baseline}}+\delta`$. 

**Failure case: simulation actor fleet is waiting on policy GPU servers.** The bottleneck is inference. Measure: $`\mathrm{QPS}_{\mathrm{policy}}, \mathrm{tokens}/s, \mathrm{queue}`$. Solutions: more policy replicas, smaller rollout policy, quantization, batching, lower action-decision frequency, distillation. Do not add more simulators. They will only increase queueing.

**Failure case: policy GPUs idle while simulation GPUs saturated.** Physics/rendering is bottleneck. Improve vectorization. Reduce visual fidelity where training objective allows. Precompute static scenes. Add simulator capacity. Again, actor–learner system must be balanced.

**Failure case: real fleet produces more data than training system can consume.** Do not train on everything. Use sampling and prioritization. Retain: random unbiased subset, interventions, failures, novel states, rare tasks. Data selection becomes critical. More raw data can reduce quality if repetitive easy episodes dominate.

**Failure case: policy forgets rare recovery behavior.** Current improved policy almost never fails, so new dataset contains no recovery states. Maintain historical failure replay buffer. Sample it intentionally. This is the same feedback-loop prevention principle we saw in fraud and coding agents. Successful deployment can remove precisely the data required to preserve robustness.

**Strong answer to “Why not train end-to-end pixels-to-torque?”.** “It is possible, but I would only choose it if data volume, hardware latency, and safety requirements justify it. A frontier VLA operating at tens or hundreds of milliseconds should not be responsible for kilohertz stabilization. I would separate semantic visuomotor planning from the low-level controller, which provides deterministic dynamics and safety guarantees.” That is a strong systems answer.

**“Why not cloud inference?”.** Network latency/jitter/connectivity. A robot cannot depend on cloud round-trip for stabilization. Cloud is suitable for high-level planning or non-time-critical reasoning. Safety-critical control remains local. The exact split depends on control deadline.

**“Why not behavior cloning only?”.** Because of covariate shift. The policy eventually visits states not represented in expert demonstrations. I would add interventions/recovery data, simulation rollouts, and possibly conservative offline/online RL. BC is a strong starting point, not a complete closed-loop learning strategy.

**“Why use language at all?”.** Language gives compositional task specification. Instead of training separate task ID: $\mathrm{task}=483$, the model can generalize from: “Put the green object next to the mug.” But language does not replace geometric state. Semantic intent must still ground into perception and actions.

**“Why not convert proprioception to text?”.** Because numeric state contains high-precision continuous information. Represent directly through numeric encoder. Turning: $`\mathrm{joint}_3=0.372814`$ into textual tokens is usually inefficient and can lose useful precision. Multimodal means using the right representation for each modality, not forcing everything through language.

**“How do you support multiple embodiments?”.** Shared semantic/vision backbone. Embodiment conditioning. Canonical action space where feasible. Robot-specific low-level controllers or heads. Evaluate cross-embodiment generalization separately from within-robot performance. Do not pretend a 6-DOF arm and mobile manipulator have identical action space.

**“How do you decide diffusion policy versus autoregressive actions?”.** Diffusion is attractive when continuous trajectory distribution is strongly multimodal. Autoregressive/discretized actions may be faster/easier to integrate with Transformer stack. Measure: task success, latency, trajectory smoothness, multimodal behavior. Inference deadline can dominate algorithmic preference.

**“Would you train one giant VLA for everything?”.** Maybe eventually, but I would benchmark shared backbone plus skill/control specialists. Generalization benefits from sharing. Very different embodiments/tasks may create negative transfer. Adapters, specialist heads, or MoE are possible. But MoE serving on edge may be operationally unattractive. Architecture must match deployment hardware.

**“How do you make the model use vision rather than language priors?”.** Counterfactual tests. Keep instruction constant. Swap image. Output should change where appropriate. Remove image. Performance should fall on visually dependent tasks. Training can use modality dropout and tasks where language alone is insufficient. Multimodal capability needs causal modality evaluation.

**“How do you test temporal understanding?”.** Construct tasks impossible from one frame. For example: “Place the object that was moving before the red light turned on.” Or manipulation requiring velocity estimation. Swap frame order. A truly temporal model should fail or change appropriately. Static image benchmarks do not prove video understanding.

**“How would you detect sensor misalignment?”.** Shift one stream artificially by $\pm50,\pm100,\pm200\mathrm{ms}$ and evaluate success. If performance improves at +100ms, your supposedly synchronized data may be offset. Cross-correlation between action/sensor dynamics can also reveal timing errors. Temporal alignment should be validated empirically.

**“How do you choose action horizon H?”.** Trade-off. Large H: more temporal coherence, fewer expensive model calls, but more open-loop risk. Small H: more feedback, higher inference frequency. Choose jointly with: model latency, environment dynamics, control frequency. Then choose execution prefix: K<H for receding-horizon compromise.

**“What does the safety system do if model requests invalid joint configuration?”.** Reject/project action before motor execution. VLA never owns actuator authority directly. The deterministic controller checks: kinematic feasibility, collision, force, velocity, workspace. If projection alters action too strongly, trigger replan or stop rather than blindly continuing.

**“How do you train after a safety intervention?”.** Store: state before intervention, policy action, safety correction, human action, outcome. Potentially train policy to avoid entering such states. But do not blindly imitate the safety controller if it only performs emergency braking rather than task-optimal recovery. Label the semantics of intervention.

**“How do you handle a new object category?”.** Broad vision-language pretraining may provide semantic recognition. But manipulation requires affordance. Use geometric/object features and collect interaction. Potentially zero-shot semantics identifies: “mug” but the policy still needs physical experience with different handles/materials. Semantic knowledge and motor affordance are different.

**“How do you evaluate unseen-object generalization?”.** Split by object identity/category, not random frames. If same mug appears in train and test under different camera frames, that's not real generalization. Use object-level, scene-level, and potentially embodiment-level holdouts. Evaluation splits must follow desired generalization axis.

**“How do you prevent trajectory leakage?”.** Do not randomly split individual frames from one episode into train/test. Adjacent frames are nearly identical. Split by episode, scene, object, task, robot, or time depending the question. Temporal leakage can make robotics benchmarks wildly optimistic.

**“What is the biggest data bottleneck?”.** Likely not raw byte collection. It is: high-quality diverse interaction data with reliable alignment and success labels. A million hours of repetitive easy operation may be less valuable than a smaller dataset of diverse tasks and recovery states. Robotics is often diversity-limited rather than simply token-limited.

**“Would you upload all raw robot video?”.** No. The bandwidth/storage cost is enormous. Use on-device ring buffers, event-triggered capture, compressed uploads, unbiased random sampling, and priority selection. Keep enough raw data for forensic analysis of important failures. The correct strategy is selective, not indiscriminate.

**“What should run onboard?”.** At minimum: hard safety, low-level control, sensor freshness checks, emergency stop, possibly compressed VLA inference. Cloud can support: training, fleet analytics, high-level planning, non-real-time retrieval. Loss of cloud connectivity must not create unsafe state.

**“What if edge model cannot fit?”.** Options: quantization, distillation, smaller vision encoder, fewer visual tokens, lower-resolution/temporal compression, split high-level planning to cloud. Do not respond with CPU offload if it violates real-time deadline. Memory and latency must be considered jointly.

**“How do you compare two policies?”.** Offline action accuracy is not enough. Run identical simulator scenario distributions with many seeds. Then HIL. Then small real fleet. Compare paired task success, safety interventions, time, energy, latency. Use confidence intervals. For physical deployment, non-inferiority on safety may be a hard gate.

**“Why might a bigger model be worse?”.** Higher latency. More power. Lower control frequency. Potentially fewer observations/replans per second. A smaller model at 20Hz can outperform a larger one at 2Hz on dynamic tasks despite lower static benchmark score. Model capability and closed-loop system capability are not equivalent.

**“How would you use a world model?”.** Primarily for representation learning, planning, simulation augmentation, or value estimation. I would not trust very long open-loop imagined trajectories without frequent real observations because model error compounds. Use MPC/receding horizon. World model should augment the real control loop, not replace it.

**“How would you use online RL safely?”.** Restrict exploration to safe action set. Start with tasks/environment regions where failure cost is low. Use simulation to pretrain. Human oversight. Small canary cohort. Stop conditions. Conservative updates from validated policy. Real robots should not be used as unrestricted exploration devices.

**A 5-minute interview answer.** A strong concise answer is: “I would separate the frontier VLA from high-frequency motor control. The learned model would run at perhaps 5–10 Hz and predict short Cartesian action chunks conditioned on language, synchronized camera observations, and proprioceptive history. A deterministic low-level controller would execute those chunks at hundreds of hertz under joint, collision, force, and workspace constraints. We therefore retain semantic flexibility without putting physical safety in the hands of a probabilistic model.” Then: “For data, every trajectory is timestamp aligned using information availability rather than only capture timestamps, because otherwise offline training leaks future sensor data. The 10,000-robot fleet cannot upload all raw video, so robots keep local ring buffers and upload a combination of unbiased random episodes and high-value events such as failures, interventions, novelty, and rare tasks. We mix this with teleoperation and simulation, preserving robot, firmware, calibration, and policy versions.” Then: “I would initialize the VLA from broad multimodal pretraining, train first with behavior cloning, explicitly include recovery/intervention trajectories to address covariate shift, then use conservative offline RL and large-scale simulation before limited real-world RL. Simulation uses system identification and domain randomization over lighting, geometry, friction, sensor noise, and latency.” Finally: “Deployment proceeds simulation → hardware-in-the-loop → shadow → small fleet canary → gradual ramp. Closed-loop task success, intervention rate, collisions, force violations, p99 control latency, and completion time are the primary metrics; action MSE is only diagnostic.” That is a strong integrated answer.

**Add distributed-systems depth.** If the interviewer pushes on training scale, add: “Simulation workers and real robots are actors, but they should not each host a giant policy. Simulation workers send observations asynchronously to continuously batched GPU inference servers, and completed trajectories enter a versioned replay store consumed by the distributed learner. I would monitor simulator steps per second, policy tokens per second, replay age, and learner throughput so no stage creates unbounded backpressure.” For real robots, the equivalent loop is slower:

```math
\mathrm{fleet} \rightarrow \mathrm{central}~\mathrm{data} \rightarrow \mathrm{learner} \rightarrow \mathrm{validated}~\mathrm{release} \rightarrow \mathrm{fleet}
```

Simulation can update rapidly. Physical policy deployment should not.

**Add capacity arithmetic.** Suppose 100K simulators each request an action every 0.2s. That is 500K policy decisions/s. If each decision requires an average of 100 generated/action tokens or equivalent decoder computation: 50M output-token-equivalent units/s. This is a massive inference fleet. That arithmetic immediately motivates: smaller rollout policies, action chunking, batched simulation, distillation, possibly separate large teacher from smaller actor policy. The most powerful model may be too expensive to use for every simulated timestep.

**Teacher–student rollout architecture.** A practical system could use $\pi_{\mathrm{teacher}}$ for difficult states and synthetic supervision. A smaller: $\pi_{\mathrm{actor}}$ runs most simulation/fleet rollouts. Failures/uncertain states escalate to teacher. Successful teacher corrections become student training data. This can dramatically reduce actor inference cost. But evaluate distribution shift created by teacher routing.

**The complete mental model.** When you hear: “Design a generalist robot-learning platform.” Think:

**Control hierarchy**

because control deadlines determine architecture. Then:

**Temporal alignment**

because multimodal training data must match information available online. Then:

**VLA representation + action model**

because semantic perception and continuous multimodal actions need appropriate architecture. Then:

**BC + recovery + RL**

because pure imitation fails under policy-induced states. Then:

**simulation + sim-to-real**

because real interaction is too expensive for unrestricted exploration. Then:

**safety controller**

because physical hard constraints cannot depend on model compliance. Finally:

**fleet feedback + canary deployment**

because the deployed policy changes the future training distribution. That is the coherent end-to-end design.

### Expert check: Integrated Mock 5

**Compounding error, in numbers.** The mock says that small errors compound under behaviour cloning. The expert follow-up is how fast. If the learned policy errs with probability $\epsilon$ per step and cannot recover once it leaves the expert's state distribution, the expected number of off-distribution steps over a horizon $T$ grows like $\epsilon T^2/2$. A policy trained on its own states (DAgger, or the human-intervention data the mock collects) turns each error into a local one, so the cost grows like $\epsilon T$ (ML Chapter 30, "Behavioural cloning and compounding errors"). At $\epsilon=0.01$ and $T=100$ decisions, the laboratory counts 37 off-distribution steps for the first policy and 1 for the second. This is also the quantitative argument for action chunks: they reduce the number of decisions per task, and the quadratic term shrinks with it. A chunk is safe only if the next one arrives before the current one runs out, so the inference p99, not its mean, must fit within the executed prefix (the mock's 180 ms p99 against a 100 ms period).

**What a 1% canary can and cannot show.** The release path ends with 1%, 5% and 25% of the fleet. Suppose a serious safety event occurs once per 10,000 robot-hours and the 1% canary is 100 robots running 16 hours a day. The canary then sees 0.16 events a day. Against the well-measured rate of the remaining fleet, a one-sided Poisson test at the 5% level needs 57 days to detect a doubling with 80% power, and 7 days to detect a fivefold increase. The canary therefore cannot certify rare safety behaviour. It can detect regressions in frequent leading indicators: human interventions at about one per 100 robot-hours reveal a doubling within a day. The rare consequences are bounded by the deterministic safety layer, simulation and hardware-in-the-loop testing, not by the canary (Chapter 76, "Canary statistics and the exposure of a bad release"; Chapter 94).

**Rubric: what fails the bar.** A candidate fails who lets the VLA be the final authority over motion, aligns sensors by sample index instead of availability time, uploads only failures (losing the base rate), trains on teleoperation alone and expects recovery behaviour, or treats a clean 1% canary as evidence of safety. A candidate passes who keeps a hard safety layer outside the model, enforces point-in-time correctness on sensor streams, sizes the data path, explains compounding error and how intervention data addresses it, and states what each release stage can statistically detect.

## Integrated Mock 6: Design and debug a global inference platform

### Candidate prompt

You are designing a service that streams replies from a 70-billion-parameter model in several regions. At peak it accepts 100,000 requests per second. A request has an average of 2,000 prompt tokens and 300 output tokens. The 95th and 99th percentiles of prompt length are 16,384 and 65,536 tokens. At least 95% of requests should receive their first token within one second, and at least 95% of multi-token replies should average less than 40 ms per subsequent token. The availability target is 99.99%. How would you size the service, and where would you expect long requests to cause trouble?

**Follow-up.** A benchmark reports a 36 ms decode step with 256 active sequences. The test claims to use four 80 GB accelerators, BF16 weights, and a 4,096-token context per sequence. Each context needs 320 KiB of key-value cache per token. Is this a configuration you can deploy as described? Name one change that could make the claim plausible, and say what you would measure before using that result to size the fleet.

### Turn requests into work

At 100,000 requests per second, the incoming prompt rate is $100{,}000\times2{,}000=200$ million tokens per second. The output rate is $100{,}000\times300=30$ million tokens per second. These rates are a starting point for measurement. Prefill processes the prompt in parallel and writes the attention cache. Decode produces the reply one token at a time, reading the cache and adding to it at each step. An implementation that samples the first output directly from prefill has about 29.9 million *subsequent* tokens per second to decode. For a rough decode-only fleet calculation we will round that to 30 million.

Measure time to first token (TTFT) from request arrival through tokenization, queueing, prefill and delivery of the first token. For a response with $O>1$ output tokens, measure time per output token (TPOT) here as the elapsed time between the first and last tokens divided by $O-1$. Aggregate those per-response values for the target in this prompt. Also inspect individual token gaps to find pauses that a per-response mean can conceal. Capacity planning needs the joint distribution of prompt and output lengths, arrival bursts, and the number of active sequences, because long requests use more cache for longer.

### Count cache bytes before choosing the batch

At BF16 precision, each of the $70\times10^9$ weights takes two bytes. The weights alone occupy $140\times10^9$ bytes, or 140 decimal GB. At eight or four bits per weight the raw sizes would be about 70 or 35 GB, before scales and packing overhead. This determines which replica layouts are possible. Then set aside memory for the runtime, workspaces and the attention cache. Training also keeps gradients and optimizer state. Those are absent from this serving estimate.

The key-value (KV) cache stores a key vector and a value vector for every cached token at every attention layer. Let $n$ be the number of layers, $h_{\mathrm{KV}}$ the number of key-value heads per layer, $d$ the width of one head, and $b$ the bytes per cached element. Each layer stores $h_{\mathrm{KV}}d$ key elements and the same number of value elements per token. Summing across layers gives

```math
m_{\mathrm{token}}=2nh_{\mathrm{KV}}db\quad\text{bytes}.
```

With 80 layers, eight key-value heads, head width 128 and BF16 storage, that is $2\cdot80\cdot8\cdot128\cdot2=327{,}680$ bytes, or 320 KiB, per token. Across one model replica, an 8,192-token sequence needs $8{,}192\cdot327{,}680=2{,}684{,}354{,}560$ bytes, exactly 2.5 GiB. A 65,536-token sequence uses eight times as much, or 20 GiB. To budget the active batch, multiply the per-token size by the sum of all cached sequence lengths, then account for partial cache pages and any prefix sharing. Divide among devices only for cache heads or positions that are actually sharded.

In grouped-query attention (GQA), multiple query heads share each key-value head. Here 64 query heads share eight key-value heads. If every query head instead had its own key and value, the 8,192-token sequence would use eight times the cache, or 20 GiB. Multi-query attention (MQA) goes further and shares just one key-value head. These are model architecture choices. A change to the number of key-value heads alters the weight shapes and requires a compatible model.

### Build a batch a token at a time

For a single decode request, the accelerator brings a large set of weights from memory to produce one token. With several active sequences, it can reuse the same weights across the batch. In a simple bandwidth model, if $W$ bytes of weights and $K$ bytes of cache are read in one step over a bandwidth of $H$ bytes per second, the step takes at least $(W+K)/H$ seconds for those reads. With $B$ active sequences it can produce $B$ tokens in the step, provided they all advance. As $B$ increases, the weight cost per output token falls, but the cache read grows with the sum of the active context lengths. Compute and communication can also limit the step. The roofline compares the rate allowed by bytes moved with the rate allowed by arithmetic, then uses the smaller of those rates as a ceiling.

A static batch with output lengths of 20, 50, 200 and 500 tokens ties up the batch until the last reply finishes. After the first 20 steps there are only three active sequences. After step 200 there is just one. Continuous batching can recycle slots as sequences finish. At an iteration boundary, admit requests whose work and cache allocations fit, run another decode step for the active batch, and return or free a sequence's cache when it finishes. Assign a budget to prefill too, since a large prompt chunk can delay every sequence waiting for the next decode step.

```python
# fragment: iteration-level scheduling (pseudocode; the helpers are not defined here)
while True:
    admit_prefill_requests()
    batch = active_decode_requests()
    logits = model.decode_one_token(batch)
    for request, token in sample(logits):
        request.append(token)
        if request.finished:
            release_kv(request)
            remove(request)
```

### Allocate cache in pages

Reserving space for 131,072 tokens per request makes admission easy to reason about and wastes capacity when most requests use a few thousand tokens. Paged allocation divides cache memory into fixed-size token blocks. The request keeps a table from the block numbers in its sequence to the blocks actually allocated in memory. A new block is allocated as the sequence grows. With 16-token blocks, a sequence with 17 cached tokens occupies two blocks and leaves 15 token slots unused in the second. The scheduler needs these rounded-up counts when deciding which sequences fit. [Kwon et al., PagedAttention, sections 3 and 4](https://arxiv.org/abs/2309.06180).

FlashAttention and paged allocation address different parts of the calculation. FlashAttention tiles the scoring and softmax so the kernel can avoid writing a full attention-score matrix to accelerator memory. Paged allocation and addressing let the kernel use key and value blocks that live at noncontiguous addresses. The service still needs the old keys and values for future tokens. [Dao et al., FlashAttention, §3](https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract.html).

A cache can also share the blocks for a prefix that many requests repeat. For example, suppose 10,000 of the 100,000 requests per second belong to a class with a reusable 4,000-token prefix. Those prefixes account for 40 million of the fleet's 200 million input tokens per second. A 75% hit rate **within that class** avoids recomputing $0.75\cdot40=30$ million prefix tokens per second. The remaining prefill work still processes the suffixes and attends to cached tokens as needed. Check cache identity using the exact token prefix in the same model, adapter, positional configuration and authorized sharing scope. A token change ends the matching prefix at that position.

The 65,536-token prompt uses eight times the cache of an 8,192-token prompt and can occupy the prefill hardware much longer. Give these requests a separate queue or reserve a capacity share for ordinary interactive requests. Benchmark both classes at the expected mix. A policy that meets the fleet-wide average can still miss the first-token target for either class.

**Chunked prefill.** Instead of allowing a 64K prompt to monopolize compute for one massive prefill operation, split it: $64K \rightarrow 8\times8K$. Interleave chunks with decode iterations. This bounds the delay inflicted on active decoders. Trade-off: lower prefill efficiency and more scheduling overhead. Chunk size is an SLO knob.

**Prefill/decode interference.** Prefill tends to be compute-intensive. Decode tends to be memory/latency-sensitive. If run together on the same accelerator, a giant prefill batch can cause: $\mathrm{TPOT}\uparrow$ for existing conversations. This motivates either: chunked prefill or: prefill/decode disaggregation.

**P/D disaggregation.** Architecture:

```text
request
   |
   v
prefill scheduler
   |
   v
prefill GPU pool
   |
   v
KV transfer
   |
   v
decode GPU pool
   |
   v
stream tokens
```

Benefits: independent scaling, phase-specific batching, better TPOT isolation. Cost: KV transfer, routing complexity, additional failure modes. At very high scale, this can be worthwhile.

**KV transfer cost.** If the prefill and decode pools are separate, the decode worker cannot start from the completed cache until it receives the blocks it needs. At an effective 100 decimal GB/s across the transfer path, 2.5 GiB is $2.5\cdot2^{30}/10^{11}=0.0268$ seconds, or roughly 27 ms. The same calculation for 20 GiB gives about 215 ms. These are transfer-only times for an otherwise idle path at that effective rate. Queueing, startup, concurrent requests and a change of shard layout can add to them.

**When disaggregation helps.** It helps if saved interference/independent scaling exceeds transfer overhead. For many short prompts: KV transfers small. For very long contexts: transfer can dominate. A sensible system might disaggregate common workloads but colocate selected long-context prefill/decode. Architecture can be workload-specific.

**Data parallelism for inference.** Data parallelism means multiple complete serving replicas. Advantages: throughput scales, fault isolation, no communication across replicas. Disadvantages: each replica needs full model to fit across its local TP/PP group. This is usually the primary fleet-scaling dimension.

**Tensor parallelism.** Suppose 70B BF16 model: 140GB. A single 80 GB GPU cannot fit. Use $\mathrm{TP}=2$ or higher. Each GPU holds shard of weight matrices. For a linear layer: $Y=\mathrm{XW}$. Column-parallel: $W=[W_1,W_2,\dots,W_p]$. Each GPU computes $`Y_i=\mathrm{XW}_i`$. Row-parallel layers later require summing partial outputs. This creates collectives each Transformer layer.

**Why TP should be as small as practical.** Increasing TP: reduces per-GPU weight memory, may increase aggregate memory bandwidth. But it also: increases communication, makes local GEMMs smaller, adds synchronization latency. For decode especially, collective latency can dominate. Therefore:

**choose the minimum TP that fits memory and meets throughput/SLO.**

Not “maximum TP available.”

**Topology matters.** TP communication occurs every layer. Therefore place TP ranks on the fastest local interconnect. Cross-node TP should be avoided unless necessary. At serving time, one slow rank stalls every token in that TP group. A TP replica behaves like a synchronized distributed machine.

**Pipeline parallelism.** Split model layers: $L=L_1\cup L_2\cup\dots L_p$. Each stage owns subset. Activations flow sequentially. Advantages: reduces weight memory per device, communication occurs only at stage boundaries rather than every layer. Disadvantages: pipeline latency/bubbles, a single token traverses stages sequentially. For online low-latency decode, PP is generally less attractive than sufficient TP if the model can fit within one high-bandwidth domain. But it becomes necessary for enormous models.

**DP + TP is a common serving topology.** Example: one logical replica: $\mathrm{TP}=4$. Fleet: 1000 replicas. Total accelerators: 4000. Load balancer routes requests among replica groups. This gives fault isolation at the group level. One GPU failure destroys one TP replica, not entire fleet.

**Replica failure domain.** If $\mathrm{TP}=8$, one hardware failure removes all eight GPUs from useful service until group recovers. Therefore HA capacity planning should reserve spare capacity in units of serving replicas, not individual GPUs. This matters for N+1 planning.

**Model weight loading is an operational bottleneck.** A: 140GB model must be loaded before a replica becomes ready. If autoscaler creates hundreds of replicas simultaneously, shared object storage can be overwhelmed. Use: regional model caches, node-local NVMe, parallel shard loading. Autoscaling large models has minutes-scale physical considerations that stateless web services do not.

**Warm capacity.** Because model startup is slow, pure reactive autoscaling is insufficient. Maintain: warm headroom. Autoscaler can forecast: time-of-day, traffic trends. Scale before predicted load. Large-model serving often needs predictive rather than purely reactive autoscaling.

**Autoscaling signal.** Bad: GPUUtilization>90%. Better signals: queued prefill tokens, active KV tokens, TTFT burn rate, decode batch occupancy, expected work arrival. Why? GPU decode may remain highly utilized whether queue is healthy or disastrous. SLO pressure is the actual target.

**Token-aware admission.** Request cost roughly depends on: $S_{\mathrm{input}}$ and $S_{\mathrm{output}}$. A rough admission estimate:

```math
W = \alpha S_{\mathrm{input}} + \beta E[S_{\mathrm{output}}]
```

Use this for: quota, load balancing, admission. A 64K prompt should not count the same as a 200-token prompt.

**Output length is uncertain.** The user may request: $\text{max-tokens}=8000$. That does not mean they will consume all 8000. If you reserve KV for full maximum, memory utilization is terrible. If you reserve too little, you may OOM. Paged allocation solves part of this. Admission may use: expected length + safety margin, then preempt if pressure rises.

**Preemption.** If KV pool becomes exhausted, options include: recompute later, swap KV to CPU, reject new requests, preempt low-priority sequences. Swapping 20 GiB KV over PCIe/network can be expensive. Recompute may sometimes be cheaper than transfer. This is another compute-memory-bandwidth trade-off.

**Recompute versus offload.** Suppose prefix prefill took: 100ms. Swapping KV out and back takes: 400ms. Then recomputation is cheaper. For huge prompt: prefill: 2s. KV transfer: 300ms. Offload might win. Scheduler can make policy by estimated cost.

**Quantization can reduce TP degree.** This is often one of the biggest serving wins. Suppose BF16 needs $\mathrm{TP}=4$. INT4 lets model fit with $\mathrm{TP}=1$ or 2. Now you eliminate many collectives. Even if quantization kernels have some overhead, the topology reduction can produce large latency/cost gains. Thus:

**quantization can improve architecture, not just bytes.**

**Weight-only versus activation quantization.** Weight-only INT4/INT8: weights stored low precision, activations often BF16/FP16. Great for memory-bound decode. Weight+activation quantization can improve compute as well but is harder to maintain quality. Evaluate task-specific degradation. Do not assume “INT4 = 4× faster.” Kernel efficiency matters.

**KV quantization.** Weights and KV are separate. Quantizing weights to INT4 does:

**nothing**

to KV cache unless KV is separately quantized. KV INT8 can roughly halve KV memory versus BF16. Potentially doubles sequence concurrency. But requires validated quality and efficient kernels.

**Speculative decoding.** Use draft model: q. It proposes: k tokens. Target model verifies them in parallel. If most are accepted, target produces more than one output token per expensive sequential step. This attacks:

**autoregressive sequential dependency.**

**Why verification can be faster than ordinary decode.** Ordinary decode: 1 target token per forward step. Speculation allows target to evaluate several candidate tokens together, improving parallelism. If draft acceptance is high, effective tokens/target-step increases. Target still determines final distribution under correct algorithm.

**How many tokens does verification commit?** The draft model proposes $k$ tokens. Write $a$ for the conditional probability of accepting the next proposal given that every earlier proposal in this block was accepted. In this example $a$ is the same at each position. The probability of accepting at least $j$ proposals is then $a^j$. A prefix of length $m$ contributes one to each of the first $m$ indicators of this event, so the expected prefix length is $\sum_{j=1}^k a^j$. If there is no end-of-sequence token, the target also emits a correction at the first rejection or a bonus token when all $k$ accept. The total is $1+\sum_{j=1}^k a^j$. For $a<1$ this equals $(1-a^{k+1})/(1-a)$, and for $a=1$ it equals $k+1$.

At $a=0.9$ and $k=8$, this is about 6.1 committed tokens per target verification pass. At $a=0.3$ it is about 1.4. To estimate speedup against one-token decoding, divide the expected commits by the total time for drafting and verification, then compare that output rate with ordinary decode under the same load. A verification pass can take longer than a one-token target pass. Acceptance also changes with the workload, so profile the draft and target together. [Leviathan et al., Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html).

**Multi-token prediction connection.** A model trained with MTP heads can sometimes provide multiple future-token proposals useful for speculative-style inference. But distinguish:

**MTP training objective**

from:

**speculative serving algorithm.**

They are related but not identical.

**Structured decoding.** For JSON/tool calls, constrained decoding restricts legal tokens. This improves: format validity, sometimes efficiency. But the semantic action may still be wrong. Grammar correctness: $\neq$ business correctness. Tool arguments still require validation.

**Sampling overhead.** After logits: temperature: $z_i'=z_i/T$. Then top-k or top-p sampling. For huge vocabulary, output projection/softmax can matter. But in large dense models, it is usually not the dominant overall cost compared with Transformer layers. Still, optimized GPU sampling avoids CPU synchronization.

**CUDA/kernel launch overhead.** Decode performs many small operations per token. At low batch, kernel launch overhead becomes significant. Use: kernel fusion, CUDA graphs, persistent kernels where appropriate. Fuse: RMSNorm, rotary application, activation/gating, other elementwise operations. This reduces latency.

**CUDA graphs.** Capture repeated kernel graph for stable shapes. Reduces launch overhead. But serving shapes are dynamic. Typical solution: capture several shape/batch buckets. Scheduler maps workload into nearest supported bucket. This improves decode efficiency while retaining some dynamic batching.

**CPU-side bottlenecks.** A GPU cluster can be healthy while: tokenizer, scheduler, HTTP gateway, streaming server becomes bottleneck. Symptoms: TTFT rises, GPU has idle gaps. Use distributed tracing. Do not assume every large-model performance issue lives on GPU.

**Tokenization.** At 100K QPS, tokenization itself is significant. Parallel CPU tokenizer fleet or optimized tokenization service may be required. Potential caching for repeated prompts. But the biggest concern is avoiding synchronous single-thread tokenization on request critical path.

**Streaming backpressure.** Suppose client reads slowly. If server buffers unlimited generated tokens: memory grows. And sequence continues holding KV cache. Set bounded output buffer. If client disconnects: cancel sequence promptly and free KV. Client/network behavior is part of resource management.

**Cancellation.** When user presses “stop”: scheduler should remove request at next safe point. Free KV blocks immediately. Do not continue generating unseen tokens. At huge scale, effective cancellation can save substantial compute.

**Multi-region architecture.** Conceptually:

```text
                   Global traffic manager
                    /        |        \
                   /         |         \
                  v          v          v
              US region   EU region   APAC region
                  |          |          |
                  v          v          v
             local router local router local router
                  |          |          |
             GPU pools    GPU pools    GPU pools
```

Users routed to nearest healthy compliant region. Model weights replicated globally. Request-specific state remains region-local where required.

**Global load balancing.** Route using: latency, region health, capacity, residency. Not simply geographical distance. If nearest region is overloaded, another region may produce lower latency—if policy allows data transfer. Compliance constraints can override performance.

**Region loss.** Suppose US-East fails. Need spare capacity elsewhere. But instantly moving: 100KQPS may overload healthy regions. Design capacity such that regional failover has bounded degradation. Possibilities: N+1 region capacity, partial load shedding, smaller fallback model. Availability and cost are directly coupled.

**Graceful regional degradation.** Normal: large model. Region failure: healthy regions may temporarily: route simple traffic to smaller model, lower max output, reject low-priority batch jobs. Preserve critical interactive traffic. This is better than total overload and cascading failure.

**Session affinity across regions.** Conversation state/KV may live in one region. Failover means either: reconstruct context from conversation store, or replicate state. Replicating live KV globally is generally expensive. More practical: store canonical conversation text/state durably, recompute KV after regional migration. This increases TTFT only during failover.

**Availability math.** If one replica availability: $A_r$. Load-balanced replicas improve service availability only if failure modes are sufficiently independent. If every replica depends on one shared model-storage service or one network control plane, common-mode failure dominates. Distributed architecture should identify correlated failure domains.

**Separate control plane and data plane.** Control plane: model versions, routing config, autoscaling policy. Data plane: actual token inference. A temporary control-plane outage should not necessarily stop already loaded replicas from serving. This increases resilience.

**Model deployment.** New model rollout: load on separate replica group. Warm up. Shadow traffic. Canary: 1%. Measure: TTFT, TPOT, throughput, KV memory, semantic quality. Then ramp. Keep old weights loaded long enough for fast rollback.

**Quantization/runtime rollout separately.** Even same weights under new kernel/quantization can change: quality, latency, numerics. Treat runtime configuration as versioned artifact. A serving release is often: (model, quantization, runtime, scheduler, prompt). Not merely a checkpoint.

**Model-routing architecture.** Suppose three tiers: $M_s, M_m, M_l$. Router predicts required capability. Possible flow: small model by default. Escalate on: complex reasoning, low confidence, high-value task. This can reduce large-model load enormously. But routing mistakes have asymmetric cost.

**Cheap-first cascade.** If small model solves 80% of requests at cost: 1, large model costs: 10, and 20% escalate: $E[C] = 1+0.2(10) = 3$. Versus: 10 for large model everywhere. That is 70% cost reduction before secondary overhead. Routing is often one of the highest-leverage production optimizations.

**Confidence routing is not trivial.** LLM self-confidence may be poorly calibrated. Better routing signals can include: task classifier, answerability, small-large disagreement, verifier, domain/risk. Do not rely on: “The small model says it is 95% confident.” without calibration.

**Multi-tenant fairness.** One customer can submit enormous prompts. Use: per-tenant token quotas, concurrency quotas, weighted fair scheduling. Otherwise one customer can consume disproportionate: KV, prefill compute, decode slots. Resource isolation is part of reliability.

**Scheduler objective.** A naïve scheduler maximizes: tokens/s. But production objective is closer to:

```math
\text{goodput} = \text{tokens or requests completed within SLO}.
```

If batching maximizes throughput but makes all requests miss latency target, it is a bad scheduler. Goodput is a better serving metric.

**Priority scheduling.** Example: interactive chat: high priority. Batch document summarization: low. Within interactive: short queries might get lower TTFT using shortest-processing-time-like scheduling. But pure short-job priority can starve long jobs. Need fairness/aging. Scheduling is a queueing problem.

**Head-of-line blocking.** A huge prefill at queue head can block many short requests. Solutions: separate queues, chunked prefill, size-aware scheduling. FCFS is simple but often suboptimal for heterogeneous LLM requests.

**Admission before saturation.** Once KV memory reaches 99% and queue already huge, it is too late. Admission should maintain safety margin. For each replica:

```math
M_{\mathrm{free}} = M_{\mathrm{GPU}} - M_{\mathrm{weights}} - M_{\mathrm{runtime}} - M_{\mathrm{KV}}
```

Admit only if expected additional KV/work fits margin and SLO.

**Maximum concurrency from memory.** Approximate:

```math
N_{\max } = \frac{ M_{\mathrm{KV},\mathrm{budget}} }{ E[M_{\mathrm{KV}/\mathrm{request}}] }
```

But request lengths vary strongly. So a better scheduler tracks actual active token counts rather than multiplying by average. For long-tail distributions, average-based capacity can be dangerously optimistic.

**How many requests are in progress?** Let $\lambda$ be the admitted request rate in requests per second and $W$ the mean time from admission to departure, in seconds. Under stable operation, Little's law gives $L=\lambda W$ requests in the system on average. For a rough calculation, suppose requests get their first token in 0.5 seconds and have 299 further token gaps averaging 40 ms. A 300-token reply takes about $0.5+299(0.040)=12.46$ seconds. At 100,000 admitted requests per second, this gives about 1.25 million in progress globally. Finishing the first token quickly leaves almost all that residence time in streaming generation.

Use this estimate to check the scale of the serving problem. To size the KV cache, measure the number of active sequences and the token footprint at each point in their lifetimes. To size a replica pool, replay realistic mixtures of prompt lengths, completion lengths and arrival bursts. A mean number of requests in progress is insufficient for a tail-latency target or a hard admission limit.

**Context length during generation.** If prompt length: L and generate: O tokens, attention work across decode roughly scales with:

```math
\sum_{t=1}^{O}(L+t) = \mathrm{OL} + \frac{O(O+1)}2
```

Thus both long input and long output increase decode attention cost. For huge contexts, attention over KV can dominate decode.

**Long-context model serving is qualitatively different.** At 1M tokens: KV memory, prefill, decode attention become enormous. Techniques include: sliding-window/local attention, context parallelism, retrieval/compression, special long-context tiers. Do not assume ordinary 8K-serving architecture scales linearly to 1M.

**Sliding-window attention.** If model architecture uses window: W for some layers, only last W KV entries need retention for those layers. This caps cache growth for local-attention layers. But whether you can do this is dictated by trained architecture. You cannot arbitrarily truncate KV for a full-attention model without changing behavior.

**MoE serving.** For MoE model: total weights can be huge. Only top-k experts active per token. Compute/token lower relative to total parameters. But serving introduces: expert parallelism, all-to-all token routing, expert imbalance. MoE is often compute-efficient but communication/memory complex.

**Expert hotspots.** If many tokens route to same expert: that GPU becomes bottleneck. Potential mitigations: expert replication, better placement, load-balancing training. At inference, dropping tokens to enforce capacity may be unacceptable. Expert load balance is a real serving SLO issue.

**Multi-LoRA serving.** One base model plus many customer adapters. Benefits: small incremental storage per tenant. Challenge: batch contains different adapters. Naïve batching requires grouping by adapter, reducing batch efficiency. Special kernels can apply heterogeneous low-rank adapters within shared base-model batch. Again, customization affects scheduler design.

**Observability layers.** Monitor: request layer, scheduler, GPU kernels, collectives, KV allocator, network, client streaming. Core metrics include: TTFT, TPOT, E2E, queue time, prefill time, decode time, tokens/s, active sequences, KV utilization, batch size, prefix hit rate, preemption, collective latency. One dashboard is not enough.

**Per-replica metrics.** Fleet average can hide a broken replica. Track: p99 per replica, queue depth, KV occupancy, GPU temperature, network collectives. One straggler TP group can create tail incidents while fleet mean remains normal. This is a common interview debugging theme.

**Distributed tracing.** A request trace could contain: gateway 8 ms tokenization 12 ms queue 120 ms prefill 420 ms first sample 3 ms decode 28 ms/token stream 4 ms/token Now a TTFT incident is interpretable. Without decomposition, “latency is high” is not actionable.

**Failure scenario: p99 TTFT spikes, TPOT normal.** Likely before/during prefill. Inspect: queue, prompt lengths, tokenizer, prefill batching, prefix-cache hit rate. Maybe long-context traffic increased. Maybe autoscaler lagged. Do not optimize decode kernels.

**Failure scenario: TTFT normal, TPOT spikes.** Likely decode issue. Inspect: decode batch composition, context lengths, KV pressure, TP collectives, HBM bandwidth, straggler rank. Perhaps a network link degraded. Or long-running sequences now dominate.

**Failure scenario: only one replica has bad TPOT.** Check: one GPU thermal throttling, ECC events, interconnect, local KV pressure, CPU scheduler. TP token latency is controlled by slowest rank. Drain the replica if necessary. Do not wait for perfect diagnosis while users suffer.

**Failure scenario: HBM nearly full but GPU compute utilization only 40%.** Possible explanation: KV cache fills memory. Decode small-batch is memory bound. Or communication dominates. Or workload is waiting on CPU/scheduler. HBM occupancy and compute utilization measure completely different resources. Profile: bandwidth, kernel gaps, collective wait. Do not infer “memory leak” merely from high HBM.

**Failure scenario: free HBM exists but allocation OOMs.** Possible: fragmentation, contiguous workspace need, CUDA graph memory pools, reserved allocator blocks. Paged KV reduces some fragmentation but runtime workspaces can still require contiguous memory. Inspect allocator state and maximum contiguous allocation. “Free bytes” is not always “allocatable bytes.”

**Failure scenario: throughput falls after adding more GPUs.** Maybe TP degree increased. Communication overhead grew faster than compute reduction. Local GEMMs became inefficient. Or requests were spread across more replicas, reducing batch size and weight reuse. Counterintuitively:

**more GPUs can reduce tokens/GPU and cost efficiency.**

Scale by measured goodput, not hardware count.

**Replica over-sharding.** Suppose one model originally: $\mathrm{TP}=4$. You change to $\mathrm{TP}=8$. Now: weights fit more easily, but each matmul is half-sized, collective participants doubled. If latency/throughput worsens, this may be expected. Use smallest viable TP.

**Failure scenario: autoscaling adds replicas but latency worsens.** New replicas divide traffic. Batch size per replica falls. Decode becomes less efficient. Also cold replicas may have uncached prefixes. This is a real effect. Autoscaling must balance: queue reduction against: batch-efficiency loss. You can overscale an LLM fleet.

**Failure scenario: p99 suddenly worsens after model deployment.** Compare: old versus new architecture, KV per token, layer count, vocab, quantization, TP degree. A model with similar parameter count can have very different serving behavior. For example, more layers means more sequential kernel/collective depth even at similar FLOPs. Model architecture itself determines latency.

**Wide versus deep models.** Two models can have similar parameter count. A deeper model has more sequential layers. A wider model has larger GEMMs. Wider may utilize hardware better. Deeper may have higher per-token latency from serial depth. Parameter count alone is not enough to predict serving efficiency.

**Failure scenario: speculative decoding speedup disappears.** Check draft acceptance rate. Maybe target model changed. Maybe traffic domain changed. Maybe temperature increased. Low acceptance means draft compute becomes overhead. Speculation must be monitored like any other optimization.

**Failure scenario: prefix cache hit rate drops from 80% to 5%.** Possible: system prompt version changed, whitespace/tokenization changed, tenant-specific values inserted early in prefix, cache eviction pressure. TTFT and cost can jump dramatically. Prompt engineering changes can therefore cause infrastructure incidents.

**Failure scenario: long requests create OOM bursts.** Even with paged KV, total token occupancy exceeds pool. Options: separate long-context tier, lower concurrency, KV quantization, admission limits, preemption/offload. Do not simply increase max memory reservation. The request class needs explicit capacity budget.

**Failure scenario: client streaming stalls.** GPU generates normally. Proxy/client buffers. User-visible TPOT is poor. Server-side TPOT remains healthy. Measure latency at: generation, gateway, client. Production SLO should reflect user-observed behavior.

**Failure scenario: regional traffic surge.** A region hits: $2\times$ normal demand. Before queue collapses: route allowed overflow, shed low-priority work, activate warm capacity, temporarily route more traffic to small model. Do not wait until every queue is saturated. Overload control must be proactive.

**Failure scenario: region is completely lost.** Global traffic manager stops routing there. Healthy regions absorb according to failover policy. Conversation requests may need context reconstruction. If global capacity insufficient: degrade: large → smaller model, reduce max output, pause batch workloads. Preserve critical interactive SLO. This is controlled degradation.

**Cost modeling.** GPU cost/hour: $C_g$. If fleet has N GPUs: $`C_{\mathrm{hour}} = \mathrm{NC}_g`$. More useful:

```math
\mathrm{Cost}/1M~\mathrm{tokens} = \frac{ \mathrm{NC}_g }{ \mathrm{tokens}/\mathrm{hour} } \times10^6
```

But separate: input token cost and: output token cost, because phase economics differ.

**Goodput per dollar.** A strong serving metric:

```math
\frac{ \text{tokens served within SLO} }{ \mathrm{USD} }
```

or:

```math
\frac{ \text{successful requests within SLO} }{ \mathrm{USD} }
```

A system with high raw throughput but terrible p99 may have low useful goodput. This aligns efficiency with user requirements.

**Quality-cost frontier.** Suppose: 70B model: quality: 95 cost/request: 10. 8B model: quality: 88 cost: 1. A router handling 80% with 8B may yield near-large-model quality at a fraction of cost. Architecture should maximize: quality subject to: latency/cost constraints. Not simply serve the biggest model.

**Batch/offline workloads should not share interactive SLO blindly.** Document generation or bulk inference can tolerate: seconds/minutes latency. Use separate queue and possibly separate accelerator pool. It can fill spare capacity, but preemptible. Interactive traffic should not compete equally with batch jobs. This improves fleet economics without sacrificing latency.

**Spot/preemptible capacity.** For offline/batch inference: great candidate. For interactive decode state: preemption is disruptive because KV/session state is lost. Therefore use cheaper volatile capacity for: batch, prefill perhaps under carefully designed recomputation, not necessarily core interactive decode. Reliability requirements differ by workload.

**Capacity lower bounds.** You can derive several independent GPU lower bounds: $N_{\mathrm{memory}}$ to fit weights/KV. $N_{\mathrm{prefill}}$ for input-token rate. $N_{\mathrm{decode}}$ for output-token rate. $N_{\mathrm{SLO}}$ for latency. $N_{\mathrm{HA}}$ for failover/headroom. Actual fleet needs roughly:

```math
N \ge \max( N_{\mathrm{memory}}, N_{\mathrm{prefill}}, N_{\mathrm{decode}}, N_{\mathrm{SLO}}, N_{\mathrm{HA}} )
```

with architecture-specific coupling. This is an excellent capacity-planning framework.

**Why theoretical FLOPs are insufficient.** A GPU may advertise enormous peak FLOPs. But decode may be memory bound. TP may be communication bound. Small batches may be launch bound. Therefore final replica throughput must come from realistic benchmark: prompt-length distribution, batching, quantization, TP topology. Peak FLOPs provide upper bound, not capacity plan.

**Benchmark matrix.** Before production launch, benchmark combinations: TP degree, quantization, batch size, prompt lengths, output lengths, continuous-batching settings, speculative decoding. Measure: TTFT, TPOT, throughput, memory, quality. Then build capacity model from empirical surfaces. This is far better than one “tokens/s” benchmark.

**Production workload replay.** Use anonymized/synthetic request-length distributions. Replay realistic arrival patterns. Why? Burstiness and length correlation affect scheduler behavior. A steady benchmark at fixed: $B=32,L=2048$ does not represent production. Serving is a stochastic queueing system.

**Model-serving release criteria.** A candidate runtime/model must pass: semantic quality, quantization non-inferiority, TTFT, TPOT, throughput, KV capacity, failure recovery, memory-leak endurance, regional failover. Run sustained soak tests. Some bugs only appear after hours of allocator/cache churn.

**Strong 5-minute interview answer.** A strong opening would be: “I would model prefill and decode separately because they have different bottlenecks. At 100K QPS with 2K average input and 300 output tokens, we are processing roughly 200 million input and 30 million generated tokens per second globally. I would benchmark replica throughput under the real length distribution rather than use peak FLOPs.” Then: “Each serving replica uses the minimum tensor-parallel degree required to fit the model and sufficient KV headroom, keeping TP inside the fastest interconnect domain. I would scale throughput primarily with data-parallel replica groups. Continuous batching and paged KV are core because output lengths vary and KV is allocated dynamically. Very long contexts go to a separate workload class so they do not destroy interactive p99.” Then: “I would explicitly track TTFT and TPOT. For prefill/decode interference, I would first use chunked prefill and consider disaggregated pools when the scale justifies the KV-transfer cost. Model routing, weight/KV quantization, prefix caching, and speculative decoding are the main cost levers, but each must be evaluated against quality and workload-specific acceptance.” Finally: “Globally, regions maintain warm headroom and local replica pools. Autoscaling is driven by queued tokens, active KV, and SLO burn rate rather than GPU utilization. Region failure triggers traffic migration plus controlled degradation—smaller model, lower max output, and shedding low-priority work—rather than allowing all healthy regions to collapse.” That is a strong senior answer.

**Interviewer: “Why is decode memory-bound?”.** Because with small effective token batch, every decode step performs relatively little arithmetic while reading very large weight matrices. Arithmetic intensity is low. The roofline is bounded by memory bandwidth. Increasing batch improves weight reuse and therefore arithmetic intensity.

**“Why does batching help if each sequence needs a different token?”.** The model processes one new token from each active sequence simultaneously. The weight matrix is shared. For a linear layer: X now has B rows instead of one. The same W is reused for all B. That turns matrix-vector-like work toward matrix-matrix work, improving hardware utilization.

**“Why does too much batching hurt?”.** Requests wait longer to form/schedule batches. KV memory increases. Large batches may increase TPOT and tail. The goal is not maximum batch. It is maximum SLO-compliant goodput.

**“Why not increase TP to reduce single-request latency?”.** It might reduce local compute. But also adds communication each layer. There is a point where $T_{\mathrm{collective}}$ exceeds compute saved. Benchmark. Use minimum TP that meets fit and SLO.

**“Why is pipeline parallelism often unattractive for interactive decode?”.** A token must traverse pipeline stages sequentially. That adds serial latency and bubbles. With many concurrent microbatches, throughput can be reasonable, but single-request latency suffers. Use PP primarily when model cannot fit inside practical TP domain.

**“What is the difference between throughput and goodput?”.** Throughput: tokens/s. Goodput: tokens/requests completed within required SLO. A scheduler that doubles tokens/s but causes p95 TPOT to violate target may improve throughput while decreasing useful goodput.

**“Can you share KV cache across users?”.** Only for identical, security-compatible prefixes. Do not semantically approximate. And never share private/user-specific prefix state across unauthorized scopes. Exact prefix caching is possible; arbitrary cross-user KV reuse is dangerous.

**“Does weight quantization reduce KV?”.** No. Weights and KV are distinct memory pools. INT4 weights: $M_W\downarrow$. KV stays BF16 unless separately quantized. This is a frequent confusion.

**“Why can a smaller model be faster by much more than parameter ratio?”.** Because it may: fit on one GPU instead of TP=4, require fewer collectives, have fewer layers, fit larger batches, consume less KV depending architecture. Topology effects can amplify raw parameter difference.

**“Why can a wider model be faster than a deeper model at same parameter count?”.** Wider layers produce larger GEMMs that use accelerator efficiently. A deeper model has more sequential layer launches/collectives. Latency depends on serial depth as well as FLOPs.

**“What if one user asks for a 1M-token context?”.** Do not put it into the ordinary interactive queue. Route to specialized long-context tier. Potentially use: retrieval/compression, chunked prefill, context parallelism, strict admission. Charge/limit appropriately. One request should not consume the KV/cache budget of hundreds of ordinary users unexpectedly.

**“How would you diagnose low GPU utilization?”.** First determine whether service is: underloaded, CPU/scheduler bound, communication bound, memory bandwidth bound, kernel-launch bound. Low compute utilization is not automatically bad for memory-bound decode. Measure: HBM bandwidth, batch size, kernel gaps, collective wait. Then act.

**“What if memory is full?”.** Break memory into: weights, KV, workspace, allocator/cache, graphs. If KV dominates: reduce concurrency/context, quantize KV, use GQA-capable model, preempt/offload. If weights dominate: quantization/TP. If fragmentation/workspace dominates: allocator/runtime tuning. “Memory full” is not a diagnosis.

**“How do you know whether to disaggregate prefill/decode?”.** Measure interference. If large prefills cause unacceptable TPOT and independent phase scaling would help, estimate KV-transfer cost. Disaggregate when:

```math
\text{benefit from isolation/scaling} > \text{KV transfer + orchestration cost}
```

Do not adopt it just because it is fashionable.

**“Why does speculative decoding help?”.** The target can verify several draft tokens in parallel rather than generate each sequentially. It trades extra draft compute for fewer sequential target steps. Speedup depends strongly on: draft speed, acceptance, target verification efficiency.

**“When does speculative decoding not help?”.** Low acceptance, slow draft model, very short outputs, already compute-bound large batches, poor implementation. It can even regress latency. Measure per traffic segment.

**“Would you use one global cluster?”.** No. Latency, failure isolation, residency, and network cost argue for regional pools. Model weights replicate. User/session state stays regionally local where practical. Global control plane coordinates versioning/routing.

**“How do you survive one region failing if capacity is expensive?”.** Do not necessarily provision every other region for 100% worst-case load individually. Use shared failover headroom plus controlled degradation. For example: disable batch traffic, route more requests to smaller models, cap output lengths. Availability can be preserved with reduced quality/capacity rather than duplicating entire fleet at idle.

**“What would you monitor first?”.** For product/SLO: TTFT, TPOT, error rate. For resource pressure: queued tokens, active tokens, KV occupancy, batch size. For GPU path: HBM bandwidth, kernel timing, TP collective p99. For optimizations: prefix hit rate, speculative acceptance, preemption/offload. And always per replica/region, not only global averages.

**The complete architecture.**

```text
                          GLOBAL TRAFFIC MANAGER
                       /          |          \
                      /           |           \
                     v            v            v
                REGION A      REGION B      REGION C
                     |            |            |
                admission / token-aware routing
                     |
              +------+------+
              |             |
              v             v
          short-context  long-context
              |             |
              v             v
          model router   specialized pool
              |
       +------+------+
       |             |
       v             v
  small-model     large-model
   replicas        replicas
                     |
               continuous scheduler
                     |
            +--------+--------+
            |                 |
            v                 v
         prefill           decode
         workers           workers
            |                 |
            +----- KV --------+
                     |
                  streamer
```

Depending on scale, prefill/decode may instead remain colocated. That is a measured design choice. Surrounding the data plane:

**Autoscaling + Observability + ModelRegistry + CanaryDeployment + Quota/Fairness + Failover**

**What separates a medium answer from a senior answer.** A medium answer says: “Use vLLM-style batching and autoscale GPUs.” A senior answer notices that: prefill and decode have different hardware behavior; KV memory can dominate concurrency; GQA architecture changes serving economics; TP degree affects communication every layer; long-context users require workload isolation; autoscaling can reduce batching efficiency if you over-scale; prefix-cache changes can cause production incidents; regional failover needs quality degradation and spare capacity; and capacity must be built from realistic token distributions, not raw QPS or theoretical FLOPs. That is the level expected for serious foundation-model infrastructure work.

### Expert check: Integrated Mock 6

**Correction: speculative decoding.** The corrected paragraph gives $(1-a^{k+1})/(1-a)$ tokens per target pass. With a draft that costs 5% of a target pass per token, the speedup is 4.4 at $a=0.9$ and $k=8$, 2.3 at $a=0.7$ and $k=4$, and 1.2 at $a=0.3$ and $k=4$. A simulation of acceptance runs confirms 6.12 tokens per pass for the first case. Chapter 44 of the ML book chooses $k$ from this trade-off and shows that rejection sampling keeps the target distribution exact.

**Solution to the batch-size follow-up.** A 4,096-token request uses $4{,}096\cdot327{,}680=1.342$ decimal GB in this cache format. At batch 256 the cache alone uses about 344 GB. With 140 GB of weights, the replica would need about 484 GB before its runtime allocations. The four devices provide only 320 GB. The claimed step time could describe a run with shorter contexts, shared prefixes, a different cache format or more memory. Ask for the actual resident bytes and workload before using its throughput.

Suppose the four devices reserve 40 GB in total for runtime buffers and the rest of the 320 GB can be divided evenly. After weights, that leaves 140 GB for the cache. With independent 4,096-token contexts, at most $\lfloor 140/1.342\rfloor=104$ fit, even before accounting for growth or allocator headroom. As a bandwidth-only calculation, assume every step reads the 140 GB of weights once and the 139.6 GB of cache once, at 13.4 TB/s across the group. That takes about 20.9 ms and corresponds to about 4,985 tokens per second per replica. On those optimistic terms alone, $30$ million tokens per second would require about 6,020 replicas. That is a lower bound for this assumed layout and workload model. Sustained bytes per second, batch occupancy, communication, cache growth, preemption and the latency distribution must come from load tests before buying capacity.

**Failover headroom.** With $R$ equal regions, losing one sends each survivor $R/(R-1)$ of its load: 2.0, 1.5, 1.33 and 1.2 for two, three, four and six regions. That is the headroom to provision, or the degradation (smaller model, shorter outputs, shed batch work) to plan, before the incident.

**Rubric: what fails the bar.** A candidate fails who sizes the fleet from request rate, conflates FlashAttention with paged KV, autoscales on GPU utilization, reserves KV for the maximum output length, or claims a speculative speedup without measuring acceptance on production traffic. A candidate passes who sizes prefill and decode separately, derives tokens per replica from a roofline at the batch the TPOT target allows, separates long-context traffic, and plans regional failover capacity in replica units.

## Integrated Mock 7: Diagnose a 100B Training Run: Loss Spike, MFU Collapse, and NCCL Timeouts

> **Interview prompt.** A distributed 100B-model training run is healthy for 20,000 steps, then loss spikes, MFU falls from 47% to 28%, and several nodes report intermittent NCCL timeouts. Diagnose the incident in real time.

> **What this mock combines.** This mock combines optimization, numerical stability, collectives, topology, hardware failures, data lineage, checkpoint safety, incident mitigation, and root-cause isolation—the kind of stress-debugging question that is especially valuable for frontier AI infrastructure interviews.

Assume the interviewer says: “A 100B-parameter distributed training run has been healthy for 20,000 steps. Suddenly the loss spikes, MFU falls from 47% to 28%, and several nodes begin reporting intermittent NCCL timeouts. You are on call. Diagnose it.” This is not primarily a “name possible causes” question. The interviewer wants to see whether you can run a real incident:

**detect → contain → preserve evidence → localize → reproduce → fix → validate**

The central challenge is that the three symptoms may have one common cause or multiple independent causes. You should not prematurely assume that NCCL caused the loss spike, or that the loss spike caused the NCCL failures.

**Start with incident containment, not speculation.** My first response in the interview would be: “I would first protect the run and preserve forensic information. I would stop advancing optimizer state if numerical corruption is continuing, mark the current checkpoint as suspect rather than overwrite the last known-good one, and capture the exact global step, data shard/cursor, RNG state, optimizer state, per-rank health telemetry, and distributed communication traces around the first anomalous step.” That immediately demonstrates operational maturity. The worst first response is: “Lower the learning rate and restart.” You may destroy evidence and resume from corrupted optimizer state.

**Establish the last known-good state.** Suppose $\mathrm{step}=20,000$ is where alert fired. That does not mean the incident began at 20,000. Find:

```math
s_{\mathrm{good}} = \max\lbrace s:\text{all relevant metrics normal}\rbrace
```

Maybe: loss drift starts at 19,963. Collective latency increases at 19,971. MFU drops at 19,975. First timeout appears: 20,004. That chronology radically changes the diagnosis. The first question is therefore:

**Which metric changed first?**

**Build a common timeline.** Align all telemetry by both: wall clock and global step. Plot: training loss, per-domain loss, gradient norm, learning rate, optimizer update norm, MFU, step time, GPU utilization, HBM usage, collective duration, data-loader wait, GPU temperature/power, ECC/Xid-type hardware events, network retransmits/link errors. Why both clocks? A slow step means: step number and real time no longer advance uniformly. Wall-clock correlation is especially important for infrastructure failures.

**Decompose MFU collapse mathematically.** Recall:

```math
\mathrm{MFU} = \frac{\text{useful model FLOPs/s}} {\text{theoretical accelerator FLOPs/s}}
```

If model workload per step is unchanged:

```math
\mathrm{MFU}\propto\frac1{T_{\text{step}}}
```

A drop: $`47\%\rightarrow28\%`$ means step time increased by roughly $\frac{47}{28} \approx1.68$. So steps are roughly 68% slower, assuming equal useful FLOPs. That is substantial. Now decompose:

```math
T_{\text{step}} = T_{\text{compute}} + T_{\text{comm, exposed}} + T_{\text{pipeline wait}} + T_{\text{data wait}} + T_{\text{straggler}} + T_{\text{checkpoint/other}}
```

The debugging task is to determine which term changed.

**NCCL timeouts strongly suggest exposed communication or stragglers.** But do not jump from NCCL timeout to: “The network is broken.” A collective timeout means some ranks did not complete the expected collective before the timeout. Possible reasons include network failure, GPU/NVLink failure, one process hanging before entering the collective, divergent control flow, CUDA kernel hang, severe straggler, OOM/error on one rank, or process crash. The collective is often where the problem becomes visible—not necessarily where it originated.

**Collectives are synchronization points.** Suppose ranks perform: forward backward all-reduce gradient bucket 1 all-reduce gradient bucket 2... Rank 17 encounters a long CUDA stall before bucket 4. Every other rank reaches bucket 4 and waits. Eventually communication layer reports timeout. The underlying root cause is rank 17 stalled not necessarily: all-reduce itself malfunctioned. This distinction is critical.

**First branch: is the slowdown localized to specific ranks?** Compare per-rank step timings. For rank r: $T_r$. Synchronous training effectively behaves like $T_{\text{step}} \approx \max_rT_r$. If almost every rank is around: 2.0s but rank 173: 3.8s, one straggler can stall the entire job. This is why fleet averages are insufficient.

**Compute a straggler score.** One useful diagnostic:

```math
S_r = \frac{ T_r-\mathrm{median}(T) }{ \mathrm{median}(T) }
```

If one node repeatedly has $S_r>0.5$, it is suspicious. Group by: GPU, node, rack, network switch, power domain. Correlated topology often reveals the fault.

**If affected ranks map to one node.** Inspect that node for GPU hardware errors, thermal throttling, NVLink/PCIe degradation, CPU contention, local data/I/O issues, and kernel/driver errors. A single bad GPU can degrade an entire: TP group. If $\mathrm{TP}=8$, all eight ranks move at the pace of the slowest participant. The blast radius is larger than one GPU.

**If affected ranks map to one rack.** Now suspect shared infrastructure: top-of-rack switch, InfiniBand fabric, power, cooling, firmware. Repeated failures correlated with rack are strong evidence of hardware/fabric root cause. This is why topology must be part of telemetry. A rank number alone is not enough.

**If affected ranks are distributed randomly.** Then hypotheses shift toward: software collective bug, global network congestion, data-dependent compute divergence, allocator/kernel issue, system-wide scheduler/resource contention. Correlation structure is a powerful first discriminator.

**Separate communication wait from communication transfer.** For each collective, measure:

```math
T_{\text{collective}} = T_{\text{arrival skew}} + T_{\text{actual communication}}
```

A rank may “spend 500 ms in all-reduce” because it entered early and waited for a slow peer. That is different from all ranks entering together and the fabric itself moving data slowly. If possible, examine timestamps at collective entry and completion.

**Arrival skew.** For collective c, define:

```math
\Delta_c = \max_r t^{\mathrm{enter}}_{r,c} - \min_r t^{\mathrm{enter}}_{r,c}
```

Large: $\Delta_c$ means rank progress is imbalanced before communication. Small entry skew but very long completion time points more directly toward communication/fabric. This is an excellent diagnostic distinction.

**NCCL timeout after a compute straggler.** Example: most ranks: backward bucket 12 ready at 10.0 s rank 417: bucket 12 ready at 35.0 s Other ranks appear stuck “inside NCCL” for 25s. But network may be perfectly healthy. You must inspect the missing rank's timeline.

**NCCL timeout caused by mismatched collectives.** Suppose one conditional branch causes only some ranks to execute: $\text{all-reduce}(A)$ while others execute: $\text{all-reduce}(B)$. The system hangs indefinitely. Possible causes include data-dependent control flow, exception swallowed on one rank, conditional logging/metrics with collectives, and dynamic model branches implemented incorrectly. If this begins exactly after a code/config rollout, this hypothesis becomes stronger. If the run was unchanged for 20K steps, a rare data-dependent branch is still possible.

**Dense Transformer training should generally have synchronized communication structure.** Unlike highly dynamic models, a dense Transformer normally executes the same layer graph across ranks. Therefore if collective mismatch appears suddenly at step 20K, ask: Was there a dynamic sequence-length path? A special data type? A checkpoint/evaluation branch? Gradient-skipping path? NaN/overflow handling path? Rare conditional branches are especially suspicious.

**Now treat the loss spike independently.** The key question:

**Was the loss spike real, or did logging/aggregation break?**

Inspect per-rank local losses before global reduction. If only a subset of ranks produces huge loss: possible bad data shard. If every rank jumps simultaneously: likely optimizer/model/global numerical issue. If dashboard only changes but raw rank losses do not: metrics pipeline issue. Never assume the visualization is ground truth.

**Per-rank local loss.** Suppose DP group has 64 ranks. Normal local losses: $2.3\pm0.1$. At failure: rank 17: 80. Others: 2.3. That strongly suggests localized data/sample corruption or rank-specific numerical/hardware issue. The global average may rise significantly depending reduction. This is very different from all ranks simultaneously reaching: 20. 

**Examine loss before and after reduction.** If local token counts differ because of packing/padding, ensure the global loss uses correct token weighting:

```math
L = \frac{ \sum_r \sum_{i\in r} \ell_i }{ \sum_r N^{\mathrm{valid}}_r }
```

A bug that averages per-rank means equally can change effective weighting when valid-token counts shift. A rare malformed batch can expose such a bug.

**Check token count and batch composition.** At the anomalous step log: dataset shard IDs, document IDs, token counts, sequence lengths, mask statistics, domain/source. Look for unexpected: all-padding samples, zero valid tokens, extreme sequence lengths, corrupted token IDs, bad attention masks, data-source transition. Training-data lineage is what makes this possible.

**Bad data can cause both loss spike and performance collapse.** Suppose a corrupted shard produces unusually long or pathological sequences. It can: increase loss, change compute profile, cause memory pressure, trigger kernel slow path. Thus one data event could explain: $\mathrm{loss}\uparrow$ and $\mathrm{MFU}\downarrow$. If memory pressure or kernel hangs then causes rank skew, it could indirectly produce NCCL timeouts too. One common cause is possible.

**But ordinary high-loss data should not normally create NCCL failure.** A difficult text batch may increase loss. But Transformer compute graph remains approximately same. So if communication timeouts appear, I would not accept: “The data was hard.” as a sufficient explanation. The data would need to trigger some pathological implementation condition: bad shape, OOM, NaN path, kernel bug, extreme imbalance. Always ask for the mechanism.

**Check gradient norm.** Track: $\Vert g_t\Vert_2$. If loss spikes with $\Vert g_t\Vert\rightarrow10^3\times$ normal, optimization may be unstable. If loss spikes but gradient norms stay normal, maybe data-domain shift or logging issue. If gradients become NaN/Inf, locate first non-finite layer. Do not wait until optimizer state is corrupted.

**Global gradient clipping.** If clipping threshold: c, gradient becomes:

```math
g' = g \min\left( 1, \frac c{\|g\|} \right)
```

Monitor clipping frequency. If historically: 0.1% of steps clip and suddenly: 100%, that is a strong optimization signal. But clipping may mask root cause and allow corrupted training to continue. It is protection, not diagnosis.

**Check update-to-weight ratio.** For parameter tensor W: $R_W = \frac{ \Vert\Delta W\Vert }{ \Vert W\Vert }$. A sudden jump identifies unusually large optimizer updates even if raw gradient norms look plausible. Adam's moments can transform gradients significantly. This helps identify optimizer-state corruption.

**Inspect optimizer moments.** For AdamW:

```math
m_t = \beta_1m_{t-1} + (1-\beta_1)g_t
```

```math
v_t = \beta_2v_{t-1} + (1-\beta_2)g_t^2
```

Update roughly:

```math
\Delta\theta \propto \frac{m_t} {\sqrt{v_t}+\epsilon}
```

If $v_t$ is corrupted toward zero for some shard, update magnitude can explode. A checkpoint corruption or optimizer bug can create loss spike even with ordinary current gradients.

**Learning-rate schedule.** Verify actual LR at incident: $\eta_t$. Do not trust intended configuration. Maybe scheduler incorrectly restarted after resume. Maybe warmup/decay boundary was computed in steps instead of tokens. Maybe global batch changed without corresponding schedule semantics. A sudden LR increase can immediately destabilize loss.

**Step 20,000 may correspond to a schedule boundary.** Always ask whether something special happens at 20K. Examples: end of warmup, sequence-length transition, new dataset phase, optimizer hyperparameter change, checkpoint/evaluation cadence, curriculum transition. An incident occurring at a round step number is suspicious. Infrastructure does not usually care about aesthetically pleasing integers. Training schedules do.

**Sequence-length transition example.** Suppose training moves: $2K\rightarrow8K$ at step 20K. Effects: activation memory rises, attention compute rises, microbatch may shrink, communication-computation overlap changes, data loader changes, loss distribution changes. If configuration did not retune accumulation/pipeline schedule, MFU can collapse. If memory becomes marginal, some ranks may OOM/hang and create collective timeouts. This could explain all three symptoms.

**Dataset mixture transition.** Maybe first 20K steps use: general web. At 20K: code/math-heavy phase. Loss can change because domain difficulty changes. But MFU should not collapse unless shapes/data pipeline differ. Again, separate statistical loss shift from systems slowdown.

**Check loss by domain/source.** If global loss jumps because source mixture changes: $L_{\mathrm{global}} = \sum_k w_kL_k$. Suppose code loss historically: 3.0 and web: 2.0. Increasing code mixture raises aggregate loss without model degradation. This is not numerical instability. Per-domain validation makes this obvious.

**Check whether model quality actually degraded.** Run a small held-out validation from last known-good and current suspect checkpoint. If training loss spiked solely due data composition while validation remains normal: not necessarily corruption. If held-out losses across domains also degrade abruptly: weights likely damaged. This determines whether rollback is required.

**First-nonfinite instrumentation.** For suspicious reproduction, inspect: inputs, attention scores/output, normalization outputs, MLP outputs, loss, gradients. Goal:

**find the first tensor that becomes NaN/Inf**

rather than the final loss where corruption becomes visible. Do not run extremely expensive anomaly instrumentation across the full 4096-GPU production job unless needed. Reproduce on a smaller controlled slice where possible.

**Forward versus backward non-finite.** If first NaN appears during forward: likely activation/numerical/kernel/data issue. If forward finite but first NaN in backward: gradient/kernel issue. If gradients finite but optimizer output nonfinite: optimizer state/update issue. This decomposition drastically reduces search space.

**BF16 does not make NaNs impossible.** BF16 has FP32-like exponent range: good for avoiding overflow relative to FP16. But you can still generate NaNs from invalid operations such as 0/0, $\log(-x)$, $\sqrt{-x}$, unstable normalization, bad custom kernel, overflow in FP32 accumulations at extreme values. Do not say: “BF16 can't overflow.” It is more robust, not invulnerable.

**Softmax numerical stability.** Attention softmax should use stabilized computation:

```math
\mathrm{softmax}(x_i) = \frac{ e^{x_i-m} }{ \sum_j e^{x_j-m} }
```

where $m=\max_jx_j$. Fused attention kernels handle this internally. If a custom attention kernel has edge-case bug for certain mask/shape, a rare sequence could trigger NaN. This is especially plausible if incident aligns with unusual sequence length.

**Normalization stability.** For RMSNorm:

```math
\mathrm{RMS}(x) = \sqrt{ \frac1d\sum_i x_i^2+\epsilon }
```

If activations explode or epsilon handling is incorrect, normalization may become problematic. Monitor activation RMS per layer. A sudden divergence in one layer can identify origin.

**Gradient norm by layer.** Instead of only global: $\Vert g\Vert$, track coarse layer buckets:

```math
\|g^{(1:10)}\|, \quad \|g^{(11:20)}\|, \dots
```

This localizes instability without storing all tensors. If one block's norm spikes first, inspect it. The same applies to activation RMS.

**Hardware corruption.** GPU hardware errors can cause computation failures. Modern accelerators detect many memory errors, but not every pathological condition appears as an obvious crash. Inspect device telemetry for ECC events, link errors, resets, thermal/power throttling, and driver/kernel errors. If anomalies map to same nodes as NCCL timeouts, hardware becomes strong hypothesis.

**Thermal throttling.** Suppose one GPU temperature/power limit causes clock drop. Its kernels become slower. Other TP/DP ranks wait. MFU falls. Eventually watchdog/collective timeout may occur. Loss itself should normally remain numerically correct. Therefore thermal throttling can explain: $`\mathrm{MFU}\downarrow + \mathrm{NCCL}~\mathrm{timeout}`$, but not necessarily: $\mathrm{loss}\uparrow$. You may have two concurrent incidents, or the loss “spike” could be unrelated logging/data variation. This kind of causal skepticism is important.

**A single root cause is attractive—but don't force it.** Possible common causes: bad node → corrupted computation → bad gradients + straggler + timeout. pathological batch → numerical instability + slow kernel + timeout. sequence-length transition → loss distribution shift + memory/compute increase + communication timeout. But also plausible: network degradation caused MFU/timeouts while simultaneously a scheduled data-mixture shift caused loss jump. Incidents can overlap. Use evidence, not storytelling.

**NCCL timeout and gradient correctness.** In ordinary synchronous data-parallel training, if a required all-reduce fails entirely, the optimizer step should not safely complete. The process typically errors/hangs rather than applying “half an all-reduce.” Therefore an NCCL timeout does not automatically imply silently averaged wrong gradients. This is important. If loss corruption occurred before the timeout, look elsewhere. A buggy recovery path or custom distributed logic could differ, but that would need evidence.

**Partial optimizer steps are dangerous.** If custom system lets some ranks update while others fail, replicas diverge. For rank i:

```math
\theta^{(i)}_{t+1} \neq \theta^{(j)}_{t+1}
```

Then subsequent collectives/computation become invalid. A well-designed synchronous trainer should ensure optimizer step is globally coordinated. After distributed failure, resume from a globally consistent checkpoint rather than guessing which ranks advanced.

**Check parameter checksum divergence.** For forensic debugging, compute lightweight checksums/norms of selected parameters across DP replicas. If identical replicas should contain same parameter slice: $\mathrm{hash}(\theta_r)$ or tensor norms should match. If replicas diverged, a partial update or memory corruption occurred. Do not do massive full-model hashing every step in production, but sampled consistency checks can be useful.

**Dataset shard imbalance can create stragglers.** If samples are variable-length/unpacked, one rank may receive much more token work. Example: rank A: 2M valid tokens. rank B: 4M. Synchronous step waits for B. Packing/bucketing should make workloads similar. Inspect: tokens/rank/step. At 20K, perhaps a bad shard contains unusual long records.

**Pipeline imbalance.** With PP stages:

```math
T_{\mathrm{step}} \approx \max_jT_{\mathrm{stage},j} + \mathrm{bubble}
```

If one stage slows due to data shape or hardware, all pipeline stages wait. Monitor stage-level forward/backward timings. A single slow PP stage can collapse MFU without obvious average GPU utilization pattern.

**Bubble changes.** Pipeline efficiency roughly $\eta \approx \frac{m}{m+p-1}$. If a configuration transition reduces microbatch count m, bubble increases. Example: before: $m=64,p=8$ $`\eta=\frac{64}{71}\approx90\%`$.
After memory pressure forces: $m=8$, $`\eta=\frac8{15}\approx53\%`$.
That can produce a huge MFU drop. This could happen after sequence length increases.

**Communication overlap can disappear.** Healthy configuration: gradient all-reduce overlaps backward. Exposed communication: $T_{\mathrm{comm},\mathrm{exposed}}\approx0.2s$. After bucket/order/config change: 1.0s. Same network, much lower MFU. Inspect timeline rather than only aggregate bytes. A change in compute duration can also expose communication previously hidden.

**Example: longer communication with unchanged bandwidth.** Suppose backward becomes 20% faster after a kernel update. All-reduce duration unchanged. Previously fully hidden. Now part of it extends beyond backward. MFU may unexpectedly fall even though communication itself didn't get slower. Performance is about overlap on the critical path.

**Check DP bucket readiness.** Track when gradient buckets become ready. If one layer's backward slows, later collective schedule shifts. Potential causes: activation recomputation, kernel shape, load imbalance. Bucket-level traces are more useful than one “NCCL time” number.

**Data-loader starvation.** If data pipeline stalls, GPUs may reach synchronization at different times. But would it create NCCL timeout? Potentially if one rank's batch fetch stalls long enough before entering forward/backward. Other ranks eventually wait at collectives. Check per-rank: $T_{\mathrm{datawait}}$. A broken storage node could therefore manifest as an apparent communication timeout later.

**How to distinguish I/O starvation.** GPU timeline shows idle period before forward. Data-loader readiness delayed. Collective itself begins only after straggler eventually computes. Network metrics normal. Then root cause is data. This is why distributed training observability needs the entire step pipeline.

**Checkpoint interference.** Maybe every 20K steps the job saves a full checkpoint. Checkpoint I/O saturates network/storage fabric also used by training. MFU drops. If NCCL shares oversubscribed network path, communication can degrade enough to timeout. This is a very plausible systems incident. Then what about loss spike? Could be merely coincident logging artifact, or checkpoint/resume bug if training resumed incorrectly. Again, inspect timing.

**Shared network contention.** Suppose: training collectives and: checkpoint uploads share the same oversubscribed fabric. Checkpoint: 2TB. Hundreds of nodes write simultaneously. Effective bandwidth for NCCL drops. Solution: traffic isolation/QoS, staggered/asynchronous checkpointing, local staging, separate storage fabric. Infrastructure services can interfere with the training critical path.

**Evaluation jobs can also interfere.** If evaluation jobs launched on same nodes/network and consume GPUs/CPU/storage unexpectedly: training performance falls. At large scale, resource isolation matters. Check cluster-level concurrent workload events at incident time. Maybe no training code changed at all.

**Shared filesystem metadata storm.** Thousands of ranks simultaneously opening many small files can overwhelm metadata server. Some ranks stall. Others reach collectives. Timeout. Pretokenized large sequential shards avoid this. This is a classic data-pipeline scaling failure.

**Sequence-length-dependent kernels.** Some fused kernels may use different implementations depending on shape. At $S\le4096$ fast kernel. At S>4096 fallback kernel. A batch crossing shape threshold could create sudden slowdown. Profile actual kernel selection around incident. This is particularly relevant with dynamic shapes.

**CUDA graph invalidation.** If training uses captured CUDA graphs for stable shapes, a new shape may force uncaptured path or recapture. That could reduce performance. Usually not enough for NCCL timeout by itself, but it can amplify other stragglers. Again, configuration transitions matter.

**Dynamic compilation.** A new tensor shape can trigger runtime compilation. One rank compiling while others wait could produce temporary stall. If compiled artifacts/caches differ per node, only some ranks may stall. At step 20K after first occurrence of unusual sequence shape, this is plausible. Warm/compile common shapes before large training where possible.

**Network diagnosis.** If evidence points to fabric, inspect collective microbenchmarks and counters. Questions: Does all-reduce bandwidth fall globally? Only between certain nodes? Only large message sizes? Only one collective type? Does point-to-point PP traffic also degrade? Are retransmits/errors elevated? Can a standalone collective benchmark reproduce on the suspect allocation? This localizes network versus application.

**Do not benchmark after destroying the topology evidence.** If scheduler immediately reallocates completely different nodes, the fault may vanish. Before releasing suspect nodes, capture identifiers and, where operationally safe, run diagnostics on them. Preserve evidence while protecting the main run. You may quarantine those nodes from future allocations.

**Ring all-reduce intuition.** For gradient payload: G across: N ranks, ring all-reduce communicates roughly $2\frac{N-1}{N}G$ bytes per worker. For large N: $\approx2G$. Thus per-rank bytes do not grow linearly with N, but latency/topology/contention can still worsen. This helps reason about whether observed scaling is plausible.

**Hierarchical collectives.** At large scale: intra-node reduce $\rightarrow$ inter-node reduce $\rightarrow$ intra-node broadcast/all-gather. This exploits fast local links. If topology mapping breaks, traffic may unexpectedly leave the node. Check communicator topology/configuration. A scheduler change can degrade communication without training-code changes.

**Network oversubscription.** Suppose jobs grew from one rack to multiple racks. Inter-rack bandwidth may be oversubscribed. Healthy for: 64 GPUs. Poor at: 512. But in our incident the job was healthy for 20K steps. So a static oversubscription design is less likely unless another workload began sharing fabric or routing changed dynamically. Time dependence should influence priors.

**Time correlation is evidence.** A good incident debugger asks: “What changed at that exact time?” Possibilities: training state transition, data source, scheduler event, checkpoint, other cluster workload, network maintenance, firmware issue, temperature/environment. The timestamp is often more informative than the generic symptom.

**A useful hypothesis table.** I would mentally construct something like:

| Hypothesis | Loss spike | MFU drop | NCCL timeout |
|---|---|---|---|
| Bad data | Yes | Maybe | Indirectly |
| LR/optimizer instability | Yes | Maybe | Unlikely |
| Network degradation | No direct | Yes | Yes |
| GPU straggler | Maybe | Yes | Yes |
| Seq-length transition | Yes/expected | Yes | Possible |
| Checkpoint network contention | No direct | Yes | Yes |
| Collective mismatch | Not necessarily | Yes | Yes |
| Metrics bug | Apparent only | No | No |

This prevents tunnel vision.

**Incident containment decision.** If the loss continues exploding or any non-finite state appears:

**stop optimizer progress.**

If only communication performance degraded but numerical state remains healthy: you might temporarily continue if SLO/cost permits. But repeated NCCL timeouts usually make the run unstable anyway. For a very expensive training run, preserving a clean recovery point outweighs squeezing a few more steps.

**Save a forensic snapshot separately.** If possible, save suspect state under:

```text
forensics/step_20007/
not as:
latest_good/
```

Why? The bad state may contain useful optimizer/tensor evidence. But it should never be selected automatically for resume. Separate:

**diagnostic checkpoint**

from:

**recovery checkpoint.**

**Identify last durable clean checkpoint.** Suppose checkpoints: 18K, 19K, 20K. 20K is suspect. 19K verified good. Resume candidate: 19K. But before burning more cluster time, reproduce incident around the same data window if possible. Do not blindly restart full 4096-GPU run and hope.

**Reproduction strategy.** Create controlled replay from $`\mathrm{checkpoint}_{19K}`$ using exact: RNG state, data order, scheduler state, learning rate. Ideally on original topology or representative smaller topology where possible. Questions: Does loss spike at same sample? Does slowdown recur? Do NCCL failures recur only on original nodes? These separate data/model from hardware.

**Replay on different hardware.** Suppose exact same batch/model state on clean hardware reproduces loss spike but not NCCL timeout. Then likely: loss issue = data/optimization. timeout issue = hardware/network. You have two incidents. This is a very valuable outcome. Never force them into one cause.

**Replay same hardware with different data.** If hardware still times out on ordinary batches: strong infrastructure evidence. If only the suspect batch triggers: shape/kernel/data path is likely. Controlled perturbations are the scientific method applied to production debugging.

**Bisect the data window.** If exact offending batch unknown, replay: 19,900-20,000. Binary-search or progressively narrow. Because training state changes each step, pure batch bisection is not always straightforward. But you can often inspect per-batch statistics or replay sequentially from a nearby checkpoint. Frequent checkpoints improve debuggability in addition to recovery.

**Isolate the exact sample.** Once a suspect global batch identified: run model forward on individual microbatches/samples. Find which document/sequence produces anomaly. Inspect: token IDs, attention mask, length, metadata. Maybe token IDs exceed vocab due corrupted tokenizer shard. Maybe loss mask has no valid tokens. Maybe a malformed document creates extreme repetition. This turns “training exploded” into concrete data bug.

**Token IDs must satisfy vocabulary bounds.** If vocab: V, every token: $`0\le \mathrm{token}_i< V`$. Out-of-range should normally hard fail embedding lookup. Silent remapping would be worse. Input validation can cheaply catch many data corruptions before GPU training.

**Attention mask correctness.** A broken causal mask can allow future-token leakage or all-masked rows. All-masked softmax requires careful handling. If logits become $-\infty$ for every position, unstable implementation could generate NaNs. Validate masks at data/kernel boundaries.

**Loss-mask correctness.** If all target tokens masked: $N_{\mathrm{valid}}=0$, computing: $\frac{\sum \ell_i}{N_{\mathrm{valid}}}$ gives division by zero. This may only occur on rare malformed packed sequence. This is exactly the kind of edge condition that can appear after tens of thousands of steps.

**Sequence packing bugs.** Packing multiple documents requires: EOS handling, position IDs, loss masks, optional attention boundary masks. A corner case crossing shard/document boundary can create malformed training sample. Data pipelines should have property tests: no zero-valid-token sequence, correct positions, valid IDs, expected boundaries. Preventing rare failures is cheaper than diagnosing them at 4096 GPUs.

**Dataset corruption due partial shard.** Suppose object store returns truncated/corrupted shard because ingest process published before completion. One rank reads garbage. Solution: immutable shard with checksum, atomic manifest publication. Training should verify hash. This ties back to secure/reproducible data architecture.

**Hardware versus data via rank correlation.** If the same data sample fails regardless of rank/hardware: data/model. If different samples fail whenever they land on one physical GPU/node: hardware. This is one of the most powerful discriminators. You need enough metadata to connect:

```math
\mathrm{sample}\rightarrow \mathrm{rank}\rightarrow \mathrm{GPU}
```

**Optimizer-state corruption via checkpoint resume.** Maybe run was “healthy for 20K steps” since last restart? Clarify whether step 20K is absolute or after resume. If incident occurs shortly after resume: check optimizer shard mapping. A bad reshard can assign wrong moment tensors to parameters. Weights initially look fine. A few optimizer steps later: loss diverges. This is a subtle but realistic distributed-training failure.

**Verify checkpoint reshard mapping.** For each parameter shard: parameter ID, shape, offset, optimizer state mapping. A topology change such as $\mathrm{TP}=8\rightarrow \mathrm{TP}=4$ requires correct reconstruction. Unit-test reshard offline. After resume, compare selected parameter/optimizer checksums against reference. Do not trust large checkpoint transformation blindly.

**LR scheduler resume bug.** Suppose checkpoint resumes global step incorrectly: $20K\rightarrow0$. Scheduler enters warmup again or jumps to peak. Loss may destabilize after some interval. Always persist: global optimizer step, tokens seen, scheduler state. At trillion-token scale, token-based schedule is often clearer than epoch-based.

**Gradient accumulation bug.** Suppose accumulation factor: $A=16$. If one code path forgets to divide accumulated loss/gradient appropriately, effective gradient may become $16\times$ too large. Could trigger only after dynamic batch transition. Validate gradient equivalence against a small reference implementation. Distributed systems optimizations must preserve algorithm semantics.

**Missed no_sync/extra synchronization.** A change in gradient-accumulation synchronization can also hurt MFU. If every microbatch suddenly performs full DP synchronization instead of only final microbatch: communication increases by approximately $A\times$. Loss may remain correct. NCCL pressure increases dramatically. If code/config switched around step 20K, this is a plausible MFU+timeout cause.

**Accumulation equivalence test.** Compare: one large batch versus:

A microbatches accumulated. Gradients should match within expected numerical tolerance:

```math
g_{\mathrm{large}} \approx \frac1A \sum_{i=1}^{A}g_i
```

This belongs in pre-production test suite.

**Global batch-size change.** If DP world size shrinks after node failure but accumulation is unchanged, global batch changes. This affects: optimization, LR assumptions, loss variance. Elastic DP frameworks must explicitly define how optimizer semantics respond. For fixed TP/PP large training, it is often safer to restart with consistent world size.

**Network timeout settings.** Increasing timeout can mask slow network but not fix it. If a legitimate operation now takes: 40s instead of 1s, raising watchdog to 5 minutes simply wastes more cluster time. Timeout tuning is appropriate only if normal operation legitimately exceeds current threshold. Do not treat timeouts as the disease.

**Communication retry is tricky.** Retrying arbitrary collective after partial failure is not like retrying an HTTP GET. Ranks must remain globally synchronized. If communicator state is compromised, safest action is often abort the distributed job and resume from consistent checkpoint. Distributed training prefers fail-fast consistency over clever partial recovery.

**NCCL watchdog behavior is useful.** A watchdog prevents indefinite hangs. In a 4096-GPU cluster, one wedged rank otherwise wastes the whole allocation forever. Timeout should be long enough for worst valid collective but short enough to bound lost cluster time. Set from measured tail, not arbitrary huge number.

**Hardware quarantine.** If node repeatedly causes timeouts: remove it from scheduler pool. Run diagnostics separately. Do not repeatedly donate a million-dollar training run to a suspicious machine. Cluster health management should retain a bad-node score/history.

**Node burn-in.** Replacement nodes can run: GPU stress, memory tests, collective microbenchmarks, NVLink tests before rejoining large jobs. A short validation job is cheap compared with ruining a frontier training run.

**Network fault domain isolation.** If one switch/rack is suspect: exclude whole failure domain if necessary. A single healthy-node replacement may not solve shared network issue. Topology-aware operations matter.

**If root cause is bad data.** Fix ingestion. Remove offending shard. Invalidate downstream dataset manifest. Produce $`\text{dataset-v}_{\mathrm{new}}`$. Resume from last checkpoint before exposure. If only one bad batch and weights remained healthy due clipping, you could theoretically continue—but for a frontier run, evidence must be strong. Data lineage determines blast radius.

**If root cause is optimizer instability.** Possible remediation: restore last clean checkpoint, fix LR/scheduler, adjust clipping, fix numerical kernel, possibly lower LR. But “lower LR” should follow evidence such as update-norm/gradient instability. It is not a generic first response.

**If root cause is network contention.** Mitigations include isolate checkpoint traffic, change topology placement, drain bad fabric, use hierarchical collectives appropriately, or reduce concurrent external network load. Then rerun communication benchmark before restoring full job. Validate the fix outside the expensive training run.

**If root cause is GPU straggler.** Drain suspect node. Replace the entire affected logical replica group if needed. Resume from clean checkpoint. Check scaling returns to baseline: $`\mathrm{MFU}\approx47\%`$. Do not accept “it seems faster now”; compare per-stage metrics.

**If root cause is pipeline imbalance.** Retune: microbatch count, stage partitioning, activation checkpoint boundaries. Perhaps one stage has heavier layers or longer runtime. Ideal PP stage compute should be approximately balanced:

```math
T_{\mathrm{stage},1} \approx T_{\mathrm{stage},2} \approx\dots
```

The slowest stage determines throughput.

**If sequence length changed.** Recompute capacity. Attention compute roughly grows: $O(S^2)$ for full self-attention component. Activation/KV-like quantities grow roughly O(S) for many tensors. Going: $4K\rightarrow8K$ can approximately quadruple attention score work while doubling many sequence-proportional buffers. You cannot treat it as a minor config change.

**Estimate expected MFU change before blaming infrastructure.** If longer sequence changes arithmetic intensity, kernel shapes, microbatch, and pipeline schedule, baseline MFU may legitimately differ. Compare observed: 28% against expected for that new configuration, not the old 47% blindly. Performance regressions need an appropriate baseline.

**Validation after fix.** Before full-scale restart: reproduce the prior failure condition on small/medium scale. Pass the suspect data batch. Run collective stress test. Run multiple steps. Check: loss, grad norm, update norm, MFU, communication. Then progressively scale:

```math
8\rightarrow64\rightarrow512\rightarrow \mathrm{full}
```

Do not jump from unit fix straight to thousands of GPUs.

**Canary the infrastructure fix.** If network firmware or collective config changed, use a smaller distributed job first. Infrastructure changes can create new failure modes. Treat them like software releases. At frontier scale, cluster configuration is part of the ML system.

**Restart validation.** After resuming full job, compare against historical baseline for first several hundred steps. Monitor: loss trajectory, validation, gradient norm, MFU, collective p99, per-rank stragglers. The incident is not closed because process launched successfully. Closure requires stable return to expected behavior.

**Postmortem.** Document: timeline, impact, root cause(s), why safeguards failed, mitigation, permanent prevention. For example: A malformed zero-target packed sequence caused a NaN on one TP rank; error handling caused that rank to abort before a DP collective, which surfaced as NCCL timeout. Data-pipeline validation lacked a nonzero-valid-token invariant. That is much stronger than: “NCCL failed.” The visible timeout was downstream symptom.

**Turn incidents into tests.** If cause was malformed mask: add unit/property test. If bad node: add preflight health check. If checkpoint traffic contention: add bandwidth isolation/load test. If schedule boundary: add transition test. Every serious failure should improve the system's regression suite.

**Preventive observability.** A strong training platform should always log enough to answer: Which rank slowed first? Which physical node/rack? Which data shard/sample? Which collective? Which layer? What were gradient/update norms? What model/data/checkpoint versions? Without this, every incident becomes forensic guesswork. Observability is part of training architecture.

**Don't log every tensor.** That would destroy performance/storage. Use tiers. Always-on lightweight: loss, grad norm, activation summaries, timings, hardware counters. On anomaly: increase sampling/detail. On deterministic replay: full tensor instrumentation. This is progressive observability.

**Triggered diagnostics.** For example, if $`\mathrm{loss}_t > \mu_{\mathrm{loss}}+k\sigma`$, or gradient non-finite: capture: batch IDs, layer summaries, per-rank norms. If communication exceeds threshold: capture collective entry/exit timings. This gives detailed evidence only when needed.

**Strong interview answer: first 60 seconds.** I would answer: “I would not assume the three symptoms have one cause. First I would stop any obviously corrupt optimizer progress, protect the last known-good checkpoint, and align loss, MFU, collective timings, per-rank step times, data IDs, and hardware telemetry around the first anomalous wall-clock timestamp. The first question is which signal changed first.” Then: “For the MFU/NCCL side, I would distinguish collective arrival skew from actual fabric transfer time. If most ranks enter the collective early and wait for one rank, NCCL is exposing a compute/data/hardware straggler. If all ranks enter together and completion time grows, I investigate fabric/topology directly.” Then: “For the loss spike, I inspect per-rank local losses, gradient norms, update-to-weight ratios, LR, optimizer state, and the exact training samples. I want to know whether the first anomaly is in forward activations, backward gradients, or optimizer update.” That is a very strong opening.

**Then explain causal separation.** Continue: “A network problem can explain MFU collapse and NCCL timeouts but normally not a real loss spike, while a difficult batch can explain loss but normally not a collective failure. So I would actively test whether this is two coincident failures. Exact replay of the suspect data/checkpoint on clean hardware is one of the fastest ways to separate data/model causes from infrastructure causes.” This is the key reasoning move.

**Interviewer: “Why not just restart from the previous checkpoint?”.** Because you lose the opportunity to reproduce and root-cause. If the failure is deterministic data: it will recur. If it is hardware: you may allocate the same bad node. If optimizer state is already corrupt: choosing wrong checkpoint may reintroduce problem. First protect the run, then gather enough evidence to avoid repeated failure.

**“But the cluster is extremely expensive. Shouldn't you restart immediately?”.** Mitigate quickly, but not blindly. You can simultaneously quarantine suspect nodes and prepare resume from last clean checkpoint while a smaller replay job investigates. The objective is minimizing:

**expected total lost GPU-hours**

not maximizing speed of pressing “restart.” Five minutes of disciplined triage can save another 10,000 GPU-hours.

**“How do you know whether the loss spike damaged the model?”.** Compare: held-out loss, parameter/update norms, subsequent loss if safely replayed. If one bad step applied a massive optimizer update, rollback. If alert was purely due domain-mixture change and weights remain healthy, no damage. The loss value itself does not tell you.

**“What if gradients were clipped, so no NaN occurred?”.** Clipping can limit immediate damage but still apply a direction dominated by bad data. Inspect: clipping frequency, update norm, validation. A finite update is not necessarily a good update. Rollback decision should consider model-quality effect.

**“Why inspect update norm in addition to gradient norm?”.** Adaptive optimizers transform gradients through moments. A moderate gradient can create large update if second moment is anomalously small. Conversely, huge raw gradient may be heavily normalized. The parameter update is what actually changes the model.

**“What if loss spikes but immediately returns to normal?”.** Could be: hard batch, bad sample, temporary numerical event. Do not dismiss it automatically. Check whether: validation shifted, optimizer moments affected, grad clipping happened. A transient training-loss spike can still leave lasting optimizer/model impact.

**“What if one data rank has a bad sample? Isn't DP averaging enough?”.** If DP degree: 64, one rank contributes roughly 1/64 of global gradient under equal weighting. But an extreme gradient can still dominate. Gradient clipping may be global after reduction. Also, bad sample can trigger NaN, which contaminates the reduction entirely: $\mathrm{finite} + \mathrm{NaN} = \mathrm{NaN}$. One rank can poison all.

**“Can hardware errors cause wrong loss without crashing?”.** Some hardware faults are detected explicitly, but hardware/kernel/driver issues can produce abnormal results or hangs. I would not assume silent corruption is common, but if loss anomaly maps repeatedly to a physical GPU regardless of data, hardware becomes compelling. Always distinguish likelihood from possibility.

**“What if NCCL timeout only happens after NaN?”.** Maybe one rank takes an error path. For example: detects non-finite, skips backward/collective, others continue into collective. Now they hang. This is a software synchronization bug in NaN handling. All ranks must make globally consistent decision about skipping an optimizer step. This is a subtle but excellent distributed-training failure mode.

**Coordinated overflow handling.** If one rank detects invalid gradient, reduce a global flag: $`\mathrm{bad} = \mathrm{OR}_r(\mathrm{bad}_r)`$. Then all ranks: skip step or: abort consistently. Never let each rank independently decide whether to participate in collectives/optimizer. Distributed error paths must themselves be synchronized.

**“What if one rank OOMs?”.** Other ranks may block in later collective. The OOM rank often logs the true first error. Therefore when many ranks report NCCL timeout, search all logs for earliest non-NCCL error. The first error is often more informative than the thousands of secondary timeout messages. This is a key practical rule.

**Earliest-error principle.** In distributed failure: rank 42: CUDA OOM then 511 ranks: collective timeout The root cause is probably OOM. Aggregate log volume can mislead because downstream symptom is replicated across ranks. Sort errors by timestamp.

**“What if all logs only show timeout?”.** Then inspect: host/kernel logs, GPU management telemetry, scheduler events, fabric counters. One process may have crashed without flushing application logs. Observability cannot rely solely on Python stdout.

**“Would you enable synchronous CUDA execution?”.** For production full-scale run, not by default—it can severely reduce performance. For controlled reproduction, forcing more synchronous error reporting can help identify the exact failing kernel. Use expensive diagnostics in small reproductions rather than permanently harming throughput.

**“Would you use PyTorch anomaly detection?”.** For targeted small reproduction, yes if useful. For a frontier full-scale training run, full anomaly detection is too expensive. Prefer lightweight finite checks and layer summaries always-on, then detailed anomaly instrumentation in reproduction. This is the correct operational trade-off.

**“How would you detect first non-finite cheaply?”.** After critical layers/buckets, reduce a boolean: isfinite(tensor). Or sample selected activation/gradient statistics. But every additional synchronization costs performance. Use strategic checkpoints rather than checking every tensor every iteration. Diagnostics have overhead.

**“How do you prevent data corruption from reaching GPUs?”.** Immutable shards. Checksums. Schema/token validation. Atomic manifests. Offline packing validation. Random sample audits. Training-time sanity checks. Defense in depth. It is far cheaper to reject a malformed shard during preprocessing than after 20K frontier training steps.

**“How do you prevent a bad node from repeatedly joining jobs?”.** Scheduler maintains health history. After repeated ECC/link/timeouts: quarantine. Require burn-in diagnostics before reinstatement. Fleet health is an operational database, not tribal knowledge.

**“What if MFU falls but step time is unchanged?”.** Then perhaps the numerator/measurement changed. Maybe sequence/token count per step dropped. MFU counts model FLOPs. If variable sequence lengths or padding changed, useful model FLOPs may change. Always verify metric definition. A monitoring bug is possible.

**“What if loss rises because batch size shrank?”.** Smaller effective batch increases gradient noise. Training loss may become noisier. If LR is not adjusted, optimization may become less stable. A capacity workaround can therefore indirectly affect numerical behavior. Systems and optimization cannot be diagnosed independently.

**“Could a network problem change the effective batch?”.** If some framework elastically removes failed workers and continues: yes. DP world size shrinks. If accumulation unchanged: $B_{\mathrm{global}}\downarrow$. Then optimization dynamics change. But fixed large-model training often restarts instead because TP/PP groups are not trivially elastic. Explicitly know your framework's semantics.

**“Would you continue after one node is lost?”.** If architecture is fixed: probably restart after replacing the failed failure domain. Continuing with malformed TP/PP topology is unsafe. If only DP replica can be dropped and training framework supports synchronized elastic resizing, it may be possible—but batch/LR semantics must be handled. Do not claim seamless elasticity by default.

**“What should the training platform alert on?”.** Critical alerts: non-finite loss/gradients, loss deviation beyond expected envelope, MFU/step-time regression, collective p99, per-rank stragglers, data wait, GPU hardware errors, checkpoint failure. But pages should correspond to actionable incidents. Not every small loss fluctuation warrants waking an engineer.

**SLOs for training.** Training systems can have internal SLOs such as MFU>45% for target configuration, checkpoint success: >99.9%, data starvation: <0.1% of step time, restart MTTR: <30min. Operational discipline applies to offline compute too.

**Cost of MFU regression.** Suppose 4096 GPUs. Training normally takes: 14 days at 47% MFU. If sustained useful throughput falls proportionally to 28%:

```math
T_{\mathrm{new}} \approx 14\frac{47}{28} \approx23.5~\mathrm{days}
```

Nearly: 9.5 extra days. Extra GPU-hours:

```math
4096\times9.5\times24 \approx934,000
```

A “performance incident” can have enormous economic impact even without correctness failure.

**This is why MFU alerts matter.** At small scale, a 5% slowdown may be tolerable. At frontier scale: 1% efficiency can equal thousands of GPU-hours. Performance regressions are production incidents. Training infrastructure should treat them seriously.

**Final incident-response algorithm.** When you see:

```math
\mathrm{loss}\uparrow, \mathrm{MFU}\downarrow, \mathrm{NCCL}~\mathrm{timeout}
```

follow:

**1. Preserve last good state**

**2. Find first anomalous timestamp**

**3. Separate numerical, compute, communication, data**

**4. Identify first failing rank/node/sample**

**5. Reproduce on controlled hardware**

**6. Test competing hypotheses**

**7. Fix root cause**

**8. Validate small→ large**

**9. Resume from verified checkpoint**

**10. Turn incident into regression protection**

That sequence is more important than memorizing twenty possible causes.

**The three questions I would keep asking.** First:

**What changed first?**

Second:

**Is this global, rank-local, node-local, rack-local, or data-local?**

Third:

**Can I reproduce it while changing one variable at a time?**

These three questions solve a surprising fraction of distributed-training incidents.

**What separates a medium answer from a senior answer.** A medium answer says: “Check the learning rate and network.” A senior answer notices that NCCL timeout may merely be where a stalled rank becomes visible; checks collective arrival skew rather than only communication duration; preserves a suspect checkpoint separately from a recovery checkpoint; correlates data samples with physical hardware; distinguishes gradient norm from actual optimizer-update norm; considers schedule/data/sequence transitions at the exact step; and actively tests whether the loss incident and the infrastructure incident are independent. That is the level of debugging reasoning expected for frontier training infrastructure.

### Expert check: Integrated Mock 7

**Why a single bad batch rarely explains a lasting spike.** The mock correctly inspects Adam's moments. The rewritten ML Chapter 43 ("Adam's response to a gradient jump") supplies the bound that sharpens this. After a long run of gradients of size $s$, one batch with gradient $rs$ moves a coordinate by at most about 3.3 normal steps under the default $\beta_1=0.9$, $\beta_2=0.999$. The laboratory gives 1.81 at $r=10$, 3.29 at $r=100$ and 3.19 at $r=1000$, against a limit of 3.16 as $r\to\infty$. With $\beta_2=0.95$ the limit is 0.45. A spike that persists therefore needs many coordinates to move together, for example after a quiet period has shrunk the second moment, or a known instability such as attention-logit growth. This explains why large-scale recipes lower $\beta_2$ and monitor logit magnitudes. When rollback is needed, the PaLM procedure restarts from about 100 steps before the spike and skips roughly 200 to 500 batches (ML Chapter 43, Q5).

**Alerting at a stated false-alarm rate.** A spike detector is a hypothesis test run at every step. With Gaussian noise, a $z>4$ rule fires by chance 0.63 times in 20,000 steps, while a $z>6$ rule fires essentially never. Training noise is heavy-tailed, however: with Student-$`t`$ noise of three degrees of freedom and the same variance, $z>6$ fired 12 times in 20,000 simulated steps. The threshold must therefore be set on a robust statistic, such as the median absolute deviation of the log gradient norm, calibrated on the run's own history (ML Chapter 43, "Detecting anomalies at a stated false-alarm rate").

**Silent data corruption is a hypothesis of its own.** "Several nodes", a loss anomaly and no hardware error are compatible with silent corruption: Llama 3 attributes 6 of its 419 unexpected interruptions to it. Without sharded optimizer state, all data-parallel replicas hold bitwise-identical parameters, so comparing a hash of each replica's shard every $k$ steps finds the odd replica and bounds the damage to $k$ steps (ML Chapter 43, "Silent data corruption"). The hypothesis table should carry this row.

**Rubric: what fails the bar.** A candidate fails who restarts before preserving evidence, overwrites the last good checkpoint, reads a NCCL timeout as a network fault without comparing collective entry times across ranks, averages per-rank mean losses when token counts differ, or reaches for gradient clipping as the diagnosis. A candidate passes who builds one timeline, decomposes the 1.68× step-time increase into its terms, separates arrival skew from transfer time, tests the loss spike independently of the slowdown, and names the mechanism and the evidence that would confirm it.

### A follow-up about a worker that was replaced

A job restarts after losing one worker. The new job has the same number of accelerators, but one replica now spans two racks instead of one. The training step slows even after the data loader stabilizes. Compare the old and new rank placement, time the same collective on both layouts, and check how much of that time appears on the critical path. A large transfer that completely overlaps the backward pass has a different cost from one that must finish before the next operation. Verify separately that the saved input position and optimizer state were restored. Fast communication cannot establish that the resumed training run processes the correct batches.

### Global inference follow-up: allocate capacity after losing a region

A service has three regions, each with 60 warmed replicas. One replica can serve 80 requests per second at the tested request mix. The operating target is 75% of that rate, or 60 requests per second per replica. The current traffic rates are 3,500, 3,000 and 2,000 requests per second. Suppose the first region disappears. Can the two survivors accept all its traffic within the operating target?

Each remaining region can handle $60\cdot60=3600$ requests per second at that target. The second region can absorb $3600-3000=600$ more. The third can absorb $3600-2000=1600$ more. Together that is 2,200 requests per second of spare capacity, leaving $3500-2200=1300$ requests per second that need another response. They can be rejected promptly or sent to a pretested lower-cost fallback, if the product allows it.

If every request must keep the original serving path, and the added fleet can be placed where it can take the overflow, the lower bound is $\lceil1300/60\rceil=22$ extra warmed replicas across the survivors. This arithmetic assumes both regions can serve the redirected requests and that their traffic mixes stay comparable. Verify any residency limits and the delay of the rerouted network path. A newly provisioned replica only helps the first few minutes if it can become ready before those requests expire.

```python
from math import ceil

spare = (3600 - 3000) + (3600 - 2000)
overflow = 3500 - spare
assert (spare, overflow, ceil(overflow / 60)) == (2200, 1300, 22)
```

## Laboratory: the numbers in the expert checks

The laboratory recomputes the numbers of the three expert checks: compounding error with and without recovery, the time a 1% canary needs to detect a change in a rare event rate, the corrected speculative-decoding figures with a simulation, the request concurrency, a decode roofline for the fleet, failover headroom, Adam's update after a gradient jump, and the false-alarm rates of spike detectors. It runs on a CPU in a few seconds.

```python
# Laboratory: the numbers behind the expert checks of Integrated Mocks 5-7 (ML Chapters 30, 43, 44; Chapters 69, 77, 89).
import math, numpy as np
from scipy import stats
m131_rng = np.random.default_rng(13101)
# Mock 5. Compounding error: behaviour cloning that cannot recover versus a DAgger-trained policy that can.
def m131_off_steps(eps, T, recover, n=20_000):
    """Mean number of steps spent off the expert's distribution (a proxy for task cost) over an episode of T steps."""
    off = np.zeros(n, bool); cost = np.zeros(n)
    for _ in range(T):
        err = m131_rng.random(n) < eps
        off = err if recover else (off | err)                   # BC: once off, stays off; DAgger: each error is local
        cost += off
    return cost.mean()
for eps in (0.001, 0.01):
    T = 100
    print(f"Mock 5: eps {eps}, T {T}: BC off-distribution steps {m131_off_steps(eps, T, False):.2f} "
          f"(exact {T - (1 - eps) * (1 - (1 - eps) ** T) / eps:.2f}, eps T^2/2 = {eps * T * T / 2:.2f}); DAgger {m131_off_steps(eps, T, True):.2f} (eps T = {eps * T:.2f})")
# Mock 5. Can a 1% canary (100 robots, 16 h/day) detect a doubling of a rare safety event (1 per 10,000 robot-hours)?
lam0, hours_per_day = 1e-4, 100 * 16
def m131_days_to_detect(lam0, ratio, alpha=0.05, power=0.8):
    for days in range(1, 2000):
        mu0 = lam0 * hours_per_day * days
        k = int(stats.poisson.isf(alpha, mu0)) + 1          # reject when count >= k
        if stats.poisson.sf(k - 1, ratio * mu0) >= power:
            return days, k
print(f"Mock 5: canary sees {lam0 * hours_per_day:.2f} events/day; detecting a doubling (one-sided 5%, 80% power) takes "
      f"{m131_days_to_detect(lam0, 2)[0]} days; a 5x increase {m131_days_to_detect(lam0, 5)[0]} days; "
      f"interventions at 1 per 100 robot-hours, doubling: {m131_days_to_detect(1e-2, 2)[0]} day(s)")
# Mock 6. Speculative decoding: tokens per target pass and speedup with draft cost c per draft token (relative to a target pass).
for a, k, c in ((0.9, 8, 0.05), (0.7, 4, 0.05), (0.3, 4, 0.05)):
    toks = (1 - a ** (k + 1)) / (1 - a)
    print(f"Mock 6: acceptance {a}, k {k}: accepted draft tokens {sum(a ** i for i in range(1, k + 1)):.2f}, "
          f"tokens per target pass {toks:.2f}, speedup {toks / (1 + k * c):.2f}")
sim = []
for _ in range(100_000):                                     # check the closed form by simulating acceptance runs
    n = 0
    while n < 8 and m131_rng.random() < 0.9: n += 1
    sim.append(n + 1)
print(f"  simulated tokens per pass at a=0.9, k=8: {np.mean(sim):.2f}")
# Mock 6. Little's law with the mock's own TPOT and output length.
print(f"Mock 6: duration 0.5 s TTFT + 300 x 40 ms = {0.5 + 300 * 0.04:.1f} s; concurrency at 100K req/s = {100e3 * 12.5 / 1e6:.2f}M")
# Mock 6. Decode roofline for a 70B BF16 model on a TP=4 H100 replica (3.35 TB/s HBM each), 4K-token contexts.
W, kv_tok, ctx, bw, peak = 140e9, 327_680, 4096, 4 * 3.35e12, 4 * 989e12
for B in (16, 64, 128, 256):
    t_mem = (W + B * ctx * kv_tok) / bw; t_cmp = 2 * 70e9 * B / (0.5 * peak)
    t = max(t_mem, t_cmp)
    print(f"Mock 6: batch {B:3d}: step {t * 1e3:5.1f} ms (memory {t_mem * 1e3:5.1f}, compute {t_cmp * 1e3:4.1f}); "
          f"{B / t:6,.0f} tokens/s/replica; replicas for 30M tokens/s {30e6 / (B / t):7,.0f}")
print(f"Mock 6: failover headroom with R regions: R/(R-1) = " + ", ".join(f"R={R}: {R / (R - 1):.2f}" for R in (2, 3, 4, 6)))
# Mock 7. Adam's normalized update after a gradient jump of ratio r (bias corrections ignored), and spike-detector false alarms.
def m131_u(r, b1=0.9, b2=0.999):
    return (b1 + (1 - b1) * r) / math.sqrt(b2 + (1 - b2) * r * r)
print("Mock 7: Adam update after a jump: " + ", ".join(f"r={r}: {m131_u(r):.2f}" for r in (10, 100, 1000)) +
      f"; limit {0.1 / math.sqrt(0.001):.2f} (beta2 0.999), {0.1 / math.sqrt(0.05):.3f} (beta2 0.95)")
for z in (4, 6):
    print(f"Mock 7: z > {z} on Gaussian noise: {stats.norm.sf(z):.1e} per step, {stats.norm.sf(z) * 20_000:.2e} false alarms in 20,000 steps")
t = m131_rng.standard_t(3, 20_000) / math.sqrt(3)            # heavy-tailed noise with unit variance
print(f"Mock 7: with Student-t(3) noise, z > 6 fires {np.sum(t > 6)} times in 20,000 steps")
print(f"Mock 7: MFU 47% -> 28% means steps take {47 / 28:.2f}x longer")
```

**Measured output.** With $T=100$ decisions, the policy that cannot recover spends 4.87 off-distribution steps at $\epsilon=0.001$ (exact 4.89; $\epsilon T^2/2=5.00$) and 37.75 at $\epsilon=0.01$ (exact 37.24); the recovering policy spends 0.10 and 1.00 ($\epsilon T$). The canary sees 0.16 events a day and needs 57 days to detect a doubling and 7 days for a fivefold increase; interventions reveal a doubling within a day. Speculative decoding yields 6.13, 2.77 and 1.43 tokens per target pass (speedups 4.38, 2.31 and 1.19), and the simulation gives 6.12. The corrected concurrency is 1.25 million requests. The roofline gives step times of 12.1, 16.9, 23.3 and 36.1 ms at batches 16, 64, 128 and 256, that is 1,328 to 7,094 tokens/s per replica and 22,594 to 4,229 replicas for 30M tokens/s. Adam's update after a jump is 1.81, 3.29 and 3.19 for $r=10$, 100 and 1000 (limits 3.16 and 0.447). A $z>4$ rule gives 0.63 false alarms in 20,000 Gaussian steps and a $z>6$ rule $2\times10^{-5}$, while $z>6$ fires 12 times on Student-$`t`$ noise; the MFU drop corresponds to steps 1.68 times longer.

## Fundamentals and follow-up

### Global inference and capacity

**Fundamentals.** A fleet has 400 requests per second of capacity in region A and 300 in region B. Both regions are healthy and reachable. What is combined nominal capacity?

**Follow-up.** Traffic is 500 requests per second, and the 400-capacity region fails. Give a survivable response and a condition for normal service.

### Worked solutions

**Fundamentals.** Nominal capacity is $400+300=700$ requests per second, subject to routing and workload assumptions.

**Follow-up.** The surviving region is short by 200 requests per second at standard capacity. Shed or defer low-priority traffic, use measured cheaper responses where valid, and cap admitted load at tested capacity. Normal service under this failure requires at least 500 requests per second of reachable capacity for the real mix, with additional headroom for bursts and startup.
