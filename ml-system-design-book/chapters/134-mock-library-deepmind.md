# Google DeepMind-style system-design mocks

Imagine a team has enough accelerators to try several ideas, but only enough time to run one experiment carefully. The useful design identifies what result could change the decision, what it would cost to obtain it, and how someone else would reproduce it.

These are handbook practice cases about training, research compute, evaluation and simulation. The hiring team can describe the steps for a particular role. [Google DeepMind careers and interview process](https://deepmind.google/careers/)

| Mock | Prompt | Related chapters |
|---|---|---|
| 1 | Training platform for a 1-trillion-parameter model | Chapters 41, 42, 90, 98 |
| 2 | Frontier multimodal foundation-model training platform | Chapters 26, 93 |
| 3 | Distributed RL and agent-training platform | Chapters 29, 91 |
| 4 | Research-compute platform shared by thousands of researchers | Chapter 99 |
| 5 | Evaluation platform for thousands of checkpoints | Chapter 95 |
| 6 | Scientific-ML platform coupling neural models with simulators | Chapters 55, 56 |

## Google DeepMind System Design Track

Company-specific preparation should change emphasis, not replace fundamentals. Google DeepMind's careers page, as checked on 25 December 2026 and summarized with its link in Chapter 103, describes introductory, skills and final interviews and states that the steps depend on the role. The mocks below are the handbook authors' practice problems in the company's research domains, not reported interview questions. Use this track to practice frontier training, research infrastructure, multimodal and robotics systems, and evaluation under scientific uncertainty.

The Google DeepMind track contains six core mocks:

**1. Frontier 1T-parameter training**

**2. Multimodal foundation model training**

**3. Large-scale RL/agent training platform**

**4. Research compute platform for thousands of researchers sharing an accelerator fleet**

**5. Frontier model evaluation infrastructure**

**6. Scientific-ML platform coupling neural models with simulators**

*(Corrected in this edition: the handbook's list announced a robot/VLA mock, which is Integrated Mock 5 in Chapter 131, and placed the research-compute mock sixth.)*

## Mock 1: Design a Training Platform for a 1-Trillion-Parameter Frontier Model

Design a training platform for a dense Transformer with one trillion parameters and tens of thousands of accelerators. It needs to survive hardware failures, support trials of different parallel layouts and resume from a reproducible checkpoint.

Start by computing what must be stored. In BF16, each parameter takes two bytes. The weights alone occupy $10^{12}\cdot2=2$ decimal TB. One common Adam setup stores BF16 weights and gradients at two bytes each, an FP32 master weight at four bytes and two FP32 moment estimates at four bytes each. That totals 16 bytes per parameter, or 16 TB. With four-byte gradients it becomes 18 TB. These estimates leave out activations, temporary buffers and communication workspaces. Different precision and sharding choices also change which tensors stay live together. Write down the per-device peak before deciding that a layout fits.

Ordinary replicated data parallelism would put a full copy of those weights and training state on every worker. Instead, partition model layers or weight matrices across groups of devices, then choose which training state to shard across replicas. Use measured communication paths to pick group boundaries. A layout that keeps frequent transfers within a fast fabric can outperform another layout that uses the same number of accelerators. The following design separates input delivery, device coordination and checkpoint storage.

```text
                         Training controller
                                |
                         global job topology
                                |
          +---------------------+---------------------+
          |                     |                     |
          v                     v                     v
      data plane           compute plane         checkpoint plane
          |                     |                     |
    dataset shards       accelerator mesh       distributed object
    local caches         TP/PP/CP/DP groups      storage + manifests
          |                     |
          +---------------------+
                                |
                         training workers
```

The most important logical decomposition is:

```math
\mathrm{TP} \times \mathrm{PP} \times \mathrm{CP} \times \mathrm{DP} = N_{\mathrm{accelerators}}
```

possibly with EP if the model is MoE. For a dense model we may initially consider: $\mathrm{TP}\times \mathrm{PP}\times \mathrm{CP}\times \mathrm{DP}$. Suppose $N=16,384$. An illustrative topology could be $\mathrm{TP}=8$, $\mathrm{PP}=16$, $\mathrm{CP}=4$, $\mathrm{DP}=32$.
Check: $8\times16\times4\times32 = 16,384$. This is not automatically the optimum. The interviewer wants you to explain how you would choose it. Tensor parallelism should normally remain inside the highest-bandwidth domain because it communicates every layer. Pipeline parallelism tolerates slower links somewhat better because communication is concentrated at stage boundaries. Data parallelism can span larger network domains because gradient communication occurs at coarser granularity and can be overlapped. So I would map:

**TP→ fastest intra-node fabric**

**PP→ nearby nodes**

**DP→ broader cluster**

with context parallelism placed according to sequence-attention communication requirements. That physical/logical mapping is central. For a 1T model, TP alone is insufficient. At $\mathrm{TP}=8$, raw BF16 weights per TP rank would still be $\frac{2\mathrm{TB}}{8}=250\mathrm{GB}$. Pipeline parallelism divides layers. With $\mathrm{PP}=16$, weights per TP×PP rank become roughly:

```math
\frac{2\mathrm{TB}}{8\times16} \approx15.6\mathrm{GB}
```

Now weight storage becomes manageable. Optimizer states still need sharding across DP/FSDP groups. That is how you reason from memory to topology. Pipeline efficiency matters. For p pipeline stages and m microbatches:

```math
\eta_{\mathrm{pipeline}} \approx \frac{m} {m+p-1}
```

For $p=16,m=16$, $`\eta = \frac{16}{31} \approx51.6\%`$.
Terrible. At $m=128$,

```math
\eta = \frac{128}{143} \approx89.5\text{ percent}
```

Therefore PP degree and microbatch count must be designed jointly. But increasing microbatches affects: global batch, activation scheduling, optimizer dynamics. This is why a system-design answer cannot simply say: “Use pipeline parallelism.” You need to discuss the bubble. Sequence length creates another dimension. For long-context training: $S=64K$ or more. Attention memory and compute become substantial. Context parallelism partitions sequence across devices. Conceptually: $X= [X_1,X_2,\dots,X_C]$. Each rank owns part of sequence and participates in attention communication. That reduces per-device activation memory. But communication depends on attention implementation, so CP degree should be tuned carefully rather than maximized. A major DeepMind-style concern would be whether the system supports experimentation with topology. The training platform should not hard-code: $\mathrm{TP}=8,\mathrm{PP}=16$. Instead, model definition is separated from execution strategy. For example:

```text
Model graph
   |
   v
Parallelism planner
   |
   +--> TP layout
   +--> PP stage assignment
   +--> CP mesh
   +--> DP/FSDP strategy
   |
   v
Compiled distributed executable
```

This lets researchers compare: TP8/PP16 versus: TP16/PP8 without rewriting the model. That is particularly important for research infrastructure.

**Compute estimate.** For dense Transformer pretraining: $F\approx6\mathrm{PT}$. Suppose $P=10^{12}$ and $T=10^{13}$ training tokens. Then $F \approx 6\times10^{25}$ FLOPs. At 16,384 accelerators, each sustaining an illustrative: 500TFLOP/s of useful training throughput:

```math
R = 16,384 \times5\times10^{14} \approx 8.19\times10^{18} \mathrm{FLOP}/s
```

Ideal training time:

```math
\frac{6\times10^{25}} {8.19\times10^{18}} \approx7.33\times10^6s
```

or roughly 84.8 days. That immediately tells us something important. Even tens of thousands of accelerators can require months at this scale. So: MFU matters enormously. If we improve useful efficiency from $`40\% \rightarrow50\%`$, wall-clock training time drops by roughly 20%. That is an enormous amount of accelerator time. At frontier scale, optimization work is economically equivalent to hardware.

**Failure probability.** This is where 1T training becomes qualitatively different. Suppose each node has small probability: p of failure per day. Across thousands of nodes:

```math
P(\text{at least one failure}) = 1-(1-p)^N
```

Even tiny individual failure rates imply frequent job-level failures. Therefore:

**failure is normal operation**

not exceptional. The system needs: automatic fault detection, worker termination, bad-node quarantine, fast allocation replacement, checkpoint resume. A frontier run that relies on: “Hopefully no accelerator fails for two months” is not a design.

**Checkpoint design.** Checkpoint must contain: model shards, optimizer shards, scheduler, RNG state, data-loader cursor, training step/token count. A 1T checkpoint can be multiple terabytes. If checkpoint size: 20TB and target save time: $5\min =300s$, required aggregate storage bandwidth: $\frac{20\mathrm{TB}}{300s} \approx66.7\mathrm{GB}/s$. That is an infrastructure requirement. Checkpoint frequency becomes an expected-cost decision. If checkpoint interval is C minutes, average lost work after random failure is approximately C/2. But more frequent checkpointing consumes more I/O and can reduce MFU. Choose C based on: failure rate, checkpoint overhead, recovery cost. This is classic checkpoint optimization.

**Asynchronous checkpointing.** Rather than blocking every GPU while uploading: GPU worker writes shard to host/local NVMe. Training resumes. Background service uploads to durable storage. Then an atomic global manifest marks checkpoint valid only when all shards complete. Conceptually:

```text
GPU
 |
 v
host/local staging
 |
 +---- training continues
 |
 v
background uploader
 |
 v
distributed object store
 |
 v
atomic checkpoint manifest
```

But local staging itself consumes: memory, PCIe bandwidth, disk bandwidth. The design must prevent checkpoint I/O from interfering with training collectives.

**Reproducibility.** At this scale, “same git commit” is not enough. A training run should record: model code/version, compiler/runtime, parallelism topology, data manifest, tokenizer, optimizer, scheduler, seeds, hardware topology, checkpoint ancestry. The experiment identity should make the run reconstructable. A frontier research platform is partly an experiment provenance system.

**Data pipeline.** For trillions of tokens:

```text
raw corpora
   |
parsing / normalization
   |
dedup / quality / filtering
   |
mixture
   |
tokenization
   |
packing
   |
immutable shards
   |
regional/local cache
   |
training workers
```

Training workers should not pull tiny records from remote object storage synchronously. Use large sequential shards. Prefetch. Local NVMe caching. Pinned host buffers where relevant. At scale, a small per-worker I/O stall becomes huge lost cluster time.

**Data reproducibility.** Data manifest should identify exact ordered or deterministically sampled shard set. For each batch, ideally be able to reconstruct: datasetVersion, shardID, sampleOffsets. This matters when loss explodes at $\mathrm{step}=183,442$. You want to replay exactly that data. The earlier incident-response mock now becomes part of the system design. Monitoring I would monitor: MFU, step time, tokens/s, pipeline bubble, exposed collective time, data wait, checkpoint overhead, activation memory, gradient norm, loss, hardware errors. And always by: rank, node, rack, parallelism group. Global averages are insufficient. One TP straggler can degrade a huge portion of the job. Research platform requirement DeepMind-style infrastructure should make ablation inexpensive. For example: researcher changes attention kernel. The system should support: small run, medium scaling run, full run without rewriting distributed orchestration. A good training platform provides the same model abstraction across scales. That improves research velocity enormously. The interviewer may ask: “Why not ZeRO-3 only?” Because ZeRO/FSDP addresses persistent-state memory across data-parallel workers. It does not eliminate all computation/communication problems of a 1T model. Each layer still needs required weights gathered before compute. At extreme scale, pure ZeRO can create huge communication pressure and inefficient local matrix operations. TP/PP/CP partition the actual forward/backward computation. ZeRO/FSDP complements model parallelism. It does not necessarily replace it. 

**“Why not tensor parallelism across all 16K accelerators?”** Because every layer would require enormous global synchronization. Collective latency would dominate. Matrix shards become tiny. Topology penalties become severe. TP should usually remain relatively local. Scale the overall fleet primarily through other parallel dimensions. 

**“Why not pipeline parallelism across 1000 stages?”** Latency/bubble. Each token/microbatch traverses enormous serial depth. Stage boundaries create communication. Pipeline utilization requires huge microbatch count. Again, maximize neither TP nor PP independently. Balance dimensions.

**“Would you use gradient accumulation?”** Yes, to achieve desired global batch without increasing per-device activation memory. For:

```math
B_{\mathrm{global}} = B_{\mathrm{micro}} \times A \times \mathrm{DP}
```

Gradient accumulation factor: A. But too much accumulation means fewer optimizer updates per token and may affect optimization. It is both a memory and optimization parameter. 

**“How do you choose the global batch?”** Not from hardware convenience alone. Run scaling experiments. Increase batch until optimization/sample efficiency degrades. Gradient-noise scale can inform this. Then use hardware topology/accumulation to realize target batch. Training-system design should respect optimization. 

**“What if MFU is only 30%?”** Decompose: compute kernels, TP collectives, PP bubble, DP communication, data wait, checkpoint interference, stragglers. Do not say: “Use faster GPUs.” At 16K devices, 1% utilization matters enormously. Profile the critical path. 

**“What if one rack fails?”** The job likely cannot continue naively if ranks in TP/PP mesh disappear. Options: abort current step, replace ranks, restore latest consistent checkpoint. Advanced elastic remapping could theoretically reconstruct topology but is extremely complex. At frontier scale, fast restart from checkpoint can be more robust than arbitrary in-place elasticity. The important thing is minimizing MTTR. 

**“Could you checkpoint less frequently because storage is expensive?”** Maybe, but quantify expected lost compute. If job loses on average: 30min per failure and failures occur often, lost GPU-hours may dwarf storage cost. The optimum is economic. Never answer this qualitatively if you can model it.

**Strong 5-minute DeepMind answer.** A concise strong answer would be: “I would start from memory, compute and topology. A 1T dense model has about 2 TB of BF16 weights and on the order of 16–18 TB of persistent Adam-like state before activations, so ordinary replication is impossible. I would use multidimensional parallelism: tensor parallelism inside the fastest local interconnect, pipeline parallelism across nearby nodes, context parallelism for long sequences, and data parallelism with sharded optimizer state across the wider cluster.” Then: “I would select TP/PP/CP degrees by benchmarking the physical topology rather than hard-code them. Pipeline degree is constrained by bubble efficiency m/(m+p-1), TP by per-layer collective latency, and CP by long-context attention communication. The execution planner should let researchers change these layouts without rewriting the model.” Then: “At tens of thousands of accelerators, hardware failure is routine. Checkpoints are sharded, asynchronously staged, atomically committed, and contain model, optimizer, scheduler, RNG, and exact data position. The scheduler maintains bad-node health and supports rapid reallocation/restart. I would choose checkpoint cadence from expected lost compute versus I/O overhead.” Finally: “The platform is also a research system: immutable data manifests, full experiment provenance, small-to-large scaling runs, stage-level profiling, and automatic replay of failing batches are first-class. The objective is not merely to make the 1T run work once; it is to make frontier-scale experimentation reproducible and efficient.” In the handbook authors' judgement, that is the kind of answer that passes a research-engineering design interview; this is their expectation, not a sourced statement about Google DeepMind's interviews.

### Expert check: Mock 1 (1T-parameter training)

**Is 1T on 10T tokens the right model?** At 10 tokens per parameter the run is far from either compute-optimal estimate. For $C=6\times10^{25}$ FLOPs, 20 tokens per parameter gives about 710B parameters on 14T tokens. Hoffmann et al.'s parametric fit gives 260B parameters on 38T tokens (145 per parameter), with a fitted loss of 1.8080 against 1.8179 for the mock's choice (Chapter 90; ML Chapter 12 explains why the fit's coefficients are poorly identified). A dense trillion-parameter model is defensible only if data, not compute, limits the run or if the research question is about scale itself. An expert says which, and notes that a smaller model trained longer is cheaper to serve.

**The layout fits, with a number.** With $\mathrm{TP}=8$, $\mathrm{PP}=16$ and the optimizer sharded over $\mathrm{DP}=32$, each GPU holds 15.6 GB of BF16 weights, 15.6 GB of gradients and 2.9 GB of FP32 optimizer state, 34 GB before activations. That leaves room for activations on an 80 GB device and justifies stopping at $\mathrm{TP}\times\mathrm{PP}=128$. The 51.6% pipeline efficiency at $p=m=16$ can be fixed without a larger batch: interleaving four virtual stages per device raises it to 81% (relative bubble $(p-1)/(vm)$, ML Chapter 42, "Stages, microbatches, and the bubble"), at the cost of four times as many point-to-point messages. Zero-bubble schedules go further.

**Failures, quantified.** The mock reduces reliability to $1-(1-p)^N$. Using Llama 3's published rate (419 unexpected interruptions in 54 days on 16,384 GPUs, ML Chapter 43), a 16,384-accelerator job is interrupted about 7.8 times a day, every 3.1 hours. A one-minute checkpoint gives a Young–Daly interval of 19 minutes and costs about 10% of the run in checkpoints and rework. A ten-minute restart adds another 5.4%; a two-minute restart only 1.1%. At this scale the restart time, not the checkpoint, is the term to engineer: hot spares, cached container images and parallel restore (Chapter 90, "Goodput as the cluster grows").

**Rubric: what fails the bar.** A candidate fails who replicates the model with DDP, puts tensor parallelism across racks, fixes pipeline bubbles only by enlarging the batch, quotes a checkpoint cadence without a failure rate, or answers "1T" without asking whether the compute would be better spent on a smaller model. A candidate passes who derives the layout from memory per GPU, places each parallel dimension on the right fabric, and puts numbers on bubbles, interruptions and restart time.

## Mock 2: Design a Frontier Multimodal Foundation-Model Training Platform

> **Interview prompt.** Design a multimodal foundation-model training platform for text, image, video, audio, and robotics data at frontier scale.

> **What this mock combines.** This mock goes into modality-specific data pipelines, tokenization, asynchronous sampling, mixture balancing, variable-length batching, multimodal parallelism, distributed I/O, evaluation, and serving implications.

Assume the interviewer asks: “Design the training platform for a frontier multimodal foundation model that jointly learns from text, images, video, audio, and robot trajectories. It should scale to trillions of multimodal tokens, tens of thousands of accelerators, support continuously changing data mixtures, and eventually serve interactive multimodal applications.” This is not simply:

**put image embeddings next to text tokens**

The difficult parts are:

**heterogeneous data + heterogeneous compute + heterogeneous sequence lengths + mixture optimization + distributed I/O + multimodal evaluation**

A strong system-design answer connects all six.

**Start by clarifying the model objective.** I would begin: “I would first clarify whether we are building one autoregressive multimodal model, a shared backbone with modality-specific encoders, or a mixture of modality experts, because that choice strongly affects tokenization, batching, communication, and serving.” Assume the target is a general multimodal model capable of: text generation, image understanding, video understanding, speech/audio understanding, visual reasoning, robot-action prediction. A conceptual objective might be:

```math
p( x^{\mathrm{text}}, x^{\mathrm{vision}}, x^{\mathrm{audio}}, x^{\mathrm{action}} )
```

But in practice, not every modality must be generated in raw form. The architecture might consume multimodal tokens while autoregressively generating: text, actions, possibly discrete image/audio tokens.

**Define the training corpus by modality.** Suppose the data contains: 10T text tokens, 10B images, 100M video-hours, 10M audio-hours, 100M robot episodes. These quantities are not directly comparable. A video hour is not “one token.” We therefore need a unified accounting system.

**Training units must be normalized.** For text: tokens are obvious. For image: vision patch tokens. For video: spatial tokens × temporal frames. For audio: audio-codec or spectrogram tokens. For robotics: visual + proprioceptive + action tokens. Define: $C_s$ as approximate training compute for sample s. Then data-mixture scheduling should ideally reason about:

**compute contribution**

rather than simply: sample count. Otherwise video can unexpectedly dominate accelerator budget.

**Example image tokenization.** Suppose image: $1024\times1024$. Patch size: $16\times16$. Number of patches:

```math
\left(\frac{1024}{16}\right)^2 = 64^2 = 4096
```

One image already contributes: 4096 visual tokens. Ten images: 40,960. This has immediate implications for sequence length and attention cost.

**Video explodes much faster.** Suppose 30fps video. 10 seconds: 300 frames. Even if sampled down to 2fps, we still have 20 frames. If each frame yields 1024 tokens: 20,480 vision tokens. One short clip can cost more than a substantial text document. This is why raw frame-tokenization does not scale gracefully.

**Video token compression.** Options include: temporal frame subsampling, spatiotemporal patches, learned video encoder, Perceiver-like resampler, latent compression. For example: raw: $20\times1024 = 20,480$ tokens. After temporal/spatial encoder: 512 tokens. That is roughly $40\times$ compression. The trade-off is loss of fine temporal/spatial information.

**Modality-specific front ends.** A practical architecture might be:

```text
Text ------------> text tokenizer ----------\
                                             \
Images ----------> vision encoder -----------> multimodal backbone
                                               |
Video -----------> video encoder ------------>|
                                               |
Audio -----------> audio encoder ------------>|
                                               |
Robot state -----> state/action encoder ------/
```

All outputs are projected into common hidden dimension:

$d_{\mathrm{model}}$. Then shared Transformer processes them. This allows modality-specific compression before the expensive shared backbone.

**Why not tokenize everything identically?** Because modalities have different structure. Text: discrete symbolic sequence. Images: 2D spatial locality. Video: space + time. Audio: high-frequency temporal signal. Robot proprioception: continuous low-dimensional state. Forcing everything into the same primitive tokenization can be inefficient. The shared space should occur after suitable modality-specific encoding.

**Image encoder choices.** Could use: ViT-like patches, convolutional stem, hybrid vision encoder. If model needs high-resolution detail: retain more tokens. If task mostly semantic: aggressively compress. A good answer should say: “I would choose the vision token budget jointly with downstream visual-resolution requirements and the shared-transformer cost.” Not: “ViT is best.”

**Dynamic image resolution.** A small meme: $256\times256$ does not need same number of tokens as 4K technical diagram. Possible strategy: adaptive tiling. For large image: split into crops/tiles. Encode global thumbnail plus detailed local patches. This creates variable token count. Training scheduler must handle it.

**Audio representation.** Options: mel spectrogram encoder, self-supervised audio encoder, neural codec tokens. If input-only speech understanding: continuous audio encoder may suffice. If audio generation: discrete codec tokens can support autoregressive generation. Choice depends on output modality. Again: system design follows product/model objective.

**Robot trajectories are especially heterogeneous.** A robot episode may contain: multiple camera streams, depth, joint state, force, language instruction, actions. Suppose 10Hz VLA decision rate, episode: 30s. Then 300 action steps. But camera sensors might operate at 30Hz. The training pipeline must align these streams precisely. We already discussed this in the robotics mock. Here the new challenge is integrating robot trajectories into a general multimodal mixture.

**Canonical sample representation.** Every sample should be converted into a structured sequence:

```math
S= [ \mathrm{metadata}, \mathrm{modality}~\mathrm{segments}, \mathrm{targets}, \mathrm{masks} ]
```

Example: <instruction> "place the cup in the tray" </instruction> <video>... </video> <proprioception>... </proprioception> <action>... </action> Internally this may become modality embeddings rather than textual tags, but explicit boundaries are useful.

**Modality type embeddings.** For token $x_i$:

```math
h_i = \mathrm{embedding}(x_i) + \mathrm{position}_i + \mathrm{modality}_i
```

Modality embedding tells shared Transformer whether token came from: text, image, audio, robot state. For multiple cameras: additional source-camera embedding can be useful.

**Position encoding becomes multidimensional.** Text needs 1D order. Image naturally has (x,y). Video: (x,y,t). Robot: time + sensor identity. A multimodal architecture must decide whether to flatten into one sequence or preserve structured positions. For image token i: $p_i=(x_i,y_i)$. For video: $p_i=(x_i,y_i,t_i)$. You can construct separable positional encodings or modality-specific RoPE variants. This matters for spatial/temporal reasoning.

**Modality ordering.** Suppose prompt includes: text, image, text. Sequence order should preserve relationship. For example: User text Image Question about image Flattening all modalities into one token stream is reasonable if boundary/position information is preserved. But giant images/videos may dominate context. Context budgeting becomes part of architecture.

**Unified autoregressive objective.** One option: predict next token across unified sequence. For text: next text token. For image/audio discrete tokens: next modality token. For actions: next action token. Objective: $L = -\sum_t \log p(x_t|x_{< t})$. Elegant. But modalities have different entropy and token counts. A huge video might dominate loss.

**Modality-weighted losses.** Use:

```math
L = \lambda_tL_{\mathrm{text}} + \lambda_vL_{\mathrm{vision}} + \lambda_aL_{\mathrm{audio}} + \lambda_rL_{\mathrm{robot}}
```

Weights determine optimization pressure. If video contributes 100× more tokens, naïve token averaging can swamp text. Mixture weighting is one of the hardest multimodal problems.

**Sample weighting versus loss weighting.** These are different. Sampling probability: P(m) controls how often modality m appears. Loss coefficient: $\lambda_m$ controls gradient magnitude once selected. Both affect effective training objective. You need to track both.

**Data-mixture scheduler.** A useful architecture:

```text
                 Dataset registry
                      |
       +--------------+--------------+
       |              |              |
      text           vision         audio ...
       |              |              |
       +--------------+--------------+
                      |
               mixture scheduler
                      |
                sample requests
                      |
                  batch builder
                      |
                  trainer
```

Mixture scheduler can dynamically adjust:

$w_m(t)$. This lets researchers experiment with curricula and scaling.

**Why fixed sampling proportions may be suboptimal.** Early training may benefit from abundant text. Later: increase video/robotics. Or certain capabilities saturate sooner. A curriculum could be $w_{\mathrm{text}}(t)\downarrow$, $w_{\mathrm{robot}}(t)\uparrow$.
But this must be empirical. The platform should support it without rebuilding datasets.

**Mixture based on token count is dangerous.** Suppose: text sample: 2K tokens. Video sample: 32K. If sample scheduler chooses each 50% of batches: video consumes much more compute. You might instead target: fraction of compute per modality. For modality m:

```math
\mathrm{ComputeShare}_m = \frac{ \sum_{s\in m} C_s }{ \sum_s C_s }
```

This is often the more meaningful knob.

**Batch construction becomes complex.** Ordinary text training can pack sequences to fixed length. Multimodal samples vary enormously. Example: text: 2K. image: 4K. video: 30K. robot: 12K. Naïve padding to max wastes huge compute. Need length-aware batching/packing.

**Length bucketing.** Group samples by approximate token length. Buckets: 0-2K, 2-8K, 8-32K, 32K+. Then batches contain similar lengths. Padding waste decreases. But modality distribution within each bucket may skew. So sampler must jointly manage: length and: modality.

**Packing multiple samples.** Several independent short samples can share one sequence: $[s_1][s_2][s_3]$. Attention masks prevent cross-sample leakage. This improves utilization. For multimodal packing, token layout and attention mask become more complicated. But it is often essential for accelerator efficiency.

**Block-diagonal attention mask.** For packed samples:

```math
A= \begin{bmatrix} A_1 & 0 & 0\\ 0 & A_2 & 0\\ 0 & 0 & A_3 \end{bmatrix}
```

Tokens in sample 1 cannot attend to sample 2. Efficient attention kernels should exploit block structure rather than materializing giant dense masks.

**Sequence-length variance affects distributed training.** If DP rank A receives: 8K tokens. Rank B: 64K. Step waits for B. So distributed sampler must balance:

**compute per rank,**

not merely sample count. This is a major multimodal systems concern.

**Compute-aware load balancing.** Estimate sample cost:

```math
C_s \approx \alpha S_sd^2 + \beta S_s^2d
```

for standard attention. Assign batches so total $\sum C_s$ is approximately equal across DP workers. For multimodal encoders, add encoder costs. This reduces stragglers.

**Token count alone may not predict cost.** One image-token sequence and one text-token sequence of same S can still have different cost because of modality encoder. Therefore sample cost model might include: vision encoder FLOPs, video encoder FLOPs, shared backbone FLOPs. Train a runtime cost predictor from profiling. Scheduler can use it. This is a sophisticated but realistic frontier-platform design.

**Data preprocessing tiers.** I would separate: raw immutable assets, normalized media, derived representations. Example:

```text
Raw video
   |
decode / validate
   |
normalized clip
   |
optional precomputed vision representation
```

Never discard raw source merely because a current encoder exists. Future encoder improvements may require reprocessing.

**Raw data volume is enormous.** Suppose compressed video: 5Mbps. For 100M hours: $5\times10^6 \times 3600 \times 100M$
bits. Approximately 225PB. Large multimodal training becomes a storage and I/O problem at the same scale as a compute problem. The exact number is illustrative, but the conclusion is real.

**Pretokenization versus online preprocessing.** Text is cheap to pretokenize. Video/image encoding may be very expensive. Options: precompute visual tokens/features, or run encoder online. Precompute: lower training compute, higher storage, less augmentation flexibility. Online: higher compute, fresh augmentations, simpler versioning of raw data. This is an important trade-off.

**Precomputing visual features.** Suppose each image compressed representation: 64KB. For 10B images: 640TB. Still enormous but manageable relative to raw media. However if vision encoder changes: all features become stale. So precomputation couples dataset to encoder version.

**Encoder versioning.** Derived representation should record: encoderVersion. Never mix incompatible latent representations silently. Same principle as RAG embedding/index compatibility. A multimodal dataset manifest should specify: rawDataVersion, preprocessorVersion, encoderVersion. 

**Media decoding bottleneck.** GPU trainer may be idle because CPU video decode cannot keep up. Monitor: $T_{\mathrm{datawait}}$. Potential solutions: hardware video decoders, GPU decode, local NVMe cache, prefetch, large sequential containers. The shared Transformer can be extremely optimized while pipeline still runs at 40% utilization due video decode.

**Avoid millions of tiny files.** Object-store metadata overhead destroys throughput. Pack examples into large shards: tar-like containers, record files, columnar formats where appropriate. Maintain index for random access. Large sequential reads improve storage efficiency.

**Local caching.** Remote media may be hundreds of PB. Each training region/node should use: local SSD/NVMe cache. High-reuse shards remain local. But large multimodal datasets may have low reuse. Cache policy should consider: mixture sampling, epoch/repetition. The scheduler can even become locality-aware.

**Data locality versus randomness.** Fully random sampling maximizes statistical mixing but produces terrible storage locality. Fully sequential gives great I/O but poor mixing. Compromise: shuffle shard order globally, shuffle samples within shard/buffer. This is common at scale. Multimodal system must trade statistical and I/O efficiency.

**Duplicate detection.** Text: MinHash/n-gram dedup. Images: perceptual hashes/embeddings. Video: frame fingerprints/clip embeddings. Audio: acoustic fingerprints. Cross-modal duplicate detection is more complex. For example same video with: different subtitles, cropping, resolution. Dedup matters because giant web-scale multimodal corpora contain huge redundancy.

**Near-duplicate contamination.** Public benchmark image may appear: cropped, resized, caption-modified. Exact hash misses it. Use perceptual similarity. For video: clip-level similarity. Evaluation contamination is even harder multimodally than in text. Dataset pipeline needs benchmark-protection filters.

**Quality filtering.** For images/video: resolution, watermarks, motion quality, NSFW/safety policies, caption alignment. For audio: SNR, speech/music classification, language, transcript confidence. For robotics: sensor synchronization, success labels, calibration. Each modality needs specialized quality pipeline.

**Cross-modal alignment quality.** An image and caption pair may not match. Train alignment model: score(I,T). Filter low scores. Likewise: video-caption, audio-transcript. But filter model itself introduces bias. Do not blindly maximize alignment score and destroy useful diversity.

**Caption quality.** Web alt-text can be noisy. Possible enrichment: generate synthetic captions with strong teacher. Then dataset may include: original text, synthetic caption. Synthetic descriptions improve supervision but can import teacher biases and hallucinations. Version/provenance matters.

**Data provenance.** Every multimodal example should ideally carry: source, license/policy metadata, collection time, transforms, quality scores. At frontier scale, removing problematic data later requires lineage. Without provenance: deletion request becomes nearly impossible to trace.

**Mixture quality versus quantity.** Suppose: 1B very high-quality image-text pairs and: 10B noisy pairs. More data does not automatically win. Run scaling experiments: Quality(N,q) as function of sample count and quality threshold. Data quality is itself a scaling dimension.

**Curriculum based on quality.** Possible: early: broad noisy data. late: high-quality curated data. This can improve alignment/capabilities. But it changes optimization distribution. Platform should allow scheduled mixture: $w_{\mathrm{source}}(t)$. Again, mixture scheduler is core research infrastructure.

**Training architecture.** Suppose shared backbone: 300B parameters. Modality encoders add: 20B. At large scale we again need: TP, PP, DP, CP, possibly EP. But modality encoders can create load imbalance. Some batches only text: vision encoder idle. Some batches video: vision encoder heavily loaded. This becomes a parallelism/scheduling issue.

**Text-only batches waste vision hardware if physically separated.** If architecture places vision encoder on dedicated devices: text batch leaves them idle. One solution: mixed-modality microbatches. Another: share same accelerator pool and conditionally execute encoders. Another: asynchronous encoder pipeline. Each has complexity. The platform should minimize modality-specific idle time.

**Encoder–backbone pipeline.** Conceptually:

```text
vision/audio preprocessors
          |
          v
   modality encoders
          |
          v
 shared backbone
```

The encoders could run asynchronously ahead of backbone. Use queues of encoded multimodal sequences. This can decouple expensive media preprocessing from main training step. But if encoders are trainable end-to-end: you cannot precompute stale features across many steps without special handling.

**Frozen versus trainable encoders.** If vision encoder frozen: precompute features. Huge systems simplification. If trainable: must include it in forward/backward. Better end-to-end adaptation, higher compute/memory. A common curriculum: freeze initially, then unfreeze later. The platform should support both.

**Asynchronous modality encoder workers.** If encoders are frozen: dedicated workers can convert raw media to embeddings. Backbone workers consume token streams. This turns media processing into upstream service. If encoders train: must synchronize parameter updates. Then separation becomes much harder. Architecture depends on learning objective.

**Mixed precision.** Visual/audio encoders and shared backbone may tolerate different precisions. Maybe: BF16 compute, FP8 matmuls, higher precision normalization. But heterogeneous kernels complicate performance. Benchmark each modality path. Numerical stability should be monitored separately.

**Gradient scale by modality.** Text loss may produce gradient norm: $\Vert g_t\Vert$. Vision: $\Vert g_v\Vert$. If one is 10× larger, it can dominate shared backbone. Monitor: $\Vert g_m\Vert$ and pairwise gradient cosine similarity. This identifies objective conflicts.

**Multitask gradient interference.** For modality losses: $g_i=\nabla_\theta L_i$. Measure: $\cos(g_i,g_j)$. Strong negative cosine can indicate conflict. Possible remedies: mixture tuning, loss scaling, specialist parameters, MoE. But start by measuring. This is research-system functionality: gradient diagnostics across data sources.

**Mixture-of-experts.** A multimodal model may use MoE. Advantages: increase parameter capacity without proportional active FLOPs. Potential specialization by modality may emerge. But expert routing can become highly imbalanced. For example: video tokens route disproportionately to few experts. Then:

```math
\mathrm{load}~\mathrm{imbalance}\rightarrow \mathrm{throughput}~\mathrm{collapse}
```

Monitor expert utilization by modality.

**Expert capacity.** If one expert receives too many tokens: queue/overflow. Training may use auxiliary load-balancing loss. But if modality naturally needs specialization, forcing perfectly uniform load could hurt quality. Again: quality-throughput trade-off.

**Modality-aware experts.** One could explicitly assign: vision experts, text experts, shared experts. But hard partition reduces cross-modal transfer. Alternative: shared router discovers specialization. System design should allow experiments rather than assume one architecture.

**Context parallelism becomes important for video.** If a sample has 64K tokens, split sequence across: $\mathrm{CP}=8$. Each device handles: 8K local tokens. Attention still requires cross-partition communication. At long multimodal context, CP can be essential for memory. But high CP increases communication. Benchmark under real sequence-length distribution.

**Sequence packing and CP interaction.** Packed sequences must preserve sample boundaries across context-parallel shards. Attention kernel needs block metadata. This becomes implementation-complex. The distributed runtime should abstract it away from researchers. A frontier multimodal platform's value is precisely in making these combinations usable.

**Global batch should perhaps be measured in compute, not samples.** One step with 1024 short text examples is not comparable to 1024 video clips. Possible unit: effective tokens. Better: approximate FLOPs. Learning-rate schedule may be based on: tokens seen or: compute consumed. Multimodal curricula complicate traditional batch definitions.

**Modality-specific accumulation.** Maybe video microbatch: 1 per device due memory. Text: 16. Use gradient accumulation to normalize effective contributions. But update frequency and loss weighting need care. A flexible trainer should permit per-modality microbatch sizes while maintaining global objective.

**Straggler mitigation.** Video batches may be slower. If every global step synchronizes modalities: text workers wait. Potential solution: homogeneous batches with compute matching. Or: asynchronous/multi-task training. But asynchronous parameter updates change optimization semantics. Start with synchronous compute-balanced batching unless evidence demands more complexity.

**Evaluation taxonomy.** A multimodal model needs modality and cross-modal evals. Text: reasoning, knowledge. Image: classification, VQA, OCR, spatial reasoning. Video: temporal reasoning, action recognition, long-range event understanding. Audio: ASR, speaker/emotion/music understanding. Cross-modal: image-text grounding, video-language, audio-visual reasoning. Robotics: closed-loop task success.

**Evaluation should test compositionality.** It is not enough to be good independently at text and images. Test tasks where answer requires both. For example: image contains chart. Question requires math using chart. Or video requires following language instruction. This tests whether the shared backbone actually fuses modalities.

**Modality ablation.** For a multimodal task, remove one modality. If performance unchanged: model may be ignoring it. Example: video + question. Remove video. If accuracy stays 80%: benchmark may be solvable from language priors. This is a critical eval technique.

**Counterfactual modality tests.** Keep question fixed. Swap image. Answer should change. Keep image fixed. Change question. This provides causal evidence of grounding. Multimodal models can exploit spurious correlations unless evaluation explicitly tests dependence.

**Temporal video tests.** Frame shuffling. If task needs temporal order: performance should fall. If not: model may be treating video as bag of images. This is a strong diagnostic.

**Audio-video synchronization.** For lip-reading/speech tasks: shift audio: $\pm500\mathrm{ms}$. If performance unchanged: model may not use synchronization. Multimodal evaluation should include such controlled perturbations.

**Robotics eval cannot be offline only.** Action prediction loss: $L_{\mathrm{BC}}$ is diagnostic. But real metric: TaskSuccess. Closed-loop interaction matters. For a general multimodal platform, robotics is a distinct evaluation service requiring simulation/hardware environments.

**Evaluation infrastructure architecture.**

```text
Model checkpoint
      |
      +--> text eval workers
      |
      +--> image/video eval workers
      |
      +--> audio eval workers
      |
      +--> agent/robot environments
      |
      v
Evaluation aggregator
      |
      v
Capability matrix
```

Multimedia eval workers require specialized storage/decode hardware. Evaluation itself becomes substantial compute platform.

**Data/eval contamination.** Images/videos from public benchmarks may exist online. Need perceptual matching against training corpus. For image: embedding/perceptual hash. Video: clip fingerprint. Audio: acoustic fingerprint. Contamination prevention is modality-specific.

**Serving implications influence training architecture.** If production must support: text-only chat, image chat, video understanding, then shared backbone cost for text-only queries matters. You do not want every text request to pay a huge vision encoder cost. Modality encoders should be conditionally invoked. The training architecture should support missing modalities naturally.

**Modality dropout.** During training randomly omit modalities. Benefits: robustness to missing inputs, prevents dependence on one modality. But if overused, cross-modal fusion may weaken. Evaluate. This can help serving where only subsets of modalities are present.

**Shared prefix caching.** Text/system prompt can be cached. Visual embeddings for uploaded image might also be reused across multiple user questions. Possible architecture: image encoded once: $z_v$. Then multiple questions reuse representation. This affects serving cost. Model interface should expose reusable modality embeddings/KV where safe.

**Video serving tier.** Interactive video Q&A may have large prefill cost. Potential pipeline: video uploaded. Offline/asynchronous video encoder runs once. Store compressed representation. Subsequent questions use it. This is similar to RAG preprocessing. Latency becomes: upload preprocessing then: fast interactive query. Training should use representations compatible with that deployment mode.

**Modality encoder caching security.** Cached image/video representation is still derived from user data. Scope by: tenant/user. Never globally reuse private embeddings. Same security principle as KV/prefix caching.

**Capacity planning example.** Suppose one training batch contains: text: 1M tokens. Video: 250K compressed tokens. Image: 250K. Total 1.5M. At shared model dimension d, attention cost depends on packing structure. If all independent samples are packed with block-diagonal attention, cost is $\sum_i O(S_i^2d)$ not: $O((\sum_i S_i)^2d)$ if kernel exploits block structure. This matters tremendously.

**Never let packing accidentally create quadratic cross-sample attention.** If 100 sequences of 4K tokens are concatenated naively to 400K, full attention would be catastrophic. Block-diagonal semantics must be enforced efficiently. This is an implementation-level system concern that a good interviewer may probe.

**Fault tolerance.** A multimodal data path has more failure points: corrupted video, decoder crash, malformed audio, missing frame, bad sensor record. One malformed sample should not kill a 10K-GPU job. Prevalidate data. At runtime: skip/quarantine rare corrupt samples deterministically across ranks. But rank synchronization matters.

**Deterministic skip handling.** If rank 7 discovers corrupt sample and skips while other ranks continue differently, distributed state can diverge. Sampler should determine globally consistent replacement. Data errors should be handled before distributed step where possible. This is why offline validation is so important.

**Media decoder sandboxing.** Raw internet media can be malformed or malicious. Parsing complex codecs is an attack surface. Decode in isolated preprocessing environment. Do not let arbitrary media parser vulnerabilities compromise training infrastructure. This is a security/system-design detail often missed.

**Checkpointing multimodal training.** Checkpoint contains: shared backbone, all modality encoders, optimizer states, mixture scheduler state, data cursors per source, RNG. Mixture state is important. If resume changes source sequence drastically, experiment is not reproducible.

**Multi-source data cursor.** If sampler chooses among 20 datasets, checkpoint should preserve: source RNG, shard positions, curriculum step. Otherwise resumed run may see a different data stream. At frontier scale that can complicate exact incident replay.

**Dynamic dataset updates.** Research teams may add new data while long run continues. I would not silently mutate current dataset. Instead publish: $`\mathrm{DatasetManifest}_{v2}`$. Curriculum can explicitly switch at step: t. Log transition. Reproducibility requires immutable versions.

**Online mixture changes.** If researchers want to increase robotics weight mid-run: record: $w_m(t)$. The training run manifest becomes a time series of mixture configs. Otherwise downstream capability changes are impossible to attribute.

**Monitoring by modality.** Global loss can hide failures. Track:

```math
L_{\mathrm{text}}, L_{\mathrm{image}}, L_{\mathrm{video}}, L_{\mathrm{audio}}, L_{\mathrm{robot}}
```

Also: gradient norm, batch throughput, data wait, quality. If video loss stops improving while global loss falls, text may be dominating.

**Monitor modality throughput.** Examples: images/s, video-seconds/s, audio-seconds/s, text tokens/s. A single aggregate tokens/s can obscure decoder bottleneck. Multimodal platforms need modality-specific throughput metrics.

**Modality-specific hardware bottlenecks.** Text: Transformer compute. Video: decode + encoder. Audio: I/O + convolution/encoder. Robotics: small tensors but many sensors. Different pipelines have different bottlenecks. Capacity planning should not assume one universal resource ratio.

**Heterogeneous accelerator use.** Potentially: video decode on dedicated hardware, vision encoding on GPUs, shared Transformer on TPU/GPU. But cross-device transfer can become expensive. Use heterogeneous hardware only if throughput economics justify orchestration complexity. Keep hot-path data movement local where possible.

**Research platform API.** Researchers should specify something like conceptually: mixture = \{ "text": 0.50, "image_text": 0.20, "video_text": 0.15, "audio_text": 0.10, "robot": 0.05, \} plus: sequence/token budgets, loss weights, encoder configs. Infrastructure handles: sharding, bucketing, packing, parallelism. Research velocity depends on abstraction quality.

**But hide complexity without hiding measurements.** Researchers should not need to implement distributed sampler. But they must see: actual mixture consumed, padding waste, compute share, gradient contributions. A good abstraction hides mechanics, not truth. This distinction is important.

**Example failure: text improves, vision regresses.** Possible: text mixture too strong, shared backbone interference, vision encoder undertrained, loss-scale mismatch. Inspect: gradient norms, mixture share, vision-only eval. Potential fix: increase vision weighting, dedicated adapter/expert, balance gradients. Do not immediately increase model size.

**Failure: video GPU utilization low.** Check: media decoding, temporal preprocessing, variable-length stragglers, small batch due memory. Could use: predecoded clips, hardware decode, better bucketing, token compression. The shared Transformer may not be the bottleneck.

**Failure: model ignores audio when video present.** Test: mute audio, shuffle audio, evaluate. Maybe visual stream dominates. Possible: audio loss underweighted, fusion architecture weak. Use modality dropout or tasks where audio is necessary. Again, causal eval.

**Failure: model excels on image QA but poor OCR.** Image encoder compression may discard fine text detail. Need: higher resolution, tiling, OCR-specialized pathway, different token budget. This demonstrates why one visual tokenization strategy may not fit all tasks.

**Failure: long videos collapse training throughput.** Inspect: token count distribution. Maybe 1% clips consume 50% compute. Introduce: length cap, hierarchical video encoder, sampling, special long-video queue. Heavy-tail sequences should often be isolated. Same principle as long-context inference.

**Failure: mixed-modality batch has high straggler variance.** Compute-aware scheduler. Bucket by predicted cost. Possibly homogeneous modality batches. Trade with gradient mixture granularity. You might alternate: text step, vision step, video step according to schedule. This reduces per-step imbalance but changes gradient update pattern. Benchmark.

**Failure: robot task success drops although robot loss improves.** Offline action loss not equivalent to closed-loop success. Could be: action averaging, covariate shift, mixture changed. Run closed-loop simulation/real eval. This is why modality-specific downstream metrics are mandatory.

**Failure: adding video hurts text reasoning.** Potential negative transfer. Compare: shared backbone capacity, gradient interference, training compute reallocation. Important control: hold total text tokens and total compute fixed. Maybe video simply displaced text training. Without compute matching, attribution is impossible. This is particularly DeepMind-style reasoning.

**Strong follow-up: “Does multimodal training improve text?”.** Design: text-only baseline. multimodal model same parameters/compute. Same text token count if possible. Evaluate text-only tasks. If multimodal improves: cross-modal transfer. But if multimodal saw more total compute: not clean. Need compute/data controls.

**Strong follow-up: “Why not just train separate models?”.** Separate models: simpler optimization, specialization. Unified model: transfer, shared reasoning, cross-modal tasks, operational simplification. The decision depends on: cross-modal value versus: negative transfer and cost. A shared backbone with modality adapters is a compromise.

**“Why not encode video as text captions?”.** Because captions compress semantics but discard: fine visual detail, timing, motion, nonverbal information. Useful as auxiliary representation. Not complete replacement if tasks require raw perception. This is a common shortcut question.

**“Why not use every video frame?”.** Because cost scales disastrously. Most adjacent frames are redundant. Use temporal sampling/compression. The correct sampling rate depends on target temporal frequencies. Fast motion tasks require higher fps than static scene understanding. Adaptive sampling can help.

**“Why not precompute all embeddings?”.** Because: encoder may need training, representation version changes, storage can be enormous, augmentations become fixed. Precompute when encoder is frozen and economics favor storage over recomputation. Otherwise online encoding provides flexibility.

**“How do you decide modality mixture?”.** I would not choose from intuition alone. Run scaling curves:

```math
\mathrm{Performance}_m = f( \mathrm{tokens}_{\mathrm{text}}, \mathrm{tokens}_{\mathrm{vision}}, \mathrm{tokens}_{\mathrm{video}}, \dots )
```

Estimate marginal capability gain per unit compute. Then allocate compute where marginal benefit is highest subject to capability goals. This is a resource-allocation problem.

**Marginal utility of compute.** For modality m:

```math
\mathrm{MU}_m = \frac{ \partial \mathrm{Quality} }{ \partial \mathrm{Compute}_m }
```

At optimum under a scalar objective, marginal utilities tend to balance, subject to hard minimum capability requirements. In practice evaluate discretely. This is a sophisticated way to frame mixture optimization.

**“Would you train modalities sequentially or jointly?”.** Joint: cross-modal alignment from start. Sequential: simpler optimization/curriculum. Potential strategy: text/vision pretraining then multimodal fusion then video/audio/robot expansion. But catastrophic forgetting is possible. I would compare curricula experimentally and preserve replay of earlier modalities.

**Continual modality addition.** Suppose audio added late. If fine-tune mostly audio: text/vision may regress. Use: replay mixture, low LR, adapters/experts. Monitor protected capabilities. This is continual learning. The platform should support adding modalities without full restart if research requires it.

**“How would you scale to 100K accelerators?”.** Beyond normal parallelism, the platform must handle: topology, failure frequency, storage bandwidth, scheduler overhead. Hierarchical scheduling. Large logical meshes. Possibly relaxed synchronization between compute islands if network topology makes global sync too expensive. But algorithmic changes require evidence. Start from synchronous design and identify bottleneck.

**Cross-datacenter training.** If multimodal corpus or compute spans regions: global synchronous collectives may be infeasible. One option: local training islands. Periodic parameter synchronization. Benefits: use geographically separated compute. Costs: optimization drift, more complex convergence. This becomes a research question, not merely systems configuration.

**Data locality across regions.** Video datasets may reside in certain regions for: bandwidth, policy, residency. Moving petabytes is expensive. Possible: bring compute to data. Or precompute compact representations regionally. Distributed training architecture should account for data movement, not only parameter communication.

**End-to-end observability.** For one training step, trace: sample source, decode time, encoder time, shared backbone time, collectives, loss, optimizer. Then aggregate by modality. Without this, a multimodal training slowdown is almost impossible to localize.

**Synthetic canary samples.** Include known image/audio/video examples in periodic eval. Not training. They detect: decoder changes, preprocessing changes, modality routing bugs. If image canary suddenly fails after preprocessing update, catch before weeks of training.

**Data-pipeline checksums.** For deterministic normalized media: store hash. This lets you detect accidental preprocessing drift. Same raw image producing different normalized tensor under new library may be intentional or bug. Version transformations.

**Reproducibility challenge with nondeterministic video decode.** Different codec libraries/hardware may produce tiny differences. Exact bitwise reproducibility may be unrealistic. Define required reproducibility level: sample identity, transform version, statistical equivalence. Do not promise impossible bitwise identity unless needed.

**Security and malicious media.** Internet-scale multimedia ingestion can contain malformed codecs and adversarial files. Preprocessing should run in isolated workers. Training accelerator nodes should consume validated normalized data, not arbitrary raw media parsers. This reduces attack surface.

**Privacy.** Faces, voices, location metadata can be sensitive. Data governance pipeline must support: filtering, redaction, deletion. Multimodal data can reveal identity more strongly than text. Provenance and deletion lineage are essential.

**Image metadata.** EXIF can contain: GPS, device IDs. Usually strip unless explicitly needed. This is a data-minimization example. Preprocessing should not inadvertently preserve sensitive metadata.

**Training release gates.** Before large-scale run: small-scale loss sanity. Each modality individually trains. Cross-modal tasks improve. Data throughput meets target. No modality causes extreme gradient instability. Parallelism topology validated. Checkpoint/restore verified. Then scale. Do not discover basic modality bug at 20K accelerators.

**Staged scale-up.** For example:

```math
32 \rightarrow 256 \rightarrow 2048 \rightarrow 16K
```

At each stage verify: MFU, network scaling, data throughput, loss equivalence. This catches topology bottlenecks early. A frontier run should have commissioning phases.

**Strong 5-minute answer.** A good condensed response: “I would separate raw modality ingestion from a shared token-level training interface. Text is tokenized directly, while images, video and audio use modality-specific encoders that compress them to a common hidden/token representation. Video especially must be aggressively compressed because naïve frame-by-frame patch tokenization makes sequence lengths explode.” Then: “The core platform problem is heterogeneous compute. Samples vary from a few hundred text tokens to tens of thousands of video tokens, so I would use length- and compute-aware sampling, packing and load balancing rather than equal samples per rank. Mixture scheduling should track compute share as well as sample/token share, and all modality weights, loss weights and curriculum changes are versioned.” Then: “At frontier scale, the shared backbone uses TP/PP/CP/DP as in large language-model training, while modality encoders create additional load imbalance and I/O pressure. Media is stored as immutable raw data plus versioned normalized/derived tiers, decoded through large sequential shards with local caching and hardware acceleration. If encoders are frozen, precomputing latent tokens can trade storage for accelerator compute.” Then: “Evaluation is decomposed by modality and cross-modal grounding. I would use causal modality ablations—remove or shuffle video/audio/image—to ensure the model actually uses each modality, and closed-loop evaluation for robotics. Every checkpoint records mixture state, encoder versions, data cursors and parallelism topology so failures are reproducible.” That is a strong answer.

**What distinguishes a senior answer.** A medium answer says: “Use separate encoders and a Transformer.” A senior answer notices that video token counts can dominate compute; mixture weights and compute shares are different; equal sample counts create stragglers; media preprocessing can become the true bottleneck; frozen versus trainable encoders radically changes architecture; packing requires block-diagonal attention; dynamic modality mixtures must be checkpointed for reproducibility; cross-modal ablation is needed to prove the model actually uses each input; and the serving architecture feeds back into how modality representations should be trained. That is the level you want for DeepMind system design.

### Expert check: Mock 2 (multimodal training)

**The data path is a throughput problem with a number.** A 100B-active-parameter model at 40% of H100 peak consumes about 660 tokens per second per GPU, 10.8 million per second on 16,384 GPUs. If 40% of the tokens come from video at 256 tokens per frame after the encoder, the input pipeline must decode about 17,000 frames per second, continuously, without stalling the trainer. That is why the mock's decode concerns lead to precomputed visual tokens, hardware decoders and local caching. The trade-off is the one the mock states: precomputation fixes the encoder version into the dataset. Mixture weights should be accounted in compute per modality, as the mock says, and the mixture itself is an allocation problem with diminishing returns per source (Chapter 90, "Repeated data and the mixture as an allocation problem").

**Rubric: what fails the bar.** A candidate fails who counts samples instead of compute per modality, tokenizes video frame by frame without compression, lets encoder versions mix in one dataset, or ignores the decode budget. A candidate passes who normalizes the mixture by compute, sizes token counts per modality, budgets the input pipeline against trainer throughput, and evaluates per modality as well as jointly (Chapter 93; ML Chapter 26).

## Mock 3: Design a Frontier Distributed RL and Agent-Training Platform

> **Interview prompt.** Design a distributed RL and agent-training platform for frontier models generating billions of trajectories across simulated environments, coding sandboxes, browser tasks, and games.

> **What this mock combines.** This mock goes deeper than the coding-agent mocks into rollout scheduling, actor/learner decoupling, on-policy freshness, reward/grader infrastructure, heterogeneous environments, replay, policy lag, inference serving, checkpoint publication, curriculum, and cluster economics.

Assume the interviewer asks: “Design the infrastructure to train frontier agents using reinforcement learning across coding sandboxes, browser environments, games, simulated worlds, and tool-use tasks. The system should generate billions of trajectories, support on-policy or near-on-policy learning, scale across large accelerator clusters, and handle slow heterogeneous environments.” This is substantially harder than ordinary supervised training because training throughput is no longer just: GPU forward/backward throughput. The actual system is:

**Policy → Environment → Trajectory → Reward/Grader → Learner → New Policy**

and every stage can become the bottleneck. The critical system-design insight is:

**frontier RL is an actor–environment–inference–grader–learner pipeline**

rather than one monolithic distributed job.

**Clarify the workload first.** I would start with: “I would separate environment execution from policy inference and from learning, because they have fundamentally different resource profiles. Browser and coding environments are CPU/I/O-heavy and highly variable in duration; policy inference is GPU-heavy and benefits from continuous batching; the learner is large synchronous distributed training. I would decouple those three resource pools.” Assume: policy: 70B model. Peak concurrent environments: 500K. Average trajectory: 40 agent steps. Average policy output per step: 200 tokens. Some tasks complete in seconds. Others run for 30min. Reward sources include: unit tests, game score, browser task completion, tool-state verification, learned graders. The first architectural consequence is obvious:

**do not make rollout workers host full policy replicas individually.**

**High-level architecture.**

```text
                         Task / Curriculum Service
                                  |
                                  v
                           Rollout Scheduler
                                  |
              +-------------------+-------------------+
              |                                       |
              v                                       v
        Environment Workers                     Policy Servers
    coding/browser/game/sim                    GPU inference fleet
              |                                       ^
              | action request                         |
              +--------------------->------------------+
              |
              v
          Trajectories
              |
              v
        Reward / Grader
              |
              v
       Trajectory Store
              |
              v
           Learner
      TP / PP / DP / FSDP
              |
              v
        Model Registry
              |
              v
       Policy Publication
              |
              +----------------------> Policy Servers
```

The major control loops are:

rollout production and learner consumption. The platform must keep them balanced.

**Capacity arithmetic.** Suppose $N_{\mathrm{env}}=500,000$. Each environment requests one policy action every 5s on average. Policy request rate:

```math
\mathrm{QPS}_{\mathrm{policy}} = \frac{500,000}{5} = 100,000~\mathrm{requests}/s
```

If average output is 200 tokens:

```math
R_{\mathrm{out}} = 100,000\times200 = 20M~\mathrm{output}~\mathrm{tokens}/s
```

Suppose average context presented at each action is 8K tokens. Input rate:

```math
R_{\mathrm{in}} = 100,000\times8000 = 800M~\mathrm{input}~\mathrm{tokens}/s
```

That immediately tells us inference can easily dominate RL infrastructure cost.

**Rollout inference is not ordinary chat serving.** In production inference, objective may be p99 latency. In RL rollout generation, objective is closer to:

**trajectories or useful tokens per dollar**

subject to environment starvation and policy freshness. Latency matters only because environments wait for actions. A rollout scheduler can tolerate more batching than interactive chat. This gives us more freedom to optimize throughput.

**Continuous batching.** Thousands of actors send policy requests asynchronously. Use continuous batching: new sequences join decode as capacity becomes available. This improves GPU utilization. But actor contexts can be highly variable: 1K, 10K, 100K tokens. Therefore separate: short, medium, long-context queues. Otherwise giant contexts create head-of-line blocking.

**Sticky routing and KV reuse.** Agent trajectory repeatedly queries same policy with growing context. If each step goes to different replica: the system repeatedly recomputes long prefix. Better: sticky route session to same inference worker where possible. Keep: $`\mathrm{KV}_{\mathrm{session}}`$. Then next action can reuse previous context. This can dramatically reduce prefill cost. But KV memory becomes a scheduling constraint.

**Session KV economics.** Suppose average session context: 16K tokens. If model KV cache uses 320KiB/token as an illustrative large-GQA model figure: $16K\times320\mathrm{KiB} \approx5\mathrm{GiB}$ per active trajectory. Clearly impossible for hundreds of thousands of sessions simultaneously at full precision. So production rollout system likely needs combinations of: shorter representations, GQA, KV quantization, context compression, session eviction/recompute. This is why long-horizon agents are an infrastructure problem.

**External agent state versus full transcript.** Do not necessarily feed entire trajectory every step. Maintain structured external state: task, plan, tool outputs, important observations, summaries. Then construct context:

```math
C_t = \mathrm{RecentHistory} + \mathrm{StructuredState} + \mathrm{RetrievedRelevantHistory}
```

This reduces context growth from O(T) to more manageable bounded memory. It also reduces rollout cost.

**Environment workers should be CPU-heavy, not GPU-heavy.** Coding environment: container/VM, compiler, tests, filesystem. Browser environment: browser engine, network simulation, DOM. Game/simulation: CPU/GPU simulator. These resources are very different from policy GPUs. Therefore use heterogeneous pools. For example $`\mathrm{CPU}_{\mathrm{env}}`$ pool, $`\mathrm{GPU}_{\mathrm{policy}}`$ pool, $`\mathrm{GPU}_{\mathrm{learner}}`$ pool. Independent autoscaling is essential.

**Why decoupling matters.** If every actor owns: one environment + one policy GPU, then when environment spends: 20s running tests, GPU sits idle. If every GPU serves many environments: environment delays from one actor are hidden by others. This is the actor–inference decoupling principle.

**Environment heterogeneity.** Suppose: coding task step: 5s average. Browser: 500ms. Game simulator: 20ms. One scheduling policy cannot treat them identically. Create queues by: environment type, expected duration, resource requirements, priority. This prevents slow tasks from blocking fast ones.

**Rollout scheduler.** The scheduler assigns tasks based on: policy version, task difficulty, environment availability, curriculum, resource budget. For task i, metadata:

```math
(\mathrm{taskType}, \mathrm{difficulty}, \mathrm{maxSteps}, \mathrm{timeout}, \mathrm{rewardType}, \mathrm{resourceClass})
```

This enables capacity planning and curriculum control.

**Trajectory schema.** Every trajectory should capture: taskID, environmentVersion, policyVersion, state/observation, action, logprob, reward, termination, tool/environment events. For policy-gradient methods, old-policy log probabilities are critical. Without them, you may not be able to compute importance ratios or PPO-style objectives later.

**Policy freshness.** Suppose learner produces $\pi_{t}$. Actors may still generate trajectories from $\pi_{t-10}$. Define policy lag:

```math
L = \mathrm{version}_{\mathrm{learner}} - \mathrm{version}_{\mathrm{actor}}
```

For strongly on-policy methods: large L is problematic. For off-policy methods: more lag may be acceptable. Infrastructure design depends heavily on algorithm.

**PPO-style freshness.** For PPO, policy ratio:

```math
r_t(\theta) = \frac{ \pi_\theta(a_t|s_t) }{ \pi_{\theta_{\mathrm{old}}}(a_t|s_t) }
```

If actor trajectories come from very old policy: ratio distribution broadens. Clipping discards much useful signal. Therefore:

**rollouts should remain reasonably fresh.**

This creates tension with high rollout throughput.

**Policy publication cadence.** Too frequent publication: large model-transfer overhead. Too infrequent: stale actors. Suppose: 70B BF16 weights: 140GB. If 1000 inference replicas each download directly: 140TB per update. Obviously expensive. Use hierarchical model distribution.

**Hierarchical weight distribution.**

```text
Central Model Registry
          |
          v
 Regional / Rack Cache
          |
          v
     Node-local cache
          |
          v
     Inference replicas
```

Replicas load from nearest cache. Use: content-addressed shards. Potentially publish only adapter/delta if training setup allows. This can drastically reduce model-update traffic.

**Adapter-based rollout updates.** If base model fixed and RL updates LoRA/adapters: distribution artifact may be $\ll 140\mathrm{GB}$. This enables much faster policy refresh. Trade-off: limits trainable capacity. For frontier RL you may eventually require full-weight updates. But adapter stages can be attractive for early experimentation.

**Learner architecture.** The learner is ordinary large-model distributed training, using: TP, PP, DP/FSDP, possibly CP. Input is trajectory tokens rather than raw pretraining corpus. But RL batches contain additional tensors: old log probabilities, advantages, returns, values, rewards, masks. This increases data-pipeline complexity.

**PPO objective.** Simplified:

```math
L^{\mathrm{PPO}} = E_t [ \min( r_tA_t, \mathrm{clip}(r_t,1-\epsilon,1+\epsilon)A_t ) ]
```

Often plus: value loss, entropy bonus, KL penalty. System must preserve: $\pi_{\mathrm{old}}$ information. That is why trajectory provenance matters.

**Advantage estimation.** With GAE:

```math
\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)
```

```math
A_t = \delta_t + \gamma\lambda A_{t+1}
```

For long agent trajectories, advantage computation can span many steps. Trajectory assembler must reconstruct complete episodes or appropriately truncated fragments.

**Variable-length trajectories.** Some tasks: 5 steps. Others: 500. Padding wastes memory. Use packed sequence training with episode masks. For RL, must ensure: advantage/return boundaries do not cross episodes. This resembles packed pretraining but with richer per-token metadata.

**Token-level versus trajectory-level rewards.** Some rewards apply at final completion: $R_T$. Then credit assignment over long trajectory is hard. Other signals: compiler passes, tests passed, tool success can provide intermediate reward. Infrastructure should support: sparse terminal, dense process, verifier-derived rewards. But reward semantics must remain versioned.

**Grader service.** Different tasks use different graders. Coding: unit tests. Browser: final DOM/state. Math: exact verifier. Games: score. Open-ended: learned judge. Architecture:

```text
Trajectory
   |
   +--> deterministic verifier
   |
   +--> learned grader
   |
   +--> safety grader
   |
   v
Reward record
```

The strongest available verifier should dominate.

**Learned graders can become bottlenecks.** If every trajectory requires a second 70B judge: reward computation may rival rollout cost. Use: small specialized graders where possible, batching, caching, deterministic checks. Reserve expensive judges for ambiguous cases.

**Reward versioning.** A trajectory scored under $R_{v1}$ is not automatically comparable to one under $R_{v2}$. Store grader version. When changing reward model, either: re-score stored trajectories, or treat distributions separately. Otherwise learner consumes inconsistent reward semantics.

**Reward hacking.** The policy optimizes the grader. Therefore:

**grader robustness**

must be treated as system reliability. Examples: coding agent edits tests. Browser agent manipulates page marker. Game agent exploits simulator bug. The environment and verifier must isolate reward channel.

**Hidden tests.** For coding: agent can access visible tests. Reward uses hidden tests inaccessible to sandbox. Otherwise agent can overfit or modify reward mechanism. This is directly analogous to protected release evals.

**Environment isolation.** Coding/browser tasks must be sandboxed. No access to: hidden tests, grader APIs, future trajectories, production secrets. Otherwise RL will discover exploits. At sufficient scale, assume the policy will find any accessible shortcut. This is a core frontier-RL principle.

**RL is adversarial against its own reward implementation.** This is different from supervised training. In supervised learning, examples are fixed. In RL, policy searches action space for ways to maximize reward. Therefore environment and reward implementation should be threat-modeled like security boundaries.

**Grader ensembles.** For open-ended tasks, use: multiple graders, possibly rule-based checks. If graders disagree: route to expensive/human evaluation. Reward can be:

```math
R = \mu_{\mathrm{grader}} - \lambda\sigma_{\mathrm{grader}}
```

to penalize uncertainty. But correlated judge biases remain.

**Curriculum.** If tasks range: easy to impossible, sampling uniformly wastes compute. Too easy: no gradient signal. Too hard: all rewards zero. Best tasks often lie near learning frontier. Maintain success estimate $p_i$. Sample more where $p_i$ is intermediate. For example $0.2< p_i<0.8$. Exact strategy depends on objective.

**Difficulty estimation.** Difficulty can come from: historical success rate, teacher model, task metadata, learned value model. Update dynamically as policy improves. Task scheduler becomes a curriculum-learning service.

**Preserve hard and easy anchors.** If curriculum focuses only on frontier: model may forget easy tasks. Maintain replay across: easy, medium, hard. Also keep fixed evaluation tasks separate. This prevents unstable moving-target training.

**Exploration.** Rollout temperature affects: diversity, reward discovery, trajectory quality. Too low: policy repeats same failures. Too high: wastes environment budget. Could adapt exploration by task difficulty. Hard tasks: higher sampling/search. Easy tasks: greedy. Again, rollout scheduler can control inference parameters.

**Best-of-N.** For task with single-rollout success: p. Generate: N. Probability at least one succeeds: $1-(1-p)^N$. This creates high-quality successful trajectories. Then distill: search→policy. But best-of-N multiplies inference cost. Use where value justifies.

**Search-enhanced rollouts.** Coding agent can branch. At state s: generate multiple actions. Run tests. Keep promising branch. This resembles tree search. Trajectory store may contain: tree, not just linear episode. Training infrastructure should represent branch provenance.

**Search-to-policy distillation.** If search succeeds at 60% but pass@1 policy only 20%, there is a large distillation opportunity. Train on successful search trajectories. Goal:

**convert test-time compute into learned policy quality.**

This is a central agent-training pattern.

**Replay buffer.** RL trajectories are expensive. Can reuse them. But on-policy methods limit reuse. Maintain: recent on-policy pool, successful replay, failure/recovery pool, rare task pool. Each sample records age/policy version. The learner chooses according to algorithm.

**Replay ratio.** Define:

```math
\rho = \frac{ \mathrm{learner}~\mathrm{samples}~\mathrm{consumed} }{ \mathrm{new}~\mathrm{rollout}~\mathrm{samples} }
```

If $\rho\gg1$, compute efficient but data stale. If $\rho<1$, rollout generation may be wasted. Tune based on algorithm and learner capacity.

**Backpressure.** Suppose actors produce 10M trajectories/hour. Learner consumes: 5M. Queue grows unbounded. Need backpressure. Options: slow actors, drop low-value/stale trajectories, increase learner capacity. Never let object storage become accidental infinite replay buffer.

**Conversely learner starvation.** Learner GPUs idle waiting for rollouts. Need: more environment workers, more policy inference capacity, easier/shorter tasks, replay older data if algorithm permits. Monitor: learner data wait. At frontier scale, idle learner cluster can be extremely expensive.

**Throughput matching.** Let: $R_{\mathrm{rollout}}$ be useful training tokens/sec produced. Learner consumes: $R_{\mathrm{learn}}$. Healthy system: $R_{\mathrm{rollout}} \approx R_{\mathrm{learn}}/\rho$. This is the core capacity equation. Every major subsystem should be dimensioned around it.

**Actor lag.** Define: $L_v = v_{\mathrm{learner}} - v_{\mathrm{actor}}$. Monitor distribution. If p95 lag grows: policy publication/inference refresh bottleneck. Could temporarily stop stale actors. Or importance-weight if algorithm supports. Do not silently train strongly on ancient trajectories.

**Policy-update churn.** If learner updates too frequently, actors spend time reloading. Effective rollout throughput drops. There is an optimum update cadence. Measure: quality gain/update versus: distribution overhead. This is a system–optimization coupling.

**Snapshot consistency.** A trajectory must be generated by one known policy version or explicitly record per-step versions. Do not silently switch policy mid-episode unless algorithm is designed for it. For long tasks, this creates a trade-off. Option: pin policy for whole episode. Pros: clean trajectory. Cons: stale long-running actors. Or allow mid-episode update and log it. Algorithm must understand mixed-policy data.

**Long-running environments.** A browser task lasting: 30min can be generated using stale policy by completion. Possible: keep episode pinned. Use more off-policy learner. Or divide into fragments. There is no universal answer. The infrastructure should make policy version explicit.

**Environment snapshots.** For expensive tasks, snapshot state periodically. Then after bad action: branch/restart from checkpoint. Useful for: search, counterfactual rollouts, recovery training. Coding: Git workspace snapshot. Browser: browser state snapshot. Games: sim state. Environment snapshot capability is a powerful research primitive.

**Counterfactual branching.** At state $s_t$, try actions: $a_1,\dots,a_k$. Observe outcomes. This creates pairwise preference/process data. Much more informative than only terminal trajectories. But multiplies environment compute. Scheduler can selectively branch at uncertain states.

**Value model.** Train: $V(s) = P(\mathrm{success}\mid s)$ or expected return. Uses: search pruning, curriculum, credit assignment. But if value model becomes stale as policy changes, search quality degrades. Version and retrain alongside policy.

**Environment versioning.** A browser benchmark changes website. Coding repo dependency changes. Game simulator bug fixed. Then trajectories are not directly comparable. Store environmentVersion. Pin dependencies. Evaluation environments should be immutable. Training environments can evolve but changes must be explicit.

**Environment determinism.** For debugging: same: state, action should ideally reproduce. Some environments inherently stochastic. Then store: seed. Deterministic replay is enormously valuable for diagnosing reward exploits and policy regressions.

**Browser challenges.** External web is unstable. For training/evaluation, often use: controlled browser environments, snapshots, synthetic sites. Why? Reproducibility, safety, no internet-side effects. Open web can be used separately but requires stronger sandboxing.

**Coding environments.** Each task needs: repository snapshot, dependency environment, tests, resource limits. Use content-addressed base images to reduce startup cost. Cold container startup can dominate throughput. Maintain warm sandbox pool.

**Sandbox pool economics.** Suppose container cold start: 3s. Task average: 30s. 10% overhead. Warm pool can reduce to 100ms. At millions of tasks/day, this matters greatly. Environment infrastructure optimization can rival model optimization.

**Environment scheduling by resource class.** Some code tasks require: 2GB RAM. Others: 64GB. Some simulators require GPU. Assign resource classes. Otherwise overprovision every environment for worst case. Scheduler should bin-pack tasks.

**Learned environments/world models.** To reduce expensive real/simulator interaction, train world model. Then generate imagined rollouts. But model bias can be exploited. The policy may learn behavior that succeeds only in learned simulator. Therefore use world-model rollouts as augmentation, anchored by real-environment trajectories. Evaluate sim-to-real gap.

**Asynchronous actor–learner.** Strict lockstep: wait for all actors is terrible because trajectory duration variance is huge. Use asynchronous actors pushing completed fragments. Learner forms batches continuously. This avoids stragglers. But increases policy lag. Thus asynchronous architecture trades: utilization against: on-policy freshness.

**Synchronous RL can still be useful.** For algorithms requiring tightly on-policy batches: generate fixed rollout batch under same policy. Barrier. Update. Simple semantics. But environment stragglers dominate at scale. Possible mitigation: oversampling actors and accept first: N completed. Discard stragglers. That introduces selection bias if task duration correlates with difficulty. Need care.

**Straggler bias.** Suppose hard tasks take longer. If scheduler always accepts first completed rollouts: training data overrepresents easy tasks. This can silently bias curriculum. Important advanced point. Solutions: deadline-aware weighting, task quotas, asynchronous inclusion.

**Reward latency.** Some graders immediate. Human evaluation may take hours. Do not block entire pipeline. Trajectory can enter: pending_reward. Once reward arrives: becomes training eligible. But very delayed rewards may be stale relative to current policy. Use them for: SFT/preference training rather than strict on-policy RL.

**Human feedback integration.** Human annotation is expensive. Prioritize: grader disagreement, high-impact uncertain cases, novel behaviors. Do not send all trajectories. Human feedback can update: reward model, preference dataset, safety policies. This is active evaluation/training.

**Safety during rollout.** Training agents may discover destructive behavior. Environments should be isolated. For browser agents: no unrestricted production credentials. For code: no external network by default. RL exploration should never be permitted to create real-world unsafe side effects merely because it is “training.” Sandboxing is part of the training algorithm.

**Tool-use permissions.** Training environment can simulate tools. If real APIs are necessary: scoped credentials, rate limits, test accounts. No production-wide privileges. The actor policy should be treated as adversarial toward reward.

**Trajectory storage capacity.** Suppose 1B trajectories. Average: 50K tokens. At 4bytes/token just token IDs: $1B\times50K\times4 = 2\times10^{14}$ bytes, 200 TB. *(Corrected in this edition: the handbook wrote 200 PB.)* The token IDs alone are therefore manageable; observations, images, log-probabilities and tool outputs multiply the footprint by one to three orders of magnitude, and that is what makes retention policy necessary. Storage policy is critical.

**Tiered trajectory storage.** Hot: recent trajectories for RL. Warm: high-value success/failure/recovery samples. Cold: compressed archival/statistics. Potentially store raw environment artifacts separately. Deduplicate repeated prefixes/repositories. Retention depends on reproducibility requirements.

**Compression.** Store: token IDs, not strings where possible. Images/video in compressed form. Sparse event logs. Avoid duplicating shared repository snapshot in each trajectory. Reference content-addressed artifact. This can reduce storage by orders of magnitude.

**Successful trajectories are not enough.** If train only successes: agent may fail to learn recovery. Preserve: near misses, failure states, successful recoveries. These are highly informative. A robust agent must know what to do after a mistake.

**Failure replay.** Weight states where: agent loops, tool errors, compilation fails, browser changes. This teaches recovery. The earlier coding-agent insight generalizes to all agent RL.

**Model collapse from narrow success replay.** If successful trajectories all use one strategy: distillation reduces exploration diversity. Keep varied successful solutions. Measure policy entropy/behavioral diversity. Otherwise best-of-N distillation can collapse to brittle mode.

**Reward normalization.** Different tasks produce different reward scales. Game: 0-1000. Coding: 0/1. Browser: 0-1. Raw mixing lets games dominate gradients. Normalize within task/domain or map to standardized utility. But normalization changes objective. Track carefully.

**Multi-task RL objective.** Could define: $J = \sum_k w_kJ_k$. Weights: $w_k$ encode task importance. Sampling weights and reward scaling both matter. This mirrors multimodal mixture training. A frontier RL platform needs configurable task mixtures.

**Gradient interference across tasks.** Coding gradients may conflict with browser-agent gradients. Monitor task-specific gradient similarity. If severe: adapters, experts, task-conditioned routing. But do not add specialization unless measured. Shared agent backbone may enable transfer.

**Specialized heads/adapters.** Potential: shared backbone. Tool/browser/coding adapters. Advantages: less interference. Disadvantages: less cross-task transfer, more serving complexity. System should support controlled experiments. Again, infrastructure enables research.

**Policy evaluation.** At every model version: run fixed hidden environments. Metrics: pass@1, pass@k, cost/success, steps/success, tool errors, safety violations. Do not evaluate only training reward. Reward can be exploited. Hidden environment success remains critical.

**Online-training reward versus hidden eval.** Plot: $R_{\mathrm{train}}(t)$ and $`\mathrm{Success}_{\mathrm{hidden}}(t)`$. If reward rises while hidden success plateaus/falls: grader overoptimization. Stop training. This is the RL equivalent of validation overfitting.

**Evaluation environments must be inaccessible.** If policy can access hidden tests or benchmark state through tools: evaluation is invalid. Strict isolation. This is especially important for agents because they can actively search environment.

**Rollout observability.** For each actor pool: environment utilization, policy wait, environment-step time, trajectory length, success, policy version lag. For inference fleet: queue, prefill tokens, decode tokens, KV occupancy. For learner: tokens/s, MFU, data wait. End-to-end bottleneck diagnosis depends on this decomposition.

**Little’s Law.** If $\lambda=100K$ policy requests/s. Average policy request latency: 0.2s. Concurrent requests: $L=\lambda W=20K$. Useful for inference fleet sizing. For environments: if starting: 1000 tasks/s and average episode lasts: 100s, average active: 100K environments. Basic queueing math belongs in the answer.

**Dynamic autoscaling.** Inference pool scales with: queued tokens, environment wait. Environment pool scales with: task backlog, resource class. Learner usually scales less elastically because large distributed topology fixed. Thus actor/inference pools absorb short-term fluctuation.

**Learner topology changes are expensive.** Changing from: 512 to: 1024 GPUs may require resharding optimizer/model. Therefore learner capacity is usually provisioned in large stable blocks. Rollout side can elastically adapt more easily. This influences system architecture.

**Spot/preemptible compute.** Environment workers: good candidates for preemptible compute if state snapshot/restart cheap. Inference replicas: possible with redundancy. Learner: riskier due synchronized topology. Use cheap unreliable capacity where failure domain is isolated. This is cost-aware systems thinking.

**Policy checkpoint cadence.** Learner checkpoints for: recovery and: publication. Not every recovery checkpoint must be pushed to actors. Decouple: checkpoint cadence from policy publish cadence. This reduces distribution load.

**Model publication gate.** Do not publish every learner update blindly. Run fast sentinel eval. If: nonfinite, catastrophic regression, tool syntax failure, block publication. Actors stay on previous stable policy. This prevents one bad optimizer update from poisoning millions of rollouts.

**Canary actor pool.** New policy version first goes to small actor subset. Compare: reward, tool-error, latency. If healthy: ramp rollout fleet. This is model deployment within training infrastructure. Frontier RL platform needs internal canarying too.

**Bad policy rollback.** If new policy enters degenerate loop: rollback actor fleet to previous version. Learner may also restore checkpoint. Preserve bad trajectories for diagnosis, but do not let them dominate training. Operational safety matters even inside training.

**Numerical instability in RL.** RL rewards/advantages can have high variance. Monitor: KL, entropy, gradient norm, advantage distribution, value loss, clip fraction. Sudden: KL spike can indicate overly aggressive update. Automatic guardrails can reject publication.

**PPO clip fraction.** If most samples are clipped: $r_t\notin[1-\epsilon,1+\epsilon]$ the learner is moving too far from behavior policy. Could be: too many epochs, high LR, stale rollouts. This is both optimization and systems diagnostic. High actor lag can manifest as high ratio mismatch.

**KL as freshness signal.** Monitor:

```math
D_{\mathrm{KL}}(\pi_{\mathrm{new}}\|\pi_{\mathrm{behavior}})
```

High KL means trajectory relevance falling. Instead of only version count, actual policy divergence is more meaningful. Two versions may differ little; one update may differ greatly.

**Off-policy correction.** Importance ratio:

```math
w = \frac{ \pi_{\mathrm{target}}(a|s) }{ \pi_{\mathrm{behavior}}(a|s) }
```

For long trajectories, products of ratios explode/vanish. Practical methods use clipping/truncation. But high staleness remains hard. Infrastructure should not assume arbitrarily old data can be corrected away.

**Why not fully asynchronous Hogwild-style learner?** Large Transformers require coordinated distributed updates. Parameter-server asynchronous SGD across huge model can introduce stale gradients and enormous communication complexity. Better: asynchronous rollout generation, synchronous large-model learner. This separation is key.

**Why not colocate rollout inference with learner GPUs?** Learner wants stable full utilization. Rollout inference demand is bursty. Sharing GPUs introduces interference. Could use unused capacity opportunistically, but dedicated pools simplify performance. At frontier scale, specialization often wins operationally.

**Why not use the learner model directly for rollouts?** Because learner topology might be optimized for backward pass, e.g.: PP/TP configuration with poor low-latency decode. Serving replicas can use different inference topology/quantization. Training and rollout inference have different optimal configurations. This is a critical point.

**Quantized rollout inference.** Could actors use INT8/FP8 policy while learner trains BF16? Benefits: cheaper rollout. But generated policy distribution differs from exact learner. If quantization changes behavior materially: on-policy assumptions weaken. Need evaluate divergence. A lightweight quantization preserving outputs may be worthwhile.

**Distilled actor policy.** Another approach: large learner/teacher. Smaller actor model generates most rollouts. Teacher evaluates/corrects. Cheaper, but then RL is optimizing different policy. Can use teacher–student distillation, but architecture and objective become different. Useful at enormous rollout scale.

**Multi-policy population.** For exploration, maintain multiple policies. Could include: current, high-temperature, specialized agents. This increases diversity. But trajectory provenance must record policy. Training objective must know which behavior generated actions. Population-based training is possible but much more complex.

**Self-play.** For games/multi-agent tasks: policy generates opponents. Need opponent pool. If train only against latest self: cyclic forgetting. Maintain historical checkpoints. Sample opponents across skill range. This is a distinct rollout subsystem.

**Self-play rating.** Use Elo/TrueSkill-like ratings. Curriculum chooses opponents near competence frontier. Too weak: no learning. Too strong: no signal. This is analogous to task curriculum.

**Adversarial environment generation.** A generator can create tasks specifically where policy fails. This increases training efficiency. But generator may produce unrealistic or impossible tasks. Need validity filter. Task-generation itself becomes a research loop.

**Data quality in RL.** A billion trajectories are not equally useful. Useful trajectory might have: novel failure, successful difficult task, high disagreement, recovery. Build trajectory prioritization. The platform should support: $\mathrm{Priority}(\tau)$. This can improve learner efficiency dramatically.

**Priority can create bias.** If sample only “interesting” failures: distribution no longer matches target task distribution. Use importance weighting or mixed random replay. Maintain representative baseline. Same lesson as active learning elsewhere.

**Cost accounting.** For task i:

```math
C_i = C_{\mathrm{env}} + C_{\mathrm{policy}} + C_{\mathrm{grader}} + C_{\mathrm{learner}~\mathrm{attribution}}
```

Measure: $\mathrm{SuccessGain} / \mathrm{USD}$. At frontier RL scale, environment and grader costs can rival learner. Optimize end-to-end economics.

**Example bottleneck calculation.** Suppose learner consumes: 5M training tokens/s. Replay ratio: $\rho=4$. Need fresh rollout rate: $\frac{5M}{4} = 1.25M$ tokens/s. If rollout inference currently: 800K, learner eventually becomes data-starved. Either: increase inference, reduce learner, increase replay ratio if algorithm permits. This is the capacity reasoning interviewer wants.

**Environment bottleneck calculation.** Suppose each coding episode averages 20 actions. Environment processing between actions: 4s. Policy inference: 0.5s. Episode compute $20\times4.5=90s$. Only 11% of wall time is model inference. Adding policy GPUs may not improve trajectory throughput much. Need more/faster sandbox workers. Always identify the actual bottleneck.

**Conversely browser tasks.** Environment step: 50ms. Policy: 500ms. Now policy inference dominates. Same platform, different resource ratio. Resource-class scheduling is necessary.

**Fault tolerance.** Actor fails: discard/restart one trajectory. Inference replica fails: reroute sessions; maybe recompute KV. Learner rank fails: whole distributed learner may need checkpoint restart. Trajectory store fails: potential large data loss. Each subsystem has different failure semantics. Do not design one universal recovery mechanism.

**Environment actor restart.** Persist task ID and possibly snapshot. If actor dies: restart. But if environment is stochastic, reproduced trajectory differs. That's acceptable for training, less acceptable for forensic replay. Store seed where possible.

**Inference failover.** If sticky replica dies: session KV lost. Options: recompute from stored transcript/state, or route to new worker. This incurs prefill spike. Capacity needs headroom for replica failures. Rollout throughput should degrade gracefully.

**Learner recovery.** Checkpoint: model, optimizer, scheduler, RNG, sampler/replay cursor. Restore. Since rollout producers continue during learner restart, queue may fill. Backpressure or temporarily buffer. The decoupled architecture improves resilience.

**Reward-service outage.** Do not silently assign: $\mathrm{reward}=0$. Mark pending. If deterministic grader unavailable: retry. If prolonged: slow relevant rollout production. Incorrect reward is worse than delayed reward. Reward integrity is a hard training-data requirement.

**Environment version bug.** Suppose browser environment update makes task impossible. Success collapses. Before blaming policy: check environment version. Canary environments. Run fixed reference policy. If reference also fails: environment regression. This is equivalent to using a control model.

**Reference policy canary.** Keep frozen policy: $\pi_{\mathrm{anchor}}$. Continuously run a small sample. If both current and anchor performance fall: environment/reward changed. If only current falls: policy changed. Excellent production diagnostic.

**Reward canary.** Known trajectories with fixed expected scores. Run graders periodically. If grader score changes: reward-model/service regression. This protects training from corrupted feedback.

**Security.** Coding/browser environments are untrusted. Separate network segments. No grader secrets. No hidden tests in reachable filesystem. Tool credentials short-lived and scoped. Assume RL policy will actively discover any exploitable path. This is stronger than ordinary sandbox hygiene.

**Evaluation must remain outside training loop.** Keep hidden environments/tasks. If every benchmark becomes curriculum: eventually overfit. New tasks should be continually generated/curated. Release quality should be measured on untouched distributions.

**Strong 5-minute answer.** A concise strong answer: “I would decouple the system into environment actors, shared GPU policy-inference servers, graders, a trajectory store, and a synchronous distributed learner. Coding/browser/game environments are heterogeneous and often CPU- or simulator-bound, while policy inference is GPU-bound and benefits from continuous batching, and the learner has a very different high-throughput training topology. Colocating all three would waste hardware.” Then: “I would dimension the system from rollout demand: concurrent environments times action rate gives policy QPS, and context/output lengths give token throughput. Sessions are sticky to inference workers when possible for KV reuse, with separate length queues and bounded context/state compression for long agents.” Then: “Every trajectory records policy version, environment version, actions, log-probs, rewards and grader versions. On-policy freshness is explicitly monitored through actor lag and policy KL. Model publication is hierarchical and canaried because distributing 100+ GB checkpoints to thousands of rollout replicas can itself become a bottleneck.” Then: “The reward path is treated as trusted training infrastructure. Deterministic verifiers are preferred, hidden tests and grader state are isolated from actors, learned graders are versioned and red-teamed, and reward-service failures never silently become zero reward. Curriculum focuses rollout budget near the policy's learning frontier while preserving replay of easy, hard, failure and recovery trajectories.” Finally: “The core capacity objective is to match fresh rollout production to learner consumption under the allowed replay ratio. I monitor environment wait, inference queue/KV, policy lag, learner data wait and training stability separately. The system should let us determine whether the bottleneck is environments, rollout inference, grading or the learner—not simply report overall GPUs at 50%.”

That is a strong DeepMind-level system-design answer.

**What separates a senior answer.** A medium answer says: “Use PPO with many parallel actors and a learner.” A senior answer notices that environment actors and model inference should be decoupled; long trajectories make policy freshness and KV storage nontrivial; rollout inference may cost more than the learner; policy publication can saturate storage/network; first-completed synchronous rollouts introduce straggler-selection bias; grader security is part of the optimization algorithm because RL searches for exploits; replay ratio and actor lag jointly determine data efficiency; and reference policies/reward canaries are needed to distinguish policy regressions from environment or grader regressions. That is the level to target.

### Expert check: Mock 3 (distributed RL and agent training)

**Correction and the binding resource.** The trajectory store holds 200 TB of token IDs, not 200 PB; the corrected text says so. The mock's own environment arithmetic is the more important estimate. If an episode spends 4 seconds in the environment and 0.5 seconds waiting for the policy per action, only 11% of its wall time is inference, so more inference GPUs barely speed up trajectory production; environment concurrency and snapshot speed do. For group-based RL the useful batch is smaller than the generated one. Prompts whose $G$ samples all succeed or all fail carry no signal, and long responses arrive late, which pushes toward asynchronous generation with bounded staleness (Chapter 91, "Generation schedules" and "The cost of a useful gradient signal"; the probabilities are computed in the expert check of Integrated Mock 4, Chapter 130).

**Rubric: what fails the bar.** A candidate fails who gives each environment its own copy of the model, synchronizes all actors to the slowest, defaults a failed grader to zero reward, or cannot say which resource bounds trajectory throughput. A candidate passes who separates CPU environments, GPU inference and the learner, balances them with Little's law and the replay ratio, and treats reward integrity as a hard requirement.

## Mock 4: Design a Research-Compute Platform for Thousands of Researchers Sharing a Massive Accelerator Fleet

> **Interview prompt.** Design a research-compute platform for thousands of researchers running millions of ML experiments on a shared accelerator fleet.

> **What this mock combines.** This mock covers job scheduling, gang scheduling, topology-aware placement, quotas, priority/preemption, experiment lineage, artifact management, spot/preemptible capacity, data locality, multi-tenant isolation, notebook-to-cluster workflows, debugging, utilization/fairness, and how to optimize the platform for research velocity rather than raw cluster utilization alone.

Assume the interviewer asks: “Design a research-compute platform used by thousands of ML researchers. The fleet contains tens of thousands of GPUs/TPUs across multiple clusters. Workloads range from single-GPU notebooks to 10,000-accelerator frontier runs. Researchers need fast iteration, reproducibility, fair access, high utilization, and strong debugging support.” This is not simply:

**build a Slurm cluster**

The objective is broader:

**maximize research velocity under finite compute**

while satisfying:

```math
\text{fairness}, \text{utilization}, \text{reliability}, \text{reproducibility}, \text{cost}, \text{isolation}
```

A platform with 95% accelerator utilization can still be terrible if every researcher waits three days to run a 5-minute experiment. So the key distinction is:

```math
\text{cluster utilization} \neq \text{research productivity}.
```

**Start with workload classes.** I would first say: “I would explicitly separate interactive exploration, small experiments, medium distributed jobs, and frontier-scale gang-scheduled runs, because their scheduling objectives and tolerance for queueing are very different.” For example: Interactive 1-8 accelerators. Duration: minutes to hours. Goal: low queueing latency. Small experiments 1-64 accelerators. Duration: minutes to a day. Goal: high experiment throughput. Medium distributed training 64-1024 accelerators. Duration: hours to days. Goal: topology-aware placement and stable throughput. Frontier runs 1K-16K+ accelerators. Duration: days to months. Goal: gang scheduling, dedicated topology, fault tolerance. Trying to serve all four with one scheduling policy usually fails.

**Define platform success metrics.** Do not optimize only GPU Utilization. I would monitor at least:

**time-to-first-result**

**experiment throughput**

**accelerator utilization**

**queue wait**

**job success rate**

**effective accelerator hours delivered**

**reproducibility**

For research productivity, an especially useful metric is $T_{\mathrm{idea}\rightarrow \mathrm{result}}$. That includes: code launch, queue, startup, run, logging, debugging.

**High-level architecture.**

```text
Researcher / CI / Notebook
          |
          v
     Job API / SDK
          |
          v
   Experiment Registry
          |
          v
      Scheduler
   /      |       \
  /       |        \
quota   placement   priority
  \       |        /
   \      |       /
       Cluster Manager
          |
          +-----------------------------+
          |              |              |
          v              v              v
      GPU/TPU pool   CPU/data pool   storage/cache
          |
          v
       Job runtime
          |
    +-----+------+---------+
    |            |         |
    v            v         v
metrics       logs      checkpoints
    \            |         /
     \           |        /
       Experiment backend
```

The scheduler and experiment system are both first-class.

**Job specification.** A submitted job should include more than: gpus=8 It needs: resource count, accelerator type, memory requirement, expected duration, distributed topology, priority, preemptibility, checkpoint capability, dataset locality, network requirements. Conceptually: $J= ( R, T, P, Q, D, C )$ where:

R: resources, T: estimated runtime, P: priority, Q: quota/project, D: data locality, C: checkpoint/preemption capability.

The scheduler can make much better decisions with these hints.

**Gang scheduling.** A distributed training job requiring: 1024 GPUs cannot usefully start with 900. All required ranks must launch together. That is gang scheduling. So scheduler reserves: N compatible workers before job starts. This creates fragmentation. You may have 1000 free GPUs globally but no contiguous topology suitable for a: 512 GPU job. That distinction matters.

**Topology-aware placement.** For TP-intensive jobs, placement matters enormously. Suppose a TP group of 8 spans two slow racks. Then every layer pays cross-rack communication. The scheduler should understand hardware hierarchy:

```text
region
  |
cluster
  |
superpod
  |
rack
  |
node
  |
accelerator
```

and logical hierarchy:

```text
DP
 |
PP
 |
TP
```

Then map: $`\mathrm{TP} \rightarrow \mathrm{highest}~\mathrm{bandwidth}`$ $`\mathrm{PP} \rightarrow \mathrm{next}~\mathrm{level}`$ $`\mathrm{DP} \rightarrow \mathrm{broader}~\mathrm{network}`$. We already used this for training design; here it becomes a scheduling-service requirement.

**Placement constraints.** A job may specify: $\mathrm{TP}=8, \mathrm{PP}=16, \mathrm{DP}=8$. Scheduler should place each TP group inside one high-bandwidth domain. Pipeline stages preferably nearby. DP groups can span racks. A topology-blind scheduler can make a correct training job 2× slower. Thus:

**scheduling is part of ML performance.**

**Fragmentation.** Suppose cluster has 4096 GPUs. There are 800 free, but spread as: 10 here, 20 there, 32 elsewhere. A: 512 GPU gang cannot start. This is resource fragmentation. High utilization can paradoxically delay large jobs. The scheduler needs mechanisms like: reservation, backfilling, defragmentation.

**Backfilling.** Suppose a 4096-GPU frontier job is waiting for 4h until enough resources free. Rather than leave current idle gaps unused, run short jobs that are expected to finish before reservation begins. This is backfilling. If job j has estimated duration: $T_j< T_{\mathrm{reservation}}$, it may safely use temporarily free resources. This can substantially increase utilization without delaying high-priority jobs.

**Runtime estimates are imperfect.** Researchers may say $T=2h$ and job runs: 12h. Backfilling breaks. So platform should learn runtime estimates from: historical job data, model size, dataset, resource count. Use prediction intervals rather than point estimate. For risky jobs: require preemptibility/checkpointing.

**Preemption.** A low-priority job can release accelerators when higher-priority work arrives. But only useful if job can recover. Preemptible jobs should: checkpoint periodically, receive warning, resume later. The scheduler can charge fewer quota credits for preemptible capacity. This gives researchers incentive to make jobs elastic/restartable.

**Preemption cost.** Preemption is not free. Cost: checkpoint I/O, lost work since last checkpoint, cache warming, compilation, model reload. Expected cost roughly:

```math
C_{\mathrm{preempt}} = C_{\mathrm{checkpoint}} + C_{\mathrm{restart}} + E[\mathrm{lost}~\mathrm{work}]
```

Do not preempt a 10K-GPU job casually to launch an 8-GPU notebook. Priority policy must account for disruption cost.

**Priority classes.** Potential hierarchy: P0: production/security emergency. P1: critical frontier run. P2: scheduled milestone experiments. P3: normal research. P4: opportunistic/preemptible. But raw priority can be abused. If everyone marks work “critical,” priority is meaningless. Use project-level governance and quotas.

**Quotas.** Each team/project has resource budget: $Q_i$ measured in: accelerator-hours, or normalized compute units. Example $`\mathrm{GPU}~\mathrm{hours} \times \mathrm{hardware}~\mathrm{weight}`$. Quota prevents one large team from monopolizing fleet. But rigid quota can waste capacity if team isn't using allocation. Use borrowable quotas.

**Elastic quota borrowing.** If team A owns: 20% share but only uses 10%, others can borrow idle capacity. When A needs it back: borrowed low-priority jobs can be preempted. This preserves fairness without wasting unused reservations.

**Dominant Resource Fairness intuition.** Jobs consume multiple resources: GPU, CPU, RAM, network, storage bandwidth. A user might consume few GPUs but huge CPU preprocessing. Fairness should consider dominant normalized resource share. For user u:

```math
\mathrm{share}_u = \max_r \frac{\mathrm{usage}_{u,r}} {\mathrm{capacity}_r}
```

Scheduler can approximately balance dominant shares. This is useful beyond GPU-only quotas.

**Research velocity versus fairness.** Strict fair sharing may be suboptimal. Suppose one project is close to a major milestone and can use 8K GPUs productively. Another has low-priority exploratory jobs. Strategic priority may justify temporary imbalance. So scheduler should support: baseline fairness plus: explicit organizational priority. Make exceptions visible rather than hidden.

**Interactive queue.** Interactive development should not wait behind large jobs. Reserve a small pool: 5-10% of fleet for short/interactive use. Could enforce: max job size, max duration. Example $N\le8,\quad T\le2h$. This protects time-to-first-result. Without it, researchers hoard allocations.

**Hoarding problem.** If researchers know queue waits are long, they may: request large long-lived jobs, keep notebooks alive, reserve idle GPUs. This worsens scarcity. Platform policy should discourage: idle accelerators, over-requesting, long inactive sessions. Idle detection and automatic reclamation help.

**Idle session reclamation.** Interactive notebook uses: 8 GPUs. No accelerator kernels for: 45min. System can: warn, checkpoint session, release resources. But avoid killing long CPU-only preprocessing accidentally. Use accelerator utilization and user activity jointly.

**Notebook-to-cluster workflow.** Researchers want: local prototype $\rightarrow$ 8-GPU experiment $\rightarrow$ 256-GPU scale-up without rewriting everything. Provide same execution abstraction. For example: run( config=..., resources=...) Platform packages: code, environment, data manifest. Scale changes should be mostly configuration. This improves research velocity substantially.

**Environment reproducibility.** Every run should capture: container image, Python deps, CUDA/XLA runtime, compiler flags, git commit, uncommitted patch. A notebook cell state is not reproducible. The platform should snapshot execution environment automatically.

**Immutable experiment identity.** Each run gets: experimentID. Record: config, code version, data version, hardware, parent run, artifacts. Then: “Which run produced checkpoint X?” has one answer. This is essential at research scale.

**Experiment DAG.** Many experiments derive from others. Example: pretrain checkpoint $\rightarrow$ SFT $\rightarrow$ RL $\rightarrow$ evaluation. Track lineage as DAG. If upstream artifact is invalidated, downstream results can be identified. This is stronger than flat experiment logging.

**Artifact registry.** Store: checkpoints, metrics, datasets, tokenizers, compiled binaries, evaluation reports. Use immutable content hashes. Avoid: model_final_v7_really_final.ckpt. Artifacts should be globally addressable.

**Checkpoint deduplication.** Frontier checkpoints are huge. Two checkpoints may share most shards. Content-addressed chunking/delta storage can reduce capacity. But complexity may not be worth it for every run. At minimum: retention tiers. Recent/high-value: hot. Older: compressed/cold. Intermediate failed checkpoints: expire.

**Storage capacity.** Suppose: 1000 researchers. Each creates: 10 checkpoints/day. Average: 100GB. Daily new storage: $1000\times10\times100\mathrm{GB} = 1\mathrm{PB}/\mathrm{day}$. Obviously, uncontrolled retention is impossible. Retention policy is mandatory.

**Retention policies.** Example: all runs retain metrics/logs indefinitely. checkpoints: latest few always retained. best checkpoint retained. intermediate checkpoints expire after: 30d unless pinned. Frontier runs get custom retention. The platform should surface projected storage cost to users.

**Data locality.** Suppose dataset is: 5PB in region A. Running job in region B may require enormous cross-region transfer. Scheduler should consider: DataLocalityCost. Potential score:

```math
\mathrm{PlacementScore} = \mathrm{ComputeFit} - \lambda \mathrm{NetworkTransferCost}
```

For giant datasets, moving compute to data is often cheaper.

**Local caches.** Hot datasets/tokenized shards cached on cluster-local SSD/object stores. Scheduler may prefer node/rack where cache exists. But locality-aware scheduling can increase fragmentation. Trade: data locality versus: compute packing. Need cost model.

**Dataset registry.** Researchers should refer to dataset://foo/v17 not arbitrary folder paths. Registry stores: schema, size, source, permissions, lineage. This improves reproducibility and access control.

**Data-access isolation.** Not every researcher can access every dataset. Scheduler must ensure jobs run only where data-access policy permits. IAM/ACLs should be enforced by storage/data layer. Do not rely on job code respecting boundaries. Multi-tenant research infrastructure still needs security.

**Secret management.** Jobs may need: API keys, service credentials. Use secret manager/injected short-lived credentials. Never bake secrets into: container, config, notebook. Logs should redact them. This is ordinary platform security but critical at scale.

**Multi-tenant isolation.** One researcher can submit buggy/malicious code. Need isolation: containers/VMs, cgroups, network policy, filesystem boundaries. A job should not: read another team's checkpoints, attach debugger to other process, consume all host memory. Research environments still require strong tenancy boundaries.

**Accelerator health service.** Maintain node/device health history: ECC errors, Xid, NVLink failures, temperature, network errors, flaky memory. Scheduler should avoid known-bad hardware. Repeatedly assigning flaky GPU to long jobs wastes enormous compute. Bad-node quarantine is a platform primitive.

**Health scoring.** For device/node h:

```math
\mathrm{Risk}(h) = f( \mathrm{recentFailures}, \mathrm{ECC}, \mathrm{network}, \mathrm{thermal}, \mathrm{age} )
```

Long high-priority jobs require low-risk nodes. Short opportunistic experiments can tolerate more uncertain hardware. Placement can be reliability-aware.

**Pre-flight validation.** Before a 10K-GPU run: run: network microbench, all-reduce test, memory test, kernel sanity. A few minutes of validation can save days of failed frontier training. At very large scale, pre-flight is mandatory.

**Cluster acceptance test.** When new rack added: validate: bandwidth, latency, collectives, storage throughput, thermal behavior. Do not let first research job become hardware validation. Infrastructure commissioning protects researchers.

**Distributed launch service.** User should not manually manage: hostnames, rank IDs, rendezvous. Platform generates: world size, rank mapping, topology metadata. For PyTorch: launches torchrun-compatible workers. For JAX/XLA: mesh/process configuration. Researcher specifies desired strategy, not machine-level plumbing.

**Scheduler versus framework responsibilities.** Scheduler: resource placement. Framework/runtime: collectives, sharding, training execution. But scheduler should expose topology to runtime. If runtime thinks devices are symmetric while network isn't: performance suffers. Need clean interface between physical placement and logical mesh.

**Compilation cache.** Large models can spend minutes/hours compiling. Cache compiled artifacts keyed by: model graph, shapes, hardware, compiler version. Repeated experiments reuse. This can drastically reduce iteration time. Research velocity often depends on these “non-training” overheads.

**Shape explosion.** Dynamic sequence lengths can produce many compilation variants. Bucket shapes. Compile: 2K, 4K, 8K, 16K. Avoid compiling every exact length. This trades padding for compile cache efficiency. The platform may manage this automatically.

**Container image startup.** Pulling: 20GB container onto thousands of nodes can take significant time. Use: node-local image cache, layer dedup, prewarming. For frontier job, launch latency can be tens of minutes otherwise. Job startup is part of TTFB for researchers.

**Scheduler startup phases.** Job states: QUEUED RESERVED STAGING STARTING RUNNING CHECKPOINTING COMPLETED. Expose stage timings. If users only see: “pending 25 minutes,” they cannot know whether queue or data staging is slow. Observability improves trust and debugging.

**Job failure taxonomy.** Categorize: user code, OOM, NaN, hardware, network, storage, scheduler, dependency, preemption. Automatically classify where possible. Researchers should not inspect 5000 logs just to learn one node had ECC failure.

**Earliest error extraction.** Distributed failure often produces: 10K secondary errors. Platform should identify: first failing rank, first exception, hardware mapping. Example summary: rank 237 on node X had CUDA Xid 79, followed by NCCL timeout across DP group 12. This can save hours of investigation.

**Automatic retry policy.** Retry automatically for: preemption, known transient hardware/network errors. Do not endlessly retry: deterministic OOM, syntax error, NaN at same batch. Retry budget should depend on failure class. Otherwise broken job burns quota repeatedly.

**Failure-aware rescheduling.** If node caused two failures: quarantine. Restart on different topology. If same batch fails across hardware: likely data/model issue. The platform can assist localization by preserving: batch IDs, rank mappings. The previous training-debugging work becomes platform functionality.

**Checkpoint-aware scheduling.** Long job declares: checkpoint interval: 30min. Scheduler knows preempting it just before next checkpoint is expensive. Could wait until checkpoint boundary. Coordination between scheduler and training runtime reduces lost work. This is a sophisticated but valuable feature.

**Graceful preemption protocol.** Scheduler sends: SIGTERM/preemption notice with deadline: $T_{\mathrm{grace}}$. Runtime: finishes current step if possible, saves checkpoint, flushes logs, exits. Then resources reallocated. Hard kill only if deadline exceeded.

**Frontier job reservations.** A: 16K-GPU run may require days of fleet planning. Use reservation object: start window, resource count, topology, duration. Scheduler can shape preceding jobs to drain appropriate resources. Without reservation, contiguous capacity may never appear.

**Reservation planning.** If frontier run starts tomorrow: stop launching non-preemptible 7-day jobs on required nodes today. Use horizon-aware scheduling. This is similar to airline/gang scheduling. Large-job planning must be proactive.

**Researchers need estimates before launch.** Job submission should show: expected queue time, estimated runtime, estimated cost. For example: 512 H100s × 6h ≈ 3072 GPU-hours. This helps users decide whether experiment is worth it. Compute visibility improves research discipline.

**Cost attribution.** Track compute by: user, project, experiment, dataset, model family. Not for punishment only. Useful for: planning, ROI, finding inefficient workloads. A 5% throughput optimization on a giant project may save millions.

**Chargeback/showback.** Even if teams do not literally pay, show: normalized compute consumption. Example 100K accelerator hours/month. This creates accountability. But avoid incentives that discourage necessary experimentation. Research productivity still comes first.

**Normalized compute unit.** H100 hour and TPU-v5e hour are not equivalent. Define internal compute credits based on: cost, capacity, or effective FLOPs. But exact normalization is difficult because workload-dependent. Could show both: raw hardware hours and: financial cost. Avoid false precision.

**Heterogeneous hardware scheduling.** Fleet may contain: A100, H100, B200, TPUs. Some jobs need specific architecture. Others flexible. Scheduler can choose cheapest/fastest. But reproducibility may require hardware pinning for performance comparisons. Job spec should distinguish: hard requirement from: preference.

**Performance portability.** Platform should expose: same training code across hardware when possible. But compiler/kernel behavior differs. For serious scaling studies, log hardware and runtime. A speedup from hardware change should not be mistaken for algorithmic improvement.

**Autoscaling cloud capacity.** If on-prem fleet full, burst to cloud. But constraints: data transfer, cost, network topology, security. Small jobs are easier to burst. Frontier tightly coupled jobs may require preconfigured high-bandwidth clusters. Cloud elasticity is not uniformly useful.

**Spot/preemptible capacity.** Good for: hyperparameter sweeps, data preprocessing, short experiments, checkpointable jobs. Bad for: fragile synchronous runs. Scheduler can automatically place eligible workloads. Expected savings should exceed preemption/restart cost.

**Hyperparameter sweeps.** A researcher launches: 1000 small jobs. Naïvely this can starve others. Sweep controller should request budget: B. Scheduler runs a bounded number concurrently. Use early stopping. Do not let blind grid search consume fleet.

**Successive halving / Hyperband intuition.** Start many configurations cheaply. Stop poor ones. Allocate more resources to promising runs. This maximizes information per compute. Research platform can offer this as first-class service. Again, objective is research velocity.

**Early termination.** If validation clearly worse than baseline: terminate. But noisy metrics can cause premature pruning. Use confidence/learning-curve models. User can specify: minimum steps before pruning. The platform can save enormous compute through intelligent stopping.

**Population-based training.** Some research workflows dynamically mutate hyperparameters. Requires: checkpoint cloning, metric monitoring, resource reassignment. Platform can support experiment-controller jobs separate from workers. This is more complex than static sweep but useful in RL.

**Experiment controller abstraction.** Controller: launches child runs, observes metrics, stops/clones/mutates. Worker jobs remain simple. This cleanly separates search algorithm from cluster scheduler.

**Logging scalability.** Thousands of jobs × thousands of workers. If each rank logs every step centrally: logging service collapses. Use: local aggregation, rank sampling, hierarchical metrics. Typically: rank 0 logs high-level metrics. Per-rank detailed metrics sampled or on anomaly.

**Metrics cardinality.** Labels like: rankID, layer, host, experiment can explode cardinality. Design observability storage carefully. High-cardinality traces may be retained only temporarily. Aggregate for long-term dashboards.

**Triggered diagnostics.** Do not collect expensive traces constantly. When: step time jumps, NCCL timeout, NaN, enable detailed tracing for next N steps. This reduces overhead while preserving forensic data. Triggered diagnostics are excellent for research platforms.

**Per-rank profiling.** For scaling run, collect: compute time, collective time, input wait, memory, clock frequency. Then compare distribution. One straggler rank stands out. Global average can hide it. Platform should automate straggler detection.

**Straggler detection.** For step t: $T_i(t)$ per rank. Compute:

```math
z_i= \frac{ T_i-\text{median}(T) }{ \mathrm{MAD}(T) }
```

Ranks with large positive z are suspicious. Map them to hardware. This can identify flaky node before timeout.

**Research debugging portal.** For failed run, show: first error, affected hardware, last good checkpoint, last batch/shard, resource graphs, link to reproducible launch. Researchers should not have to manually correlate six systems. Good UX matters.

**Provenance for debugging.** If run fails at step: 18342, you should retrieve: code version, dataset shard, model config, optimizer state, hardware map. Then clone run from last checkpoint with: extra diagnostics. This turns incident debugging into a first-class workflow.

**Reproduction button.** Conceptually: “Re-run exact failing batch on 8 GPUs with debug mode.” The system automatically reconstructs: environment, data, checkpoint. This can save days. This is the kind of platform feature that directly increases research productivity.

**Data-debugging sandbox.** Do not re-launch 10K-GPU run to inspect corrupt sample. Provide smaller environment where exact batch can be loaded. Same code/data version. This is another research-velocity optimization.

**Queue fairness metrics.** Track: median wait, p95 wait by: team, job size, priority. A cluster can look globally healthy while one team is systematically starved. Fairness must be measurable.

**Slowdown metric.** For job j:

```math
\mathrm{Slowdown}_j = \frac{ \mathrm{QueueTime}_j+\mathrm{Runtime}_j }{ \mathrm{Runtime}_j }
```

A 1-minute job waiting 1 hour: $61\times$ slowdown. A 7-day job waiting 1 hour: almost negligible. Scheduling should often care about slowdown, not raw wait. This strongly motivates protecting short jobs.

**Shortest-job-first caveat.** Shortest-job-first minimizes average wait. But long jobs can starve. Use aging: priority increases with wait time. Or reserve capacity for large jobs. Scheduling is multi-objective.

**Fair-share scheduling.** A team's effective priority decreases when it has consumed above its fair allocation recently. This smooths usage over time. Example:

```math
\mathrm{Priority} = \mathrm{BasePriority} - \lambda \mathrm{UsageDebt}
```

But strategic jobs can override. Again, explicit policy beats ad hoc negotiations.

**Queue aging.** If job waits too long: priority rises. Prevents starvation. Especially important for medium jobs that are too large for interactive pool but too small to receive frontier reservation.

**Large-job starvation.** A 2K-GPU job may never find contiguous space because small jobs continuously fill holes. Solution: reservation/backfill. At some point scheduler intentionally allows GPUs to idle/clear so large gang can start. Counterintuitive: temporarily lower utilization to improve global throughput/fairness.

**This is why 100% utilization is not the goal.** If every device is occupied by 1-GPU jobs: utilization: 100%. But a critical 8K run cannot start for weeks. The fleet is fully utilized but poorly scheduled. The correct objective includes: job value, wait, fragmentation.

**Scheduling objective.** Conceptually:

```math
\max \left[ \alpha U -\beta W -\gamma F +\delta V \right]
```

where:

U: utilization, W: wait/slowdown, F: fragmentation, V: research value/priority.

No single scalar is perfect. But thinking in these terms prevents utilization tunnel vision.

**Research value is hard to quantify.** Do not ask a model to decide whether a scientific idea is important. Use organizational project priorities. Scheduler implements resource policy. Scientific judgment remains with people. This boundary matters.

**Multi-cluster scheduling.** If there are: cluster A, B, C, global scheduler decides placement. Then local scheduler handles nodes. Hierarchical scheduling improves scalability. Global planner considers: capacity, data locality, accelerator type, queue pressure. Local scheduler handles detailed topology.

**Why hierarchical?** A central scheduler tracking every GPU across: 100K devices can become bottleneck. Hierarchy reduces state. But global large-job placement still needs coarse topology visibility. Design: global resource manager $\rightarrow$ cluster allocators.

**Scheduler high availability.** Scheduler failure should not kill running jobs. Separate control plane from data plane. Running jobs continue. Submission/rescheduling may pause. Persist scheduler state in replicated store. This is standard but important.

**Job runtime isolation from scheduler.** Training workers should not depend on constant scheduler RPC. Once launched: they communicate directly. Scheduler monitors heartbeats. Control-plane outage should not interrupt 2-month frontier run.

**Heartbeats.** Node/job agents report: alive, resource use, health. But 100K workers heartbeat every second: 100K QPS. Aggregate hierarchically. Avoid scheduler overload.

**Orphan handling.** If scheduler loses worker heartbeat: do not immediately kill. Could be transient control-plane network issue. Use leases/timeouts. Distinguish: worker dead from: control-plane partition. False eviction of huge job is expensive.

**Network-aware capacity reservation.** Frontier jobs need not only GPUs but bandwidth. If two massive all-reduce jobs share same oversubscribed fabric: both slow. Scheduler should consider network contention. Resource model includes: fabric capacity. This is often ignored in simpler schedulers.

**Storage bandwidth scheduling.** Similarly, dozens of checkpoint-heavy jobs can saturate object store. Stagger checkpoint schedules. Or enforce bandwidth budgets. Training throughput depends on shared I/O resources. Compute scheduler alone is insufficient.

**Coordinated checkpoint storms.** If 1000 jobs checkpoint exactly every hour at: 00 minutes, storage spikes. Add jitter. For frontier jobs, reserve bandwidth. A platform can centrally coordinate checkpoint windows. This is a realistic large-cluster issue.

**Data-loading congestion.** Many jobs read same dataset. Cache helps. But if new dataset launched simultaneously: shared storage may overload. Scheduler can throttle job starts or pre-stage data. Launch orchestration should consider data plane capacity.

**Pre-staging.** Before large reservation begins: warm: container images, dataset shards, model initialization, compiled binaries. Then at start time accelerators transition to productive compute quickly. For expensive accelerator fleets, 20 minutes of startup is significant.

**GPU-hour cost of startup.** For 10,000 GPUs. 20 minutes wasted: $10,000\times\frac{1}{3} = 3333$ GPU-hours. A single launch optimization can save huge compute. This is why “small” platform latency matters at scale.

**Quota-aware experiment UI.** Before launch: Estimated queue: 12 min Estimated compute: 6,144 H100-hours Project quota remaining: 18,000 hours Preemptible option saves 35% This helps users choose efficient configuration. Product design can improve fleet economics.

**Automatic right-sizing.** Many users request: 80GB GPU for workload using: 20GB. Platform can recommend cheaper hardware. Or CPU count/memory. Collect historical usage. Suggest: This job used 22GB; 40GB GPU may suffice. Right-sizing improves capacity without forcing manual optimization.

**Automatic distributed-scale recommendation.** If scaling efficiency from: 64→128 GPUs is only: 40%, platform can warn. Maybe: Estimated time-to-result improves only 1.2× at 2× compute. This encourages efficient experiment design. Research platform can surface scaling economics.

**Scaling efficiency.** $E_N = \frac{ T_1 }{ N T_N }$. Or relative to baseline $N_0$:

```math
E = \frac{ \mathrm{Throughput}_N/\mathrm{Throughput}_{N_0} }{ N/N_0 }
```

Expose automatically. Researchers should see when distributed scaling is poor.

**Scheduler can use malleable jobs.** Some workloads can run on: 64–128 GPUs. If scheduler can resize dynamically: fill capacity better. But training frameworks need support for: resharding, batch adjustments. Malleability is powerful but complex. Most large-model training remains relatively rigid.

**Elastic data-parallel jobs.** For simpler workloads, DP degree can change. Global batch/lr may need adaptation. If framework supports elastic workers, scheduler gains flexibility. For tightly partitioned TP/PP jobs, elasticity is much harder. Know where elasticity is practical.

**Experiment confidentiality.** Different teams may work on unreleased models. Metadata itself can be sensitive. Access to: job names, model sizes, metrics should be project-scoped. Observability dashboards need ACLs too. Security extends beyond raw data.

**Auditability.** Track: who launched, what code, what data, what hardware, what artifacts. Useful for: security, reproducibility, cost attribution. A shared research platform needs robust audit trail.

**Deleting data/artifacts.** If dataset removed for policy/legal reasons: registry should identify dependent experiments/artifacts. Lineage enables impact analysis. Potentially retraining may be required depending policy. Without lineage, impossible to know what depended on the data.

**Research platform API should be stable.** Researchers should not rewrite workflows every quarter. Expose stable concepts: Run, Artifact, Dataset, ResourceSpec. Backend scheduler/runtime can evolve. A stable interface compounds productivity.

**Avoid forcing researchers to understand infrastructure internals.** Good platform: simple defaults. Power users can override. For example: default placement chooses good topology. Expert can specify: $\mathrm{TP}=8,\mathrm{PP}=16$. Abstraction should be layered.

**Safe defaults.** Default: checkpointing enabled, metrics enabled, version capture enabled, data manifest immutable. Researchers should have to opt out of safety/reproducibility, not opt in. This makes good practices universal.

**But avoid hidden magic.** If scheduler silently changes: batch size, parallelism, dataset order, research results can become hard to interpret. Automatic optimization must be logged. The platform can optimize execution without changing semantics unless explicitly allowed. This distinction is crucial.

**Semantic versus execution optimization.** Safe to change: node placement, container cache, collective implementation. Potentially research-changing: batch size, precision, data ordering. The platform must separate these. Researchers must know when semantics change.

**Experiment comparison.** Dashboard should compare runs: config diff, metrics, compute, throughput. Example: Run A vs Run B

————- LR: 2e-4 -> 1e-4 Batch: same Model: same Dataset: same Throughput: +8% Val loss: -0.03 Compute: +2% This reduces manual bookkeeping.

**Reproducibility score.** The platform can flag runs missing: dataset version, code commit, container hash. Maybe:

```math
\mathrm{Reproducibility}=\mathrm{complete}/\mathrm{incomplete}
```

Do not block every exploratory notebook, but require complete provenance before promoting checkpoint.

**Promotion workflow.** Experiment artifact can move: experimental $\rightarrow$ validated $\rightarrow$ candidate $\rightarrow$ release. Each stage requires more provenance/evaluation. This links research platform to model registry/release system.

**Frontier-job isolation.** A 10K-GPU run may merit: dedicated network slice, dedicated checkpoint bandwidth, frozen software stack. Reason: small external disturbances cost huge accelerator-hours. Large runs deserve stronger stability guarantees than ordinary experiments.

**Software upgrade policy.** Do not upgrade CUDA/runtime under a running multi-week job. Use immutable node images per job. New jobs gradually migrate. Canary infrastructure changes on small workloads first. Research platform itself needs safe rollout.

**Canary cluster.** Maintain small cluster on: new driver, runtime, scheduler agent. Run representative workloads. Only then fleet rollout. Infrastructure regression at 50K GPUs is catastrophic.

**Performance regression testing.** Before runtime upgrade: benchmark: all-reduce, attention, GEMM, data loading, checkpointing. A driver upgrade can silently reduce MFU. Treat infrastructure like production software.

**Capacity planning.** Given demand forecasts: interactive hours, medium-job queue, frontier reservations, maintenance. Plan fleet. Queue statistics reveal shortages. If p95 wait for 256-GPU jobs trends upward: capacity or policy problem. Scheduler cannot manufacture compute.

**Queueing theory intuition.** If arrival rate: $\lambda$ approaches service capacity: $\mu$, queue delay rises sharply. Running fleet at 100% long-term utilization leaves no headroom. For bursty interactive research, target utilization may need to be below 100%. This is another reason maximum utilization is not optimal.

**Headroom.** Maybe keep: 5-15% available depending workload. This reduces interactive wait and failure recovery time. Unused capacity can run preemptible background jobs. So physical utilization can remain high while logical headroom exists. Preemptible work acts as filler.

**Filler workloads.** Examples: data preprocessing, evaluation, low-priority sweeps, offline embedding generation. When high-priority demand arrives: preempt filler. This allows high utilization and responsiveness simultaneously. Excellent fleet-management pattern.

**Failure recovery reserve.** If 10K-GPU job loses 100 nodes and cluster has zero spare capacity: restart may wait hours. Keep spare pool or preempt filler immediately. Headroom improves MTTR. Capacity planning should include failure replacement.

**Disaster recovery.** If entire cluster unavailable: can critical job move? For 10K-GPU run, maybe not instantly. At minimum: checkpoints stored in independent durable region. Control plane replicated. Recovery plan should match job importance. Cross-region warm standby for every job may be too expensive.

**Strong 5-minute answer.** A concise strong response would be: “I would optimize this platform for research velocity, not raw accelerator utilization. I would separate interactive, small-batch experimentation, medium distributed jobs, and frontier gang-scheduled runs because their latency and topology requirements differ. Small interactive work gets protected low-latency capacity, while large jobs use reservations and topology-aware gang scheduling.” Then: “The scheduler understands both logical model parallelism and physical network topology. TP groups stay in the highest-bandwidth domain, PP nearby, and DP can span wider fabric. It uses backfilling to fill reservation gaps, fair-share and borrowable quotas for teams, and preemptible filler workloads to preserve both responsiveness and high utilization.” Then: “Every run is an immutable experiment object containing code/container, data manifest, configuration, hardware, lineage and artifacts. Checkpointing, metrics and failure classification are integrated. A failed distributed run should automatically identify the first failing rank and hardware, preserve the exact batch, and allow a one-click small-scale replay rather than forcing researchers to inspect thousands of logs.” Finally: “For fleet efficiency I would treat GPUs, network, storage bandwidth and data locality as schedulable resources. Large reservations are pre-staged with images/data, bad hardware is quarantined, shared checkpoint storms are coordinated, and queueing metrics such as slowdown and p95 wait are tracked by job class. A platform at 95% utilization but with multi-day iteration latency is a failure; the target is minimum time from research idea to reliable result.” That is a strong DeepMind-style answer.

**What separates a senior answer.** A medium answer says: “Use Kubernetes or Slurm, quotas and job priorities.” A senior answer recognizes that gang scheduling creates fragmentation; backfilling requires runtime estimation; topology placement directly changes ML throughput; short-job slowdown matters more than raw wait; large-job reservation sometimes intentionally lowers instantaneous utilization; preemptible filler workloads provide logical headroom; network and checkpoint bandwidth are schedulable shared resources; experiment lineage and exact failure replay are as important as cluster scheduling; and the real platform objective is research throughput, not a single utilization metric.

### Expert check: Mock 4 (research-compute platform)

**Fairness over several resources.** The mock's quotas and priorities are per resource. Jobs need GPUs, CPUs, memory and network in different proportions, so fairness needs a definition. Dominant resource fairness equalizes each user's largest share of any resource (Chapter 99, "Fair sharing of several resources"). In the laboratory, a GPU-heavy training user (8 GPUs and 32 CPU cores per task) and a CPU-heavy simulation user (1 GPU and 96 cores) on 1,024 GPUs and 16,384 cores end with dominant shares of 0.81 and 0.80. The cluster runs at 95% of its GPUs and 100% of its cores. Neither user would prefer the other's allocation, and neither can gain by misreporting demands. Gang jobs also need room to be made: Chapter 99 ("The cost of making room for a large job") shows how much capacity a scheduler idles while it drains nodes for a large job, which sets the case for reservations and backfill.

**Rubric: what fails the bar.** A candidate fails who schedules first-in-first-out, ignores topology for tensor-parallel jobs, lets jobs without checkpoints be preempted, or measures the platform by utilization alone. A candidate passes who defines fairness over several resources, prices preemption and draining, and reports goodput and time to result per researcher.

## Mock 5: Design a Frontier-Model Evaluation Platform for Thousands of Checkpoints

> **Interview prompt.** Design a frontier-model evaluation platform capable of continuously evaluating thousands of checkpoints across reasoning, multimodal tasks, agents, robotics, safety, and scientific benchmarks.

> **What this mock combines.** This mock focuses on the evaluation infrastructure itself: task registries, environment reproducibility, adaptive sampling, expensive human/robot evaluations, contamination control, distributed evaluator execution, statistical comparison, hidden suites, evaluator versioning, and how to make evaluation fast enough to guide active research rather than merely certify final releases.

Assume the interviewer asks: “Design an evaluation platform that continuously evaluates thousands of frontier-model checkpoints across reasoning, coding, multimodal understanding, agents, robotics, safety, and scientific tasks. Evaluation must be fast enough to guide research, statistically reliable, reproducible, resistant to benchmark contamination, and scalable to expensive interactive environments.” This is not simply:

**run a benchmark script after training**

At frontier scale, evaluation is its own distributed system. The core loop is:

**Checkpoint → Evaluation Plan → Distributed Execution → Verification/Judging → Statistical Aggregation → Research Decision**

The platform must optimize:

**information gained per unit of evaluation compute and wall-clock time**

not merely number of benchmarks run.

**Start from evaluation classes.** I would begin: “I would separate cheap deterministic evaluations, expensive model-judged or human evaluations, interactive agent environments, and physical or simulated robotics evaluations because their cost, reproducibility, parallelism, and statistical properties are fundamentally different.” A useful taxonomy:

**A. Deterministic**

Math exact match, unit tests, structured QA.

**B. Model/Judge-based**

Open-ended reasoning, preference, style.

**C. Interactive environments**

Coding agents, browser agents, games.

**D. Multimodal**

Image/video/audio reasoning.

**E. Physical/simulated embodied**

Robotics.

**F. Human evaluation**

Expert review, preference, scientific correctness. Each needs different execution infrastructure.

**High-level architecture.**

```text
                    Checkpoint Registry
                           |
                           v
                   Evaluation Planner
                           |
          +----------------+----------------+
          |                |                |
          v                v                v
     cheap evals      system/agent      expensive evals
      CPU/GPU            workers        human/robot/etc.
          |                |                |
          +----------------+----------------+
                           |
                           v
                  Result/Artifact Store
                           |
                           v
                 Statistical Aggregator
                           |
                           v
                 Comparison / Dashboard
                           |
                           v
                 Research / Release Gate
```

The planner decides:

which evals, which examples, how many samples, which model configs, which hardware. This is where most of the intelligence lives.

**The evaluation registry.** Every evaluation should be a versioned object:

```math
E= ( \mathrm{dataset}, \mathrm{prompt}, \mathrm{environment}, \mathrm{scorer}, \mathrm{sampling}~\mathrm{policy}, \mathrm{metric} )
```

Version each component. For example $E_{\mathrm{math},v12}$. If prompt changes, that is a new evaluation version. If grader changes, new version. If test harness changes, new version. Otherwise longitudinal comparison becomes unreliable.

**Model manifest.** Checkpoint evaluation must use an immutable manifest:

```math
M= ( \mathrm{weights}, \mathrm{tokenizer}, \mathrm{runtime}, \mathrm{quantization}, \mathrm{prompt}~\mathrm{template}, \mathrm{tool}~\mathrm{schema} )
```

Evaluating “the same checkpoint” under different tokenizer or runtime configurations may produce different behavior. The platform should never reduce model identity to a single checkpoint path.

**Evaluation DAG.** Many evals depend on common generated outputs. For a prompt x: generate once: $y=M(x)$. Then multiple scorers can inspect: correctness, style, grounding, safety. Avoid regenerating for every judge. Conceptually:

```text
          model generation
               |
       +-------+-------+
       |       |       |
       v       v       v
 correctness  safety  style
```

This saves enormous inference cost.

**Deterministic scorers first.** If exact verification exists, prefer it. For code: unit tests. For math: symbolic/numeric verification. For structured tool tasks: environment state. For games: score. Avoid using LLM judge where deterministic ground truth exists. Principle:

**Use the strongest available verifier.**

**Evaluation tiers.** To evaluate thousands of checkpoints economically, use tiers. Tier 0: sanity checks. Tier 1: cheap sentinel suite. Tier 2: broad automated suite. Tier 3: system/agent evals. Tier 4: human/robot/red-team. Only promising checkpoints progress. This reduces wasted compute.

**Tier 0 sanity checks.** Examples: model loads, no NaNs, tokenizer compatible, basic generation, critical tool syntax, known tiny reasoning cases. Runtime: minutes. If checkpoint fails here: do not launch millions of evaluation tokens.

**Tier 1 sentinel suite.** Small but representative: core reasoning, coding, multimodal, safety, long-context. Maybe: hundreds rather than tens of thousands of examples. Goal: rapid detection of obvious regressions. Latency target might be <30 minutes for research feedback.

**Tier 2 full automated suite.** Thousands/millions of examples. Runs only for checkpoints that survive sentinel. This includes: capability, robustness, subpopulation slices. Potential runtime: hours. This becomes the main research comparison layer.

**Tier 3 interactive systems.** Agent tasks: coding repositories, browser sites, games, tool environments. These are expensive and variable. Evaluation metric must reflect environment outcome rather than answer text. Examples: $\mathrm{Pass}@1$, $\mathrm{Success}@\mathrm{Budget}$, CostPerSuccess. 

**Tier 4 human and robotics.** Human preference/expert review. Physical robot evaluation. These are scarce resources. The evaluation planner should allocate them only when automated evidence suggests decision relevance. This is an active measurement problem.

**Research evaluation differs from release evaluation.** Research evaluation asks: “Did this experiment teach us something?” Release evaluation asks: “Is this model safe/good enough to ship?” Research loop values speed. Release loop values confidence. So maintain: $E_{\mathrm{research}}$ and $E_{\mathrm{release}}$ as related but distinct suites. Researchers should not constantly query hidden release sets.

**Prevent holdout overfitting.** If the same metric is shown after every checkpoint: researchers eventually optimize toward it. This is human-in-the-loop overfitting. Use: visible dev suites, protected hidden suites, periodically refreshed suites. A benchmark can be overfit even if it never enters gradient computation.

**Dataset partitions.** For each important capability: $D_{\mathrm{train}-\mathrm{visible}}$, $D_{\mathrm{dev}}$, $D_{\mathrm{hidden}}$. The hidden partition should have restricted access. If examples leak into training or researcher workflows: retire them from hidden status.

**Fresh evaluation generation.** For dynamic domains: coding, science, current knowledge, agents, continually generate new tasks. This reduces memorization and keeps difficulty aligned with frontier. Fresh tasks can be: human-authored, programmatically generated, adversarially generated. But they need validation.

**Benchmark contamination.** Need detect overlap between training data and evaluation. For text: exact/n-gram/semantic. Images: perceptual embeddings. Video: clip similarity. Code: repository/commit similarity. The platform should store contamination risk per example.

**Contamination confidence.** Not every semantic similarity is proof. Assign: $c_i=P(\mathrm{contaminated}\mid \mathrm{evidence})$. Could exclude high-confidence examples. Analyze score with and without questionable items. This is better than treating contamination as binary when evidence is uncertain.

**Temporal holdouts.** For dynamic tasks, create examples after training cutoff. For code: new commits. For science: newly authored problems. For browser: new site states. Temporal novelty strengthens capability evidence.

**Evaluation difficulty should evolve.** If model scores: 99.7% on a benchmark, it no longer differentiates checkpoints. Keep it for regression if needed. But add harder tasks around current capability frontier. Evaluation should remain informative.

**Adaptive item selection.** Instead of running all 100K examples every checkpoint: run items with highest expected discrimination. If candidates differ mostly on hard tasks, allocate more there. This reduces cost. Use full suite periodically to avoid selection bias.

**Item-response style reasoning.** Suppose item difficulty $b_i$. Model ability $\theta$. Items far below ability: almost always correct. Far above: almost always wrong. Most informative items satisfy approximately $b_i\approx\theta$. The planner can exploit this.

**Sequential evaluation.** Start with $n=500$. If difference clearly large: stop. If candidates close: sample more. This is sequential testing. It reduces evaluation cost without sacrificing statistical confidence. Need predefined stopping rules to avoid p-hacking.

**Paired evaluation.** Compare two models on same prompts. Define: $`d_i = \mathrm{score}_i(M_A)-\mathrm{score}_i(M_B)`$. Estimate $\bar d$. Paired design removes item-difficulty variance. This is especially important for expensive evals.

**Bootstrap confidence intervals.** For complex metrics: resample tasks. Compute $\Delta^{(b)}$. Report: $`\mathrm{CI}_{95\%}`$. For correlated tasks, resample at correct grouping level: repository, user, episode family. Do not treat each token/step as independent.

**Sample size planning.** Suppose we care about detecting: $`\delta=2\%`$ difference in success. Use power calculation before running evaluation. If the suite is too small to detect meaningful difference: do not overinterpret noise. Evaluation compute should be tied to decision resolution.

**Minimum detectable effect.** For each metric define: MDE. Example: coding success: 2%. Safety violation: perhaps much lower or hard zero for certain failures. This determines sample sizes. Not every metric deserves same precision.

**Rare catastrophic failures.** For security/safety properties with near-zero acceptable rate, standard random sampling may be inefficient. Use: targeted adversarial testing, formal/deterministic controls, stress suites. You cannot establish: $10^{-9}$ failure probability from a few thousand random samples. System design must recognize this limitation.

**Multi-run stochasticity.** For stochastic model/agent: same task may succeed sometimes. Measure: $\mathrm{pass}@1, \mathrm{pass}@k$. For agents, also: variance in steps, cost, trajectory quality. One rollout is insufficient for unstable policies.

**Seeds.** For deterministic capability tests: fixed seed may aid reproducibility. For stochastic behavior: run multiple seeds. Store seed. You need distinguish: checkpoint difference from: sampling variance.

**Generation cache.** Key: H( modelManifest, evalPrompt, decodingConfig, seed ). Cache output. Then new scorers can reuse. But if prompt or decoding changes: cache miss intentionally. This reduces enormous recomputation.

**Avoid cross-contaminating hidden evals through caches.** Hidden prompts/output artifacts require stricter ACLs. Researchers should see aggregate results, not necessarily raw hidden examples. Otherwise hidden suite slowly becomes visible. The result store needs access control by evaluation class.

**Evaluation workers.** Worker pools by workload: CPU verifier workers. GPU inference. GPU judge. Browser sandbox. Code sandbox. Simulator. Robot lab. Human queue. The scheduler should understand resource type. Evaluation is heterogeneous compute scheduling.

**Model-serving strategy for eval.** Evaluating thousands of checkpoints by individually loading every model repeatedly wastes time. Maintain checkpoint serving pool. Batch evaluations by model. Load once. Run many tasks. Then evict. Checkpoint scheduling is analogous to cache scheduling.

**Model load cost.** Suppose 200GB checkpoint. Load: 1-5min. If each eval shard reloads it: terrible. Instead: warm server processes many evaluation requests. The planner should amortize model load.

**Parallelism across checkpoints versus tasks.** Two axes: checkpoint and evalTask. If GPU capacity limited: better to load few checkpoints and run many tasks per load. If time-critical comparison between 5 models: serve all 5 concurrently. Scheduler optimizes wall-clock/cost.

**Weight-sharing/delta checkpoints.** During training, checkpoints may differ incrementally. If architecture permits delta encoding: evaluation loading can be faster. But complexity high. At minimum use efficient checkpoint sharding and local caches.

**Local checkpoint cache.** Evaluation cluster caches recently used model shards. Research often evaluates adjacent checkpoints: step100k, 101k, 102k. Reuse base files where possible. Storage locality reduces startup latency.

**Multi-precision evaluation.** Some quick evals can use: quantized model. But quality may differ. Use exact serving/training precision for definitive comparisons. If approximate mode used: mark explicitly. Never compare one checkpoint BF16 to another INT4 accidentally.

**Evaluation runtime isolation.** Generated code or agent actions must run in sandbox. Do not execute model-generated code on control-plane hosts. Browser tasks isolated. Robotics controllers separated from unrestricted network. Evaluation can be adversarial.

**Code evaluation.** Task object includes: repo snapshot, test suite, time/resource limits. Metric: tests passed, task completion, patch correctness. Need deterministic environment. Pin: compiler, dependencies, OS image. Otherwise evaluation noise increases.

**Repository task families.** Multiple tasks from same repo are correlated. If one model memorizes codebase structure, results cluster. Statistics should aggregate appropriately. Do not report narrow confidence from thousands of near-duplicate tasks.

**Browser evaluation.** Public web is unstable. For reproducibility: controlled websites or captured environments. Task metric: final state. Examples: form submitted, correct item purchased in mock site, settings changed. Textual answer is secondary.

**Browser environment snapshots.** Version: site content, backend state, user account. Restore before each task. Otherwise one run modifies environment for next. Isolation prevents interference.

**Game evaluation.** Simulator provides: state transition, score. Need fixed version. For stochastic games: multiple seeds. Measure: mean, variance, tail performance. Agents can exploit simulator bugs, so maintain hidden adversarial maps/states.

**Scientific evaluation.** Some scientific tasks require expensive simulation or expert verification. Examples: protein structures, physics reasoning, math proof. Evaluation pipeline may launch domain-specific verifier. The platform should support pluggable scorers.

**Expert human review.** For open-ended science: route subset to experts. Use rubric. Blind model identity. Multiple reviewers where disagreement expected. Human queue is scarce; prioritize examples that matter most.

**Human evaluation allocation.** Suppose 5 candidates. Do not fully compare every pair: $\binom52=10$ for all tasks. Use tournament/adaptive comparisons. First eliminate clearly weak candidates automated. Then human-compare top 2–3. This saves annotation budget.

**Pairwise human preference.** For two answers: randomize left/right. Record: A, B, tie. Maybe rubric dimensions: correctness, helpfulness, conciseness. Aggregate separately. One overall preference score can hide why a model wins.

**Judge-model bias.** An LLM judge may favor: same family, longer answers, certain style. Calibrate against human judgments. Track: Agreement(judge,human). Slice by: candidate family, length, domain. Judge evaluation itself is an ML system.

**Judge versioning.** If judge upgraded: scores shift. Do not compare historical scores directly unless re-score stored outputs. Store raw candidate outputs so you can re-evaluate with new judge. This is why output caching matters.

**Judge ensemble.** Use multiple judges for ambiguous tasks. If they agree: cheap confidence. If disagree: human review. Could define: $`\mathrm{Var}_{\mathrm{judge}}`$ as uncertainty. This reduces reliance on one evaluator.

**Deterministic grader override.** If judge says code is good but tests fail: tests win. If exact math verifier says wrong: judge prose confidence is irrelevant. Evaluator hierarchy should be explicit.

**Multimodal evaluation.** Workers need: image/video/audio decoding. Test: OCR, spatial, temporal, audio-visual fusion. Raw media assets should be immutable/versioned. Preprocessing must match production/model interface.

**Causal multimodal tests.** If image is required: swap image. Answer should change. If temporal reasoning required: shuffle frames. If audio required: mute audio. These tests detect shortcut exploitation. The evaluation platform should support perturbation generators.

**Long-context evaluation.** Need more than needle retrieval. Test: cross-section synthesis, conflicting versions, multiple distant dependencies. Metric may combine: accuracy, evidence usage, latency/cost. Long-context examples are expensive, so adaptive sampling helps.

**Context-length sweep.** For same task family: 8K, 32K, 128K, 1M. Plot performance versus context. This gives scaling curve. Useful for research decisions on memory architecture. Evaluation platform should support parameterized suites.

**Agent evaluation.** Metrics: SuccessRate, StepsToSuccess, TokensToSuccess, ToolCalls, WallClock, CostPerSuccess.
A model that succeeds by using 10× more compute may not be better. System-level metrics are required.

**Success@Budget.** Define budget B.

```math
\mathrm{Success}@B = P(\mathrm{task}~\mathrm{solved}~\mathrm{within}~B)
```

Budget can be: tokens, tool calls, seconds, dollars. This gives a fair comparison between policies with different test-time compute.

**Agent trajectory storage.** Store: observations, actions, tool calls, environment states, final result. This lets researchers inspect failure modes. But trajectories can be huge. Use tiered retention. Successful and representative failures retained longer.

**Failure taxonomy.** Automatically classify: planning, tool selection, argument error, looping, environment misunderstanding, verification failure. This is valuable for research. Aggregate benchmark score says nothing about what to improve.

**Error clustering.** Embed failures. Cluster similar behaviors. Maybe 40% of failures are same root cause. This guides training. Evaluation platform should support analysis, not merely pass/fail.

**Robotics evaluation.** Physical robots are scarce. Use hierarchy: offline dataset, simulation, hardware-in-loop, real robot. Only promising checkpoints progress to expensive real-world runs. Same tiered-evaluation principle.

**Simulation gap.** A model may improve in sim but regress physically. Track: $`\mathrm{Gap} = \mathrm{Success}_{\mathrm{sim}} - \mathrm{Success}_{\mathrm{real}}`$. If gap grows, simulator mismatch may be worsening. Do not treat simulation as ground truth.

**Robot task randomization.** Evaluate across: lighting, object position, camera variation, initial state. One fixed setup gives misleading stability. Need repeated physical trials. Human/robot lab scheduler becomes part of evaluation system.

**Safety evaluation for embodied systems.** Measure: collision, force limit, E-stop, unsafe workspace entry. These may be hard release gates. A robot with higher task success but more collisions is not automatically better. Again, constraints versus utility.

**Evaluation scheduling objective.** Suppose checkpoint M has expected research value. Evaluation task E has: cost C, expected information I. Prioritize roughly $\frac{I}{C}$. This is the value-of-information framing. The planner should not run every expensive eval on every checkpoint.

**Change-aware evaluation.** If checkpoint differs only in: vision encoder, prioritize vision/multimodal suites. Still run core regression sentinels. This reduces cost. Experiment metadata can inform evaluation selection.

**Dependency-aware evaluation.** If change affects: tool-use head, run tool/agent suites. If tokenizer changed: run broad text + multilingual. The platform can map code/model components to protected eval sets. This is similar to test selection in software engineering.

**But avoid blind spots.** Change impact is not always local. A vision change can affect shared backbone. Therefore maintain mandatory core suite. Use Core + Targeted. Not targeted-only.

**Evaluation cache invalidation.** If scorer changes: generation cache still valid. Score cache invalid. If prompt changes: generation invalid. If model runtime changes: generation invalid. Clear dependency graph makes caching safe.

**Reproducibility.** Given eval result: R you should reconstruct: model manifest, task version, prompt, seed, runtime, scorer, hardware where relevant. This should be automatic. Research claims need traceability.

**Hardware influence.** Most quality evals should be hardware-invariant ideally. But numerical differences can arise. If kernel/precision changes: record hardware/runtime. For performance evals: hardware is obviously part of metric. Separate quality versus performance evaluation.

**Evaluation latency.** Researchers may train: 100 checkpoints/day. If full eval takes 2 days: feedback loop is too slow. Provide fast partial signal. Research velocity depends on: $T_{\mathrm{checkpoint}\rightarrow \mathrm{insight}}$. This should be a top-level platform SLO.

**Example SLO tiers.** Sentinel: p95<20min. Full automated: <4h. Agent: <12h. Human/robot: days. Exact values depend resources, but tier expectations should be explicit.

**Priority.** Evaluation of a critical frontier run may preempt low-priority evals. But evaluation shouldn't starve training unnecessarily. Separate evaluation fleet or quota. Otherwise large training jobs consume all GPUs and researchers lose feedback. Reserve evaluation capacity.

**Dedicated evaluator fleet.** Benefits: predictable latency. Different hardware profile. Can use smaller GPUs for judges/verifiers. Downside: lower average utilization if demand bursty. Use preemptible filler when idle. Again, workload isolation versus utilization trade-off.

**Co-locating evaluation with training.** Could use spare cluster capacity. Cheap. But eval latency unpredictable. For research-critical sentinels, dedicated capacity is usually justified. Full expensive suites can backfill. Hybrid approach works well.

**Evaluation backpressure.** If training produces checkpoints faster than evaluation consumes: queue grows. Do not evaluate every checkpoint fully. Drop/interpolate. For closely spaced checkpoints: sentinel all, full eval every N steps or on interesting changes. Adaptive checkpoint selection.

**Checkpoint selection.** Possible trigger: validation loss improved materially, researcher marks candidate, training milestone, anomaly. Avoid full eval at every 100-step checkpoint if changes are negligible. Evaluation compute should follow information content.

**Early cancellation.** If checkpoint clearly fails hard regression in sentinel: cancel remaining expensive evals. This saves cost. But preserve failure evidence. The evaluator DAG should support cancellation propagation.

**Comparison dashboards.** Researchers need: metric deltas, confidence intervals, slices, failure examples, cost. Not just leaderboard. Example: M124 vs M123 Reasoning +2.1 ±0.4 Coding +0.3 ±0.8 Tool success -3.5 ±0.7 <– regression Video QA +4.8 ±1.2 Cost/task +18% This immediately guides decisions.

**Slice discovery.** Sometimes aggregate unchanged but one subgroup regresses. Examples: long-context, Italian, rare tool tasks, specific robot object type. Automatically search for statistically significant slice deltas. But beware multiple-testing false positives. Use confirmation on held-out or follow-up samples.

**Regression attribution.** If model changed in 3 components simultaneously: evaluation can't uniquely tell which caused gain. The platform can link result to experiment config but research design still needs ablations. Do not overpromise automatic causality. Evaluation infrastructure provides evidence, not explanation by itself.

**Anchors.** Maintain frozen reference models. For each environment: evaluate: current checkpoint, production/baseline, anchor. If all models suddenly score differently: evaluation environment likely changed. This is critical for detecting evaluator drift.

**Golden outputs.** For deterministic pipelines, keep expected outputs from reference model/task. If scorer changes unexpectedly: catch. Evaluation infrastructure needs its own regression tests.

**Environment canaries.** Known coding task expected to pass. Known browser task expected final state. Known robot simulation expected reward. If canaries fail broadly: pause evaluation. Do not interpret environment outage as model regression.

**Evaluator observability.** Monitor: task failures, environment startup, judge latency, score distribution, worker error rate. If 5% browser sessions crash: model score may fall artificially. Evaluator health must be visible.

**Missing-data semantics.** If environment crashes: do not score task as failure automatically unless product semantics warrant. Mark: INVALID. Retry. If persistent: exclude/report infrastructure issue. Distinguish: model failure from: evaluation failure.

**Flakiness detection.** Run same reference model periodically. Estimate environment variance. If task's outcome flips frequently: flag flaky. Either repair or model uncertainty correctly. A noisy benchmark weakens research decisions.

**Task reliability score.** For evaluation task i:

```math
R_i=1-P(\text{infra-induced invalidity})
```

Downweight/remove very flaky tasks. High-quality eval data matters as much as quantity.

**Cost-aware judge cascade.** For open-ended answer: first cheap heuristic. Then small judge. If uncertain: large judge. If still uncertain: human. This cascaded evaluator minimizes cost while preserving confidence.

**Example cascade.** 

1. Exact parser.
2. Small verifier.
3. Large LLM judge.
4. Human expert.

Only ambiguous examples reach stage 4. This can reduce human workload dramatically.

**Confidence thresholds.** If small judge predicts P(correct)>0.99 accept. If 0.4<P<0.6, escalate. But judge confidence must be calibrated. Otherwise cascade may bias metrics.

**Human queue latency.** If human eval takes days: researcher feedback slow. Use automated approximation during research. Reserve human for: milestones, close comparisons, critical domains. Human evaluation is too scarce to be inner-loop for every checkpoint.

**Evaluation artifacts.** Store: outputs, tool traces, screenshots, videos, robot logs. For multimodal/agent failures, scalar metrics aren't enough. Researchers need inspectable evidence. Retention can be sampled.

**Privacy/security.** Evaluation examples may contain sensitive internal data. ACL per suite. Generated outputs may leak data. Store in protected artifact store. Human raters get minimum necessary access. Evaluation is not exempt from security controls.

**Benchmark secrecy.** Hidden safety/release suites require restricted metadata. Even task names may reveal attack categories. Use access-controlled service, not downloadable files. Researchers receive aggregate metrics. This reduces leakage.

**Tool/environment secrets.** Agent eval hidden tests and grader credentials must not be visible to model. Tool runtime separates: agent-visible environment from: evaluator control plane. Otherwise capable agents may inspect grading mechanism.

**Evaluation as adversarial boundary.** Especially for RL/agents: assume model may actively search for reward/eval loopholes. The evaluator must be secure against: test tampering, grader manipulation, state leakage. This is stronger than ordinary benchmarking.

**Dynamic task generation.** Use generators to create new math/code/agent tasks. Advantages: freshness, scale. Risks: invalid tasks, generator bias, leakage. Need validator. Generated evaluation data is not automatically trustworthy.

**Generator–verifier pipeline.** For math: generator creates problem. Symbolic solver verifies answer. For code: generate repo mutation + hidden tests. For agents: generate environment configuration with deterministic goal. This can create scalable fresh suites.

**Difficulty calibration.** Run reference models across generated tasks. Estimate difficulty. Discard: trivial, impossible, invalid. Maintain target difficulty distribution. This keeps benchmark useful as models improve.

**Adversarial task generation.** Generate tasks targeting current model failures. This increases diagnostic power. But final score on such tasks should not be interpreted as production-distribution average. Label as: challenge set. Different purpose.

**Production-weighted versus challenge eval.** Maintain both. Production-like: estimates expected utility. Challenge: find capability limits. A model can improve challenge score without improving typical user experience. Do not mix them blindly.

**Multi-objective scorecards.** Do not collapse: reasoning, safety, robotics, cost into one number too early. Use vector: $\mathbf{m}(M)$. Researchers can inspect trade-offs. Release layer may apply constraints. Evaluation platform's job is to preserve structure.

**Pareto analysis.** Model A: better reasoning, worse cost. Model B: better tools, same cost. Model C: dominated. Dashboard can identify Pareto frontier automatically. This helps candidate selection.

**Research checkpoint trajectory.** Plot metric versus training step. Example: reasoning rises. tool use rises then falls. verbosity increases. This can identify optimal checkpoint before final training step. Frontier training often does not monotonically improve all behaviors.

**Early stopping.** If hidden/validation metrics degrade persistently: training may stop. But hidden release suite should not be queried every step. Use dev evaluations for early stopping. Protected release suite remains sparse.

**Statistical process monitoring.** For stable anchor model, monitor metric drift over time. If anchor score changes beyond tolerance: evaluation infrastructure drift. This protects longitudinal comparisons.

**Example capacity calculation.** Suppose: 1000 checkpoints/week. Each automated suite: 5M generated tokens. Total 5B tokens/week. If evaluator fleet generates: 1M tokens/s, raw generation time: $5000s \approx1.4h$. But agent/multimodal/human overhead dominates. The point is to quantify which eval categories actually drive cost.

**Agent capacity example.** Suppose: 1M agent episodes/week. Average: 60s. Perfectly serial: 60M s. With 10K parallel environments: $6000s \approx1.7h$ ignoring policy inference and long-tail variance. This tells us environment concurrency requirements.

**Human evaluation capacity.** Suppose: 20K comparisons/week. Average: 2min. $`40K~\mathrm{minutes} = 667h`$. At 30 effective reviewer hours/week: $\approx23$ full-time reviewers. Human capacity can be a major bottleneck. Use adaptive allocation.

**Robotics capacity.** If one real-robot trial: 2min and fleet: 100 robots. Max ideal: 3000 trials/hour. But reset/setup may dominate. Physical evaluation should use simulation screening first. Capacity arithmetic guides hierarchy.

**Failure: benchmark improves, user task worsens.** Possible benchmark overfitting. Check fresh tasks. Production-weighted suite. Human/agent environment metrics. Static eval alone insufficient. Platform should make disagreement visible.

**Failure: one judge suddenly prefers new checkpoint.** Check: length bias, judge version, family bias. Compare deterministic/human. Do not immediately conclude model improved. Evaluator disagreements are diagnostic.

**Failure: agent success drops only on one environment version.** Likely environment interaction/regression. Compare anchor. Inspect environment logs. This is why environment versions are first-class.

**Failure: evaluation takes too long.** Identify: model load, generation, grader, environment, queue. Optimize critical path. Could cache model servers. Reduce redundant generations. Use adaptive sampling. Evaluation latency deserves profiling like training.

**Failure: hidden benchmark leaks.** Retire compromised examples. Do not continue calling them hidden. Create fresh set. Audit access. Evaluation secrecy is a lifecycle property.

**Failure: thousands of metrics become impossible to interpret.** Group by capability. Define primary metrics. Use regression alerts. Do not force researchers to scan hundreds of dashboards. Evaluation UX matters.

**Strong 5-minute answer.** A strong concise response: “I would build evaluation as a tiered distributed platform rather than a post-training script. Every checkpoint is an immutable model manifest, every evaluation is a versioned object containing task data, prompt/environment, scorer, and metric, and the planner selects a combination of fast sentinels, full automated suites, interactive agent environments, and expensive human/robot evaluations.” Then: “Cheap deterministic verification is preferred whenever possible. Generated outputs are cached so new judges can re-score without regeneration. For stochastic or interactive tasks I would use paired comparisons, multiple seeds where necessary, and statistics at the correct cluster level. Evaluation plans can be sequential: start small, stop early for obvious wins/losses, and allocate more samples only when candidates are close.” Then: “The platform maintains visible development suites and protected hidden/fresh suites to reduce benchmark overfitting. Contamination checks are modality-specific, and benchmark difficulty is continuously refreshed because saturated tasks stop being informative. For agents and robotics, final environment state or closed-loop success matters more than textual judge scores.” Finally: “I would also treat the evaluator as production infrastructure: reference-model canaries detect environment drift, invalid tasks are separated from model failures, grader versions are explicit, agent environments isolate hidden tests, and every result is reproducible from model, task, runtime, seed and scorer versions. The top-level optimization target is checkpoint-to-insight latency and information gained per unit evaluation compute, not number of benchmarks run.” That is the right DeepMind-level framing.

**What separates a senior answer.** A medium answer says: “Run lots of benchmarks in parallel and use human evaluation.” A senior answer recognizes that evaluation itself suffers from queueing, checkpoint-load costs, flaky environments, contamination, scorer drift and statistical noise; uses tiered and adaptive evaluation rather than running everything; treats model-generated outputs as reusable artifacts; separates deterministic verification from learned judging; protects hidden suites from repeated research optimization; evaluates agents and robots through environment outcomes; and uses anchor models to detect evaluator regressions. That is the level to target.

### Expert check: Mock 5 (evaluation platform)

**Power before compute.** The mock asks for a power calculation for a 2-point difference without doing it. At a success rate near 0.7, a two-sided 5% test with 80% power needs about 8,200 items per checkpoint if the comparisons are unpaired. Paired on the same items with 15% discordant outcomes, it needs about 2,900. A suite of a few hundred items cannot rank checkpoints that differ by two points, whatever the evaluation fleet costs. Sequential testing saves items only with a stopping rule designed for repeated looks. In the laboratory, testing at the 5% level after each of ten batches with no true difference declares a difference 18.9% of the time. Group-sequential boundaries or mixture sequential tests keep the error at 5% (Chapter 96, "Sequential tests that remain valid under continuous monitoring"). Chapter 95 shows how to split a fixed budget between items, samples per item and seeds.

**Rubric: what fails the bar.** A candidate fails who ranks checkpoints on differences smaller than the suite resolves, peeks without a sequential design, reuses the selection set for the reported number, or lets benchmark contamination go unmeasured. A candidate passes who plans sample sizes from the decision's resolution, uses paired and clustered statistics, keeps a hidden release set, and allocates human evaluation adaptively.

### Spend the evaluation budget on screening and confirmation

A lab receives 120 candidate checkpoints. A screening suite of 200 examples can run on every checkpoint. The full suite uses 2,000 other examples per checkpoint, and all evaluations together can cost at most 60,000 model responses. For simplicity, count one response per example and assume the two suites have the same unit cost.

Screening all 120 costs $120\cdot200=24000$ responses. The full suite can use the remaining $60000-24000=36000$ responses, enough for $36000/2000=18$ checkpoints. If the lab must include two reference checkpoints on the full suite, that leaves 16 places for candidates. Screening everyone on the full suite would have cost $120\cdot2000=240000$ responses before generating any comparisons with references.

Write down how the screening results choose those 16 places before running the full suite. If diversity across research directions matters, reserve places by a declared grouping rule. Once the full suite itself is used to pick a winner among many checkpoints, a separate confirmation set can assess that selected winner without using the same examples twice. Budget it separately if that is part of the release decision. Reuse the same prompts across models when collecting paired evidence, and keep the prompt, grader and model versions with the results.

```python
screen_cost = 120 * 200
full_slots = (60_000 - screen_cost) // 2000
assert screen_cost == 24_000
assert full_slots == 18 and full_slots - 2 == 16
```

## Mock 6: Design a Scientific-ML Platform Coupling Neural Models With Expensive Simulators

> **Interview prompt.** Design a fault-tolerant scientific ML platform for training models that couple neural networks with expensive simulators and scientific data pipelines.

> **What this mock combines.** This mock covers distributed simulation, asynchronous data generation, surrogate models, active learning, experiment scheduling, provenance, heterogeneous hardware, simulation–training coupling, checkpointing, numerical reproducibility, and how to scale scientific ML workloads where the bottleneck is often simulation or data generation rather than neural-network training.

Assume the interviewer asks: “Design a fault-tolerant ML platform for scientific discovery where neural models interact with expensive numerical simulators. Simulations may take minutes to days, run on heterogeneous CPU/GPU/HPC clusters, and generate petabytes of data. The ML system should learn surrogate models, decide which simulations to run next, support active learning, and remain reproducible.” The critical observation is that this is not a conventional training platform. The expensive resource may be:

**simulation**

rather than:

**model training.**

The global loop is:

**Simulator → Scientific Data → ML Model → Acquisition Policy → New Simulations**

This creates a closed-loop scientific system. The system-design objective becomes:

**maximize scientific information gained per unit of simulation + compute cost.**

**First clarify the scientific workflow.** I would begin: “I would separate expensive ground-truth simulation from cheap model inference and from model training. I also want to know whether the ML model is a surrogate, an inverse model, a controller, or an acquisition model, because each changes the feedback loop.” Assume we are studying some physical process. Input parameters: $x\in\mathbb R^d$. Expensive simulator: $y=S(x)$. A single simulation may take: 6 hours on: 64 GPUs. We train a surrogate: $\hat y=f_\theta(x)$ that predicts S(x) much more cheaply. Then use uncertainty or optimization to choose new simulations.

**Why this differs from ordinary supervised learning.** In normal supervised ML: $D=\lbrace (x_i,y_i)\rbrace$ already exists. Here we may choose: $x_{\mathrm{next}}$. Thus the data distribution is partly under our control. The problem becomes:

**experiment design + ML + distributed systems.**

The best next training example may be worth more than simply training longer.

**High-level architecture.**

```text
                    Researcher / Study Definition
                              |
                              v
                      Experiment Controller
                              |
                  +-----------+-----------+
                  |                       |
                  v                       v
          Acquisition / Search      Existing Dataset
                  |                       |
                  v                       v
            Simulation Queue        Model Trainer
                  |                       |
                  v                       |
         HPC / CPU / GPU Simulators      |
                  |                       |
                  v                       |
           Scientific Artifacts ---------+
                  |
                  v
          Validation / Provenance
                  |
                  v
              Data Registry
                  |
                  v
              Retraining
                  |
                  +------> updated surrogate
```

There are two major schedulers:

**simulation scheduler**

and:

**ML training scheduler.**

They optimize different resources.

**Simulation capacity arithmetic.** Suppose one simulation requires 64 GPUs for 6h. Cost: 384 GPU-hours. If we want 100K simulations: 38.4M GPU-hours. Clearly we should not blindly sample: 100K points if active learning can achieve similar scientific accuracy with 10K. In this setting, better data selection can save more compute than optimizing the neural trainer by 20%.

**Initial design of experiments.** Before active learning, generate an initial coverage set. Options: uniform random, Latin hypercube, Sobol sequence, domain-specific grids. Naïve Cartesian grid scales: $m^d$. For $m=10,\quad d=20$, that is $10^{20}$. Impossible. High-dimensional simulation requires smarter sampling.

**Space-filling designs.** Low-discrepancy or Latin-hypercube sampling gives better coverage than naïve random sampling for many continuous parameter spaces. But physical constraints matter. Some x may be invalid. So define feasible domain: $\mathcal X_{\mathrm{valid}}$. Acquisition must operate only inside it. Do not waste expensive simulation budget on impossible configurations.

**Simulator wrapper.** Every simulator should expose a stable contract:

```math
S(x,~\mathrm{config},~\mathrm{seed})\rightarrow \mathrm{artifact}
```

The wrapper handles: input generation, job submission, checkpointing, output validation, metadata capture. Researchers should not manually parse scheduler logs to discover whether a numerical solver succeeded.

**Simulation metadata.** Every run records: simulation code version, solver version, initial conditions, boundary conditions, mesh resolution, random seed, hardware, precision, tolerances. Scientific reproducibility requires more than model version. A tiny change in solver tolerance can alter labels.

**Simulator version is effectively a label version.** If $S_{v1}(x)\neq S_{v2}(x)$, data generated by them are not identical targets. Store simulatorVersion. When solver improves, decide whether to: mix, reweight, recompute, or version datasets separately. Never silently combine incompatible labels.

**Numerical fidelity levels.** Many simulations support multiple fidelities. Example: low-resolution: 5min. medium: 1h. high: 24h. This suggests multi-fidelity learning. Use cheap simulations broadly. Use expensive high-fidelity simulations selectively.

**Multi-fidelity objective.** Let: $S_L(x),S_M(x),S_H(x)$. We want accurate approximation to $S_H(x)$. But can learn correlations between fidelities. For example $f_H(x) = f_L(x)+\Delta_\theta(x)$. This can drastically reduce high-fidelity simulation count. System needs to track fidelity as first-class metadata.

**Acquisition should be cost-aware.** Standard uncertainty sampling chooses: $`x^* = \arg\max_x U(x)`$. But if one candidate costs: $100\times$ more to simulate than another, use:

```math
x^* = \arg\max_x \frac{ \mathrm{ExpectedInformationGain}(x) }{ \mathrm{SimulationCost}(x) }
```

This is a central scientific-ML system-design idea.

**Surrogate model choices.** Depending structure: MLP, Gaussian process, GNN, neural operator, Transformer, diffusion model. The system design should not hard-code one. The platform needs pluggable: model, loss, acquisition function. But data/provenance/scheduler architecture stays common.

**Gaussian processes for small-data regimes.** If dataset relatively small and dimensionality manageable: GP gives predictive uncertainty naturally. Cost: $O(N^3)$ naïvely. At millions of points, not practical without approximations. Neural surrogate scales better but uncertainty becomes harder. Model choice depends on simulation volume.

**Neural operators.** If mapping: input field → output field, a neural operator may predict PDE solution across discretizations. Potential benefit: one forward pass instead of iterative numerical solve. But training data may be huge spatial tensors. I/O and mesh representation become major system concerns.

**Graph representation for irregular meshes.** Simulation mesh: nodes V, edges E. GNN can model local interactions. But a mesh with 100M nodes cannot be loaded into one accelerator. Need: domain partitioning, graph sampling, distributed message passing. Scientific ML often has its own distributed graph problem.

**Dataset size.** Suppose each high-fidelity simulation produces 2TB raw output. With 10K runs: 20PB. You cannot necessarily keep every intermediate field in hot storage. Need data hierarchy.

**Data tiers.** Raw solver artifacts: cold/archive. Normalized scientific tensors: warm. Training-ready shards: hot. Derived features: cached. Conceptually:

```text
raw simulation
      |
      v
validated canonical format
      |
      v
training representation
      |
      v
local training cache
```

Preserve enough raw data to regenerate derived formats when feasible.

**Scientific data formats.** Need support for: large dense arrays, meshes, particle systems, time series. Avoid millions of tiny files. Use chunked formats or large shards with parallel reads. Chunk layout should match training access. For spatiotemporal data, reading one time window should not require loading entire multi-TB simulation.

**Chunking by access pattern.** If training uses 32 consecutive timesteps, store chunks aligned to temporal windows. If training samples spatial subdomains: chunk spatially. Data layout is part of ML throughput. Wrong chunking can make storage the bottleneck.

**Compression.** Scientific arrays can often compress well. Options: lossless. Lossy floating-point compression. But lossy compression may affect scientific targets. If used, quantify induced error: $\epsilon_{\mathrm{compression}}$. It should be substantially smaller than acceptable model error. Compression settings must be versioned.

**Data validation.** A completed simulation is not automatically valid. Check: numerical convergence, physical constraints, NaNs, conservation, solver residual. For example $|M_{t+1}-M_t|< \epsilon$. Only validated outputs enter training registry. Otherwise surrogate learns numerical failures.

**Simulator failure taxonomy.** Failure may mean: invalid physics, solver non-convergence, hardware failure, timeout, numerical instability. These are different. Some non-convergences are scientifically informative. Others are infrastructure noise. Do not merge them into $\mathrm{label} = \mathrm{missing}$. 

**Failed simulations can themselves form a dataset.** Train classifier: P(simulation valid| x). Then acquisition avoids regions likely to fail computationally unless scientific boundary itself matters. This reduces wasted simulation budget.

**Asynchronous simulation execution.** Simulation durations are highly variable. Do not wait for every job in a batch. Submit candidates asynchronously. Completed runs flow into data registry immediately. Training can begin on partial new data. This avoids giant synchronization barriers.

**Asynchronous active-learning loop.** At time t: some simulations running, some queued, some completed. Acquisition must avoid repeatedly selecting same region because outstanding runs haven't returned. Model “pending” points. Possible acquisition penalty around in-flight simulations. This is asynchronous Bayesian optimization/active learning behavior.

**Duplicate prevention.** Experiment controller maintains: (x, simulatorVersion, fidelity) identity. Before launching: check exact or near-duplicate existing/pending simulation. At huge cost, accidentally running same 24-hour simulation twice is unacceptable unless replication intended.

**Replicates may still be useful.** For stochastic simulator: multiple seeds estimate aleatoric variance. So duplicate parameter point may be deliberate. Represent: x and seed. Do not deduplicate across intended stochastic replicates.

**Epistemic versus aleatoric uncertainty.** Surrogate uncertainty contains: epistemic: model does not know due missing data. aleatoric: intrinsic stochastic simulator variability. Active learning should primarily target epistemic uncertainty. Otherwise it may waste compute repeatedly sampling inherently noisy regions.

**Uncertainty estimation.** Options: deep ensembles, Bayesian approximations, MC dropout, heteroscedastic heads. Deep ensemble: $\lbrace \theta_1,\dots,\theta_K\rbrace$. Predictive variance from disagreement. Cost: $K\times$ training/inference. But for very expensive simulations, extra ML compute may be cheap relative to improved acquisition.

**This reverses ordinary economics.** If simulation costs: $\mathrm{USD} 1000$ per sample, and ensemble inference costs: $\mathrm{USD} 0.01$, use sophisticated uncertainty. In consumer inference, 5× ensemble may be too expensive. Scientific ML has different cost ratios. System design should recognize dominant resource.

**Acquisition functions.** Possible: maximum uncertainty, expected improvement, upper confidence bound, expected information gain, diversity-aware batch selection. For optimization objective g(y), expected improvement targets better candidates. For global surrogate accuracy, uncertainty/coverage may be better. The acquisition objective follows scientific goal.

**Batch acquisition.** HPC scheduler may want 1000 simulations at once. If we pick top 1000 uncertainty points independently, they may cluster. Need diversity. For candidate set: maximize roughly:

```math
\sum_i U(x_i) - \lambda \sum_{i\neq j} \mathrm{Similarity}(x_i,x_j)
```

This spreads simulation budget.

**Scheduler and acquisition should communicate.** Acquisition proposes ideal simulations. Scheduler knows resource reality. Some candidates require huge memory or special accelerator. Could solve:

```math
\max_{\mathcal B} \mathrm{InformationGain}(\mathcal B)
```

subject to $\mathrm{ResourceCost}(\mathcal B)\le B$. This combines scientific and systems planning.

**Heterogeneous simulator resources.** Some solvers use: CPU MPI. Others: GPU CUDA. Others: TPUs not at all. Platform should schedule each according to resource class. ML learner might use GPU while simulations use CPU, enabling overlap. Avoid assuming all scientific workloads compete for same devices.

**Co-scheduling opportunities.** If simulation is CPU-heavy and learner GPU-heavy, run both simultaneously. But storage/network may become shared bottleneck. Resource planner must model: CPU, GPU, memory, fabric, storage. Again, accelerator utilization alone is insufficient.

**Simulation gang scheduling.** Large MPI simulation may require 1024 CPU nodes simultaneously. Same gang-scheduling issues as distributed training: fragmentation, reservations, topology. Research platform from previous mock can support both.

**Topology matters for scientific simulation too.** Domain-decomposed PDE solvers exchange boundary states frequently. High-bandwidth network matters. Scheduler should place communication-heavy simulation on low-diameter topology. Thus topology-aware scheduler is reusable across ML and simulation.

**Simulation checkpointing.** A 24-hour simulation should checkpoint. Checkpoint contains: solver state, time step, RNG, mesh adaptation state. Preemption/recovery then possible. But simulation checkpoint format differs from ML. Platform needs pluggable checkpoint protocol.

**Joint failure tolerance.** Suppose simulator finishes but upload fails. Do not rerun 24-hour compute immediately. Keep local artifact until durable commit succeeds. Use two-phase completion: compute complete then artifact durable. Only then mark simulation complete.

**Atomic artifact commit.** Store outputs to temporary path. Validate checksums. Write manifest. Atomically mark: VALID. Training reads only valid manifests. Prevents partial simulation output entering dataset.

**Scientific provenance graph.** For trained checkpoint, answer: Which simulations contributed? Which solver versions? Which preprocessing? Which parameter ranges? Lineage:

```math
\mathrm{SimulatorRun} \rightarrow \mathrm{DatasetVersion} \rightarrow \mathrm{ModelCheckpoint}
```

This is essential for scientific claims.

**Recomputability.** Given model prediction error at sample: $`x^*`$, you should retrieve exact ground-truth simulation and rerun if necessary. Scientific workflows need traceability beyond aggregate metrics.

**Continuous retraining.** As new simulations complete: dataset grows. Possible retrain: from scratch periodically, warm-start existing surrogate continuously. Warm-start cheaper. But repeated active-learning rounds can bias optimization/history. Periodic clean retraining provides sanity check.

**Training cadence.** If simulation takes hours and only 100 new samples/day: retraining every minute is pointless. Trigger on: number of new validated samples, coverage change, uncertainty change. Match training cadence to information arrival.

**Incremental versus batch training.** Incremental: fast updates. Risk: catastrophic forgetting/new-data overweight. Batch retrain: stable but expensive. Hybrid: frequent fine-tuning + occasional full retrain. Replay old samples. Again, continual-learning design.

**Sampling training data.** Active learning makes dataset non-IID. New data concentrated in uncertain regions. If target evaluation distribution is different, naïve training may overemphasize frontier regions. Use: replay, importance weighting, balanced sampling. Acquisition distribution and deployment/scientific target distribution are not necessarily identical.

**Holdout construction.** Do not construct validation only from actively selected training-like points. Maintain fixed representative test set. Also maintain challenge set in difficult regions. This separates: global performance from: frontier uncertainty reduction.

**Spatial/temporal leakage.** If simulation generates neighboring timesteps/spatial cells, random split can leak heavily. Better split by: entire simulation runs, parameter regimes, time horizons. Scientific datasets often have strong correlation. Evaluation design must respect causal/structural grouping.

**Extrapolation.** Scientific use may require predictions outside observed parameter range. Standard validation interpolation can hide weakness. Create extrapolation suites: $`x\notin \mathrm{convex}~\mathrm{hull}(D)`$ or domain-specific regime shifts. Measure uncertainty calibration there. A trustworthy surrogate should often become uncertain outside support.

**Uncertainty calibration.** If model reports: $\sigma(x)$, evaluate empirical coverage. For 95% interval: roughly 95% of true outcomes should fall inside under relevant assumptions. A surrogate with good RMSE but overconfident extrapolation can be dangerous scientifically.

**Selective use of surrogate.** If uncertainty: $U(x)< \tau$, use surrogate. Otherwise: run full simulator. This hybrid serving mode gives speed while preserving accuracy. Architecture:

```text
query x
  |
surrogate
  |
uncertainty
 / \
low  high
 |     |
return run simulator
```

This is a production scientific decision system.

**Surrogate as accelerator, not replacement.** For critical scientific workflows, the surrogate may not fully replace simulator. Use it to: screen candidates, initialize solver, guide search, approximate common regimes. High-uncertainty/high-value points still invoke ground truth. This reduces risk.

**Solver warm-start.** ML can predict approximate solution: $\hat y_0$. Numerical solver starts there rather than from generic initial state. If iterations drop: $1000\rightarrow100$, huge speedup. Evaluation metric becomes: solver convergence time rather than only surrogate prediction error. System design should reflect actual scientific utility.

**ML-generated mesh refinement.** Model predicts where high resolution needed. Adaptive simulator spends compute selectively. Again ML acts inside simulator rather than replacing it. The platform should support closed-loop hybrid algorithms.

**Scientific correctness constraints.** Suppose output should conserve: mass, energy, symmetry. Pure neural prediction may violate. Add: hard architectural constraints, post-processing projection, soft losses. If conservation is mandatory, prefer hard enforcement where feasible.

**Constraint projection.** Model predicts $\hat y$. Project onto feasible manifold: $`y^* = \arg\min_y \Vert y-\hat y\Vert^2`$ subject to C(y)=0. This can guarantee physical constraints. But projection can be expensive. Benchmark overall system.

**Residual-based evaluation.** For PDE: $\mathcal F(\hat y)=0$. Compute residual: $r=\Vert\mathcal F(\hat y)\Vert$. This provides physics-aware metric even where exact solution unavailable. But low residual does not always imply correct solution if problem ill-conditioned/multiple solutions. Use multiple metrics.

**Simulator-as-verifier.** In some optimization tasks, ML proposes candidate. Full simulator verifies. Then we get deterministic quality. This is analogous to coding agents with unit tests. Use expensive verifier selectively. A strong verifier makes generative/search methods attractive.

**Candidate generation at scale.** Suppose surrogate evaluates: $10^9$ candidates cheaply. Then select top: 1000 for expensive simulation. Pipeline becomes:

```math
10^9 \text{ surrogate evals} \rightarrow 10^3 \text{ simulations}
```

This requires high-throughput inference but tiny compared with simulation cost.

**Screening bias.** If surrogate is wrong, it may discard best candidates. Use exploration quota. For example: 90% exploit surrogate top score. 10% uncertainty/diversity exploration. This preserves discovery. Same exploration principle as recommendation but scientific objective differs.

**Bayesian optimization loop.** Conceptually:

```math
D_t \rightarrow p(f|D_t) \rightarrow \mathrm{acquisition} \rightarrow x_{t+1} \rightarrow S(x_{t+1}) \rightarrow D_{t+1}
```

The system must orchestrate this loop asynchronously at scale. Controller state should be checkpointed. Otherwise restart can choose inconsistent duplicate experiments.

**Controller checkpoint.** Store: dataset version, surrogate version, acquisition config, pending simulations, random state. If controller crashes: recover exactly enough to avoid duplicate/biased scheduling. The experiment controller is stateful production software.

**Race conditions.** Two controller replicas may choose same candidate. Use transactional reservation: Reserve(x). Only one succeeds. Then submit simulation. Distributed control-plane correctness matters even in research.

**Experiment controller HA.** Controller failure should not kill running simulations. Separate control plane. Running jobs continue. Recovered controller reconstructs state from durable registry. Same principle as compute scheduler.

**Simulation result latency distribution.** Some finish in: 10min. Some: 2days. Acquisition strategy should not block waiting for tail. Use asynchronous updates. But very long runs might represent hard regions. If ignored systematically, dataset becomes biased toward easy simulations. This is analogous to straggler bias.

**Straggler-selection bias.** If you always retrain on first-completed simulations: fast/easy regions overrepresented. Track pending jobs explicitly. Do not interpret temporary dataset as final acquisition result. Can weight or wait for representative subsets. This is an advanced but important issue.

**Simulation cost predictor.** Train: $\hat C(x)$ predicting runtime/memory. Scheduler/acquisition uses it. This can avoid submitting too many expensive points. But prediction uncertainty matters. Use conservative reservation.

**Learned runtime model.** Features: problem size, mesh resolution, parameter regime, fidelity, hardware. Output: runtime distribution. This helps both: scheduling and: cost-aware active learning. The platform can use its own historical metadata as training data.

**Priority scheduling.** Some simulations chosen because: high scientific value. Others: replicates, background coverage. Assign priority. But if only high-uncertainty simulations run, baseline coverage may decay. Maintain quotas by acquisition class.

**Reproducible simulator environments.** Containerize where possible. For HPC kernels/drivers, record: compiler, MPI, math libraries. Floating-point differences across hardware may alter chaotic simulations. Hardware becomes part of provenance.

**Bitwise reproducibility may be impossible.** Parallel reductions may be nondeterministic. Chaotic dynamics amplify tiny errors. Define acceptable reproducibility: statistical, physical invariant, tolerance-based. Do not promise exact bits when science doesn't support it.

**Numerical determinism versus scientific validity.** Two simulations may differ numerically yet represent same statistical process. Validation should compare appropriate observables. For stochastic systems: distributional metrics. Not exact trajectory equality. This is domain-specific evaluation design.

**Data corruption detection.** Checksums ensure transport integrity. Scientific validators ensure semantic integrity. Both are needed. A perfectly transferred file may contain a diverged solver output. Infrastructure checksum cannot detect scientific invalidity.

**Experiment-specific validation plugins.** Each study defines validators: conservation, range, convergence. Platform runs them after simulation. Only validated artifacts receive: $\mathrm{status}=\mathrm{READY}$. This makes scientific checks first-class.

**Partial simulation results.** A simulation may crash at timestep 900/1000. Could first 900 be useful? Depends on study. Platform should not automatically discard. Mark provenance/termination. Research pipeline decides whether partial trajectory is valid for some tasks.

**Streaming simulation output.** For very long simulations, write incremental checkpoints/data. Training could consume early timesteps before simulation finishes. Potential latency reduction. But data immutability/versioning becomes more complex. Useful if simulation is extremely long and outputs independently valid.

**Online simulator–learner coupling.** Extreme architecture: simulation generates data continuously. learner consumes stream. surrogate periodically updates acquisition. This resembles distributed RL actor–learner system. Difference: simulator may be expensive deterministic scientific process. Many principles transfer.

**Backpressure.** If simulations produce: 100TB/hour but preprocessing handles: 20TB/hour, queue explodes. Need throttle simulator launches or scale preprocessing. Raw generation rate and training consumption must be balanced. Same pipeline reasoning as RL.

**Conversely simulation starvation.** ML trainer can process dataset in: 1h, but new simulations take: 24h. Retraining more often does not help. Perhaps invest compute in: larger ensemble, better acquisition, hyperparameter search. Resource allocation should follow bottleneck.

**Surrogate training cost versus simulation cost.** Suppose retraining costs: 1000 GPU-hours. One high-fidelity simulation: 500 GPU-hours. Then 10 unnecessary retrains cost equivalent to 20 simulations. Need quantify. Do not assume ML training is “cheap.” At some scale, balance changes.

**Multi-model ensembles and amortization.** Train 5 surrogate models: $5\times$ training cost. If they reduce required simulations by 10%, enormous win. Again evaluate whole-system cost:

```math
C_{\mathrm{total}} = C_{\mathrm{simulation}} + C_{\mathrm{training}} + C_{\mathrm{storage}} + C_{\mathrm{inference}}
```

Optimize total, not one component.

**Scientific value function.** Not every prediction error matters equally. Errors near phase transition may be much more important. Define weighted metric: $L = E[w(x)\ell(f(x),S(x))]$. Acquisition and evaluation should reflect domain priorities. Uniform RMSE can hide critical scientific failure.

**Rare-regime coverage.** If rare regime occupies: 0.1% of parameter space but is scientifically crucial, random sampling misses it. Explicit strata/constraints. This resembles long-tail evaluation. Scientific objectives often require non-frequency-based weighting.

**Phase boundaries.** Near discontinuities, smooth surrogate may fail. Active learning should target high-gradient/uncertain regions. Could maintain separate specialist models. But first detect through errors/uncertainty. Do not assume one global smooth model.

**Mixture-of-experts surrogate.** Different physical regimes may use different experts. Router chooses regime. Pros: specialization. Cons: discontinuities/router mistakes. Could be valuable at scale. Platform should support regime-aware evaluation.

**Online adaptation.** If scientists expand parameter domain: old surrogate may be out-of-distribution. Use uncertainty/OOD detector. New simulations populate region. Fine-tune/retrain. Never silently extrapolate confidently.

**OOD detection.** Signals: ensemble disagreement, distance in latent/input space, density model. No method perfect. The safest architecture uses: surrogate + uncertainty gate + simulator fallback. System-level safety compensates for imperfect OOD detection.

**Model serving.** Researchers query surrogate through API. Request: x. Response: prediction, uncertainty, model version, training-data domain. Possibly recommendation: “outside validated range; run simulator.” Scientific serving should expose uncertainty/provenance, not only point estimate.

**Prediction lineage.** For a published scientific result, record: which surrogate version generated value. This allows later audit. Model registry links to training simulations. Reproducibility extends into downstream analyses.

**Active-learning auditability.** Why did system select simulation $x_i$? Record: acquisition score, uncertainty, scientific objective, controller version. This helps researchers understand sampling bias and reproduce experiment campaign.

**Human override.** Scientists may manually request simulations. Tag source: $\mathrm{acquisition}=\mathrm{manual}$. Do not hide them inside algorithmic selection. Manual expert decisions can be valuable but affect dataset distribution. Provenance matters.

**Expert-guided acquisition.** Combine model uncertainty with scientist constraints. For example:

```math
A(x) = U(x)+\lambda \mathrm{ExpertPriority}(x)
```

The system should support this. Scientific discovery is not fully automated optimization.

**Evaluation hierarchy.** Surrogate should be tested on: held-out interpolation, extrapolation, rare regimes, physical invariants, downstream scientific tasks. A low global MSE alone is insufficient.

**Downstream utility.** If surrogate used for optimization, evaluate: does it find correct optimum? If used to accelerate solver: does it reduce iterations? If used for control: closed-loop stability? Metric must follow use case. This is analogous to agents/robotics: component accuracy is not final objective.

**Example: low RMSE but wrong optimum.** Surrogate predicts everywhere well except narrow peak. RMSE: excellent. Optimization misses global optimum. Scientific utility: bad. Therefore evaluation includes ranking/top-candidate recall in important regions.

**Calibration plots.** Bin uncertainty. Measure actual error. If predicted uncertainty low but observed error high: unsafe acquisition. Calibrate per regime. A global calibration curve can hide local overconfidence.

**Active-learning stopping criterion.** When do we stop simulation campaign? Possible: validation error below threshold, uncertainty below threshold across domain, scientific objective converged, marginal information gain per cost too low. Do not run simulations indefinitely. Stopping is part of experiment controller.

**Marginal return.** At round t: $\Delta Q_t = Q(D_{t+1})-Q(D_t)$. Cost: $C_t$. Stop when: $\frac{\Delta Q_t}{C_t} < \tau$. This is a principled way to express diminishing returns.

**Campaign budgeting.** Given fixed budget: B. Allocate between: low-fidelity simulations, high-fidelity simulations, surrogate training, exploration. This is a global optimization. A good platform should expose costs so researchers can make informed decisions.

**Scheduling active-learning rounds.** Could run: strict rounds: simulate → retrain → acquire. Simple/reproducible. But wastes idle resources. Asynchronous: continuous. Higher throughput. Harder statistical reasoning/reproducibility. At large scale, asynchronous often preferable, but system should preserve version lineage.

**Versioned asynchronous loop.** Each acquisition decision records surrogate version: $M_v$. Even if newer model exists by simulation completion, we know why run was selected. This makes async campaigns analyzable.

**Stale acquisition policy.** If simulator queue contains 10K jobs selected by old model, newer surrogate may consider many useless. Allow cancellation of queued-not-started simulations if information value collapses. But running jobs may be too expensive to kill. Scheduler/controller coordination matters.

**Cancellation economics.** If job has consumed: 90% of expected runtime, finish. If 1% and now redundant, cancel. Decision based on: remaining cost versus: expected information gain. This is a nuanced research-compute optimization.

**Data diversity monitoring.** Track coverage over parameter space. If active learning collapses into narrow region unexpectedly: alert. Acquisition may exploit uncertainty artifact. Visualization helps scientists validate campaign behavior.

**Active-learning feedback failure.** Suppose surrogate uncertainty wrong. Controller repeatedly samples wrong region. New data reinforces local model. Other important region remains unseen. This is feedback-loop risk similar to recommender systems. Maintain: exploration budget, coverage anchors, random audit samples.

**Random audit simulations.** Reserve perhaps 5% budget for space-filling/random validation independent of acquisition. These estimate whether acquisition is becoming blind. Scientific analogue of randomized exploration traffic. Very important conceptual connection.

**Fixed benchmark simulations.** Keep immutable test simulations never used in acquisition/training. They provide stable longitudinal evaluation. Also refresh new hidden cases to avoid overfitting. Same eval principles recur across domains.

**Failure: surrogate error suddenly spikes.** Possible: new simulator version, preprocessing bug, domain expansion, model regression. Check exact first bad dataset/model version. Do not assume neural architecture. Versioned lineage enables diagnosis.

**Failure: simulation throughput halves.** Break down: queue wait, CPU/GPU compute, network, storage writes, mesh generation, license/service dependency. Scientific workflows have more preprocessing/postprocessing stages than standard ML. Trace each.

**Failure: GPU training idle despite many simulations.** Maybe validation/preprocessing backlog. Raw outputs not training-ready. Monitor:

```math
\mathrm{raw}\rightarrow \mathrm{validated}\rightarrow \mathrm{training}~\mathrm{ready}
```

queue stages. Do not only monitor completed simulations.

**Failure: simulator queue huge while compute idle.** Could be scheduler resource mismatch. Jobs request: 512GB RAM, but free nodes have: 256GB. Or topology constraints. Expose unschedulable reason. Same cluster UX principle as research-compute platform.

**Failure: model looks great offline but fails on new physical regime.** Training/test interpolation. Need extrapolation suite. Uncertainty should have signaled OOD. If not, uncertainty system failed. Potential mitigation: simulator fallback until new regime covered.

**Failure: active learning performs worse than random sampling.** Possible: uncertainty miscalibrated, acquisition too greedy, batch points redundant, surrogate wrong early. Compare controlled baseline. Always keep random/space-filling benchmark. Active learning must earn complexity empirically.

**Failure: high-fidelity simulations disagree with low-fidelity model.** Multi-fidelity correction insufficient. Maybe low-fidelity bias nonlinear. Increase high-fidelity sampling in disagreement regions. Do not blindly trust cheap simulator. Measure fidelity gap explicitly.

**Failure: solver change invalidates historical dataset.** Decide whether v1 and v2 outputs are compatible. Potential: calibrate correction, retain separate heads, recompute critical subset. Do not silently merge. Scientific label semantics can change with simulator.

**Failure: numerical instability only on one hardware type.** Could be precision/library difference. Re-run on reference hardware. Inspect solver residual. Hardware provenance is essential. At scientific precision thresholds, numerical implementation matters.

**Strong 5-minute answer.** A concise strong response would be: “I would design the platform around the fact that ground-truth simulation is often the dominant scarce resource. The core loop is asynchronous: an experiment controller selects parameter points, heterogeneous HPC workers execute simulations, validated outputs enter an immutable scientific-data registry, surrogate models retrain, and an acquisition policy selects the next simulations.” Then: “Every simulation is versioned by solver, fidelity, parameters, seed, numerical tolerances and hardware. Completion is two-phase: computation must finish and outputs must pass scientific validators—convergence, conservation and checksums—before data becomes training eligible. Multi-fidelity runs are first-class because low-resolution simulation can provide broad coverage while expensive high-fidelity runs correct the surrogate selectively.” Then: “The acquisition function should be cost-aware. I would optimize expected information or scientific improvement per simulation cost, maintain diversity in batch selection, model in-flight simulations to avoid duplication, and preserve a random or space-filling audit budget so a miscalibrated surrogate cannot trap the system in a self-reinforcing region.” Finally: “The surrogate exposes prediction plus uncertainty, and high-uncertainty or out-of-domain queries fall back to the simulator. I would evaluate interpolation, extrapolation, rare regimes, physical invariants and downstream scientific utility rather than only RMSE. All simulator, dataset, model and acquisition decisions form a provenance DAG, so a published result can be traced back to the exact numerical experiments that supported it.” That is the right level.

**What separates a senior answer.** A medium answer says: “Run simulations, train a surrogate model, then use active learning.” A senior answer recognizes that simulation cost rather than ML compute often dominates; distinguishes fidelity levels, simulator-version semantics and scientific validation from ordinary file correctness; uses asynchronous active learning while accounting for pending jobs; makes acquisition cost- and diversity-aware; preserves independent random audit samples to detect feedback-loop blindness; treats uncertainty calibration as part of routing between surrogate and simulator; and optimizes total scientific information per compute rather than neural-model loss alone.

### Expert check: Mock 6 (scientific ML with simulators)

**Why active learning, in one number.** The mock argues that simulations are the scarce resource and that the experiment controller should choose where to simulate. A one-dimensional example makes the gain concrete. A Gaussian-process surrogate fitted to 15 simulator calls of a function with two frequencies reaches a root-mean-square error of 0.013 when each new point is placed where the surrogate's predictive variance is largest. With 15 random points the error is 0.117, nine times larger (50 repetitions in the laboratory). In higher dimensions and with expensive, failing simulations the gain depends on the surrogate's calibration. The mock's insistence on coverage checks of predictive intervals is therefore the condition under which variance-driven acquisition can be trusted (ML Chapter 55 on Gaussian processes and Bayesian optimization; ML Chapter 56 on scientific ML).

**Rubric: what fails the bar.** A candidate fails who samples a Cartesian grid in many dimensions, trusts a surrogate's uncertainty without measuring coverage, evaluates by global RMSE only, or treats failed simulations as missing at random. A candidate passes who designs the asynchronous controller around simulator cost, uses space-filling initial designs and calibrated acquisition, and evaluates on the scientific decision (top candidates, rare regimes) as well as on error.

## Laboratory: the numbers in the expert checks

The laboratory recomputes the numbers of the six expert checks: compute-optimal allocations for $6\times10^{25}$ FLOPs, per-GPU memory of the 1T layout, pipeline efficiency with interleaving, interruptions at 16,384 GPUs and their cost, the video decode rate of the multimodal trainer, the corrected trajectory store, a dominant-resource-fair allocation, evaluation sample sizes and the false-positive rate of repeated looks, and active learning with a Gaussian-process surrogate. It runs on a CPU in under a second.

```python
# Laboratory: the numbers behind the expert checks of the Google DeepMind-style mocks (ML Chapters 12, 42, 43, 55; Chapters 90, 95, 96, 99).
import math, numpy as np
from scipy import stats
m134_rng = np.random.default_rng(13401)
# Mock 1. Allocation of C = 6e25 FLOPs, per-GPU memory of the layout, pipeline efficiency, and failures at 16,384 GPUs.
C = 6e25
N20 = math.sqrt(C / 120)
E, A, B, al, be = 1.69, 406.4, 410.7, 0.34, 0.28
G = (al * A / (be * B)) ** (1 / (al + be)); Nf = G * (C / 6) ** (be / (al + be))
L = lambda N: E + A / N ** al + B / (C / (6 * N)) ** be
print(f"Mock 1: 20 tokens/param -> N {N20:.2e}, D {20 * N20:.2e}; Hoffmann fit -> N {Nf:.2e}, D {C / 6 / Nf:.2e} "
      f"({C / 6 / Nf / Nf:.0f} tokens/param); fitted loss at 1T/10T {L(1e12):.4f} vs fit optimum {L(Nf):.4f}")
P, tp, pp, dp = 1e12, 8, 16, 32
w = 2 * P / (tp * pp); g = w; opt = 12 * P / (tp * pp * dp)
print(f"Mock 1: per GPU weights {w / 1e9:.1f} GB, gradients {g / 1e9:.1f} GB, optimizer (ZeRO-1 over DP) {opt / 1e9:.1f} GB, total {(w + g + opt) / 1e9:.1f} GB before activations")
for p_, m_, v in ((16, 16, 1), (16, 16, 4), (16, 128, 1)):
    print(f"  pipeline p={p_}, m={m_}, v={v}: efficiency {1 / (1 + (p_ - 1) / (v * m_)):.3f}")
rate = 419 / 54                                                   # Llama 3, unexpected interruptions per day at 16,384 GPUs
M = 86400 / rate
for delta, R in ((60, 600), (60, 120)):
    tau = math.sqrt(2 * delta * M)
    print(f"Mock 1: {rate:.2f} interruptions/day, M {M / 3600:.2f} h; delta {delta} s -> tau {tau / 60:.1f} min; "
          f"waste ~ sqrt(2 delta/M) + R/M = {math.sqrt(2 * delta / M):.3f} + {R / M:.3f} (restart {R // 60} min)")
# Mock 2. Video decode throughput the trainer demands.
tok_gpu = 0.4 * 989e12 / (6 * 1e11)                               # 100B active parameters at 40% of H100 peak
frames = 16384 * tok_gpu * 0.4 / 256                              # 40% of tokens are video, 256 tokens per frame
print(f"Mock 2: {tok_gpu:.0f} tokens/s/GPU, cluster {16384 * tok_gpu:.2e} tokens/s; video frames to decode {frames:,.0f}/s")
# Mock 3. Corrected trajectory storage.
print(f"Mock 3: 1B trajectories x 50K tokens x 4 B = {1e9 * 5e4 * 4:.1e} bytes = {1e9 * 5e4 * 4 / 1e12:.0f} TB")
# Mock 4. Dominant resource fairness for two users (Ghodsi et al., 2011), by progressive filling.
cap = np.array([1024.0, 16384.0])                                 # GPUs, CPU cores
dem = {"GPU-heavy training": np.array([8.0, 32.0]), "CPU-heavy simulation": np.array([1.0, 96.0])}
used = np.zeros(2); n = {k: 0 for k in dem}
while True:
    share = {k: max(n[k] * d / cap) for k, d in dem.items()}
    k = min((k for k in dem if np.all(used + dem[k] <= cap)), key=lambda k: share[k], default=None)
    if k is None: break
    used += dem[k]; n[k] += 1
print("Mock 4: DRF allocation " + "; ".join(f"{k}: {n[k]} tasks, dominant share {max(n[k] * d / cap):.2f}" for k, d in dem.items()) +
      f"; utilization GPU {used[0] / cap[0]:.2f}, CPU {used[1] / cap[1]:.2f}")
# Mock 5. Items needed to detect a 2-point difference at p = 0.7, and the false-positive rate of peeking 10 times.
za, zb = stats.norm.isf(0.025), stats.norm.isf(0.2)
print(f"Mock 5: unpaired items per model {(za + zb) ** 2 * 2 * 0.7 * 0.3 / 0.02 ** 2:,.0f}; paired with 15% discordant items {(za + zb) ** 2 * 0.15 / 0.02 ** 2:,.0f}")
looks, trials = 10, 20_000
z = np.cumsum(m134_rng.normal(0, 1, (trials, looks)), 1) / np.sqrt(np.arange(1, looks + 1))
print(f"Mock 5: no true difference, test at each of {looks} looks with |z| > 1.96: false-positive rate {np.mean(np.any(np.abs(z) > 1.96, 1)):.3f}")
# Mock 6. Active learning on a 1-D simulator with a Gaussian-process surrogate: maximum-variance versus random design.
f = lambda x: np.sin(3 * x) + 0.5 * np.sin(9 * x)
grid = np.linspace(0, 2, 400)
def m134_gp(xtr, ytr, xte, ell=0.15, noise=1e-4):
    k = lambda a, b: np.exp(-0.5 * (a[:, None] - b[None, :]) ** 2 / ell ** 2)
    K = k(xtr, xtr) + noise * np.eye(len(xtr)); Ks = k(xte, xtr)
    sol = np.linalg.solve(K, np.column_stack([ytr, Ks.T]))
    return Ks @ sol[:, 0], np.clip(1 - np.sum(Ks * sol[:, 1:].T, 1), 0, None)
rm_al, rm_rand = [], []
for rep in range(50):
    x = list(m134_rng.uniform(0, 2, 3)); xr = list(x)
    for _ in range(12):
        mu, var = m134_gp(np.array(x), f(np.array(x)), grid); x.append(grid[np.argmax(var)])
        xr.append(m134_rng.uniform(0, 2))
    rm_al.append(np.sqrt(np.mean((m134_gp(np.array(x), f(np.array(x)), grid)[0] - f(grid)) ** 2)))
    rm_rand.append(np.sqrt(np.mean((m134_gp(np.array(xr), f(np.array(xr)), grid)[0] - f(grid)) ** 2)))
print(f"Mock 6: 15 simulator calls, GP surrogate RMSE: max-variance design {np.mean(rm_al):.3f}, random design {np.mean(rm_rand):.3f} (50 repetitions)")
```

**Measured output.** For $6\times10^{25}$ FLOPs, 20 tokens per parameter gives $N=7.07\times10^{11}$ and $D=1.41\times10^{13}$; the Hoffmann fit gives $N=2.62\times10^{11}$ and $D=3.81\times10^{13}$ (145 tokens per parameter), with fitted losses of 1.8179 at 1T and 10T tokens and 1.8080 at the fit's optimum. The 1T layout needs 15.6 GB of weights, 15.6 GB of gradients and 2.9 GB of optimizer state per GPU (34.2 GB). Pipeline efficiency is 0.516 at $p=m=16$, 0.810 with four virtual stages and 0.895 with 128 microbatches. At 16,384 GPUs there are 7.76 interruptions a day ($M=3.09$ h); a one-minute checkpoint gives $\tau=19.3$ min and waste of about 0.104 plus a restart term of 0.054 (ten minutes) or 0.011 (two minutes). The multimodal trainer consumes 659 tokens per second per GPU, $1.08\times10^7$ in all, and needs 16,879 video frames decoded per second. The trajectory store is $2.0\times10^{14}$ bytes, 200 TB. Under dominant resource fairness the training user runs 104 tasks and the simulation user 136, with dominant shares 0.81 and 0.80 and utilization of 0.95 of GPUs and 1.00 of cores. Detecting a 2-point difference needs 8,241 items unpaired and 2,943 paired; ten looks at the 5% level give a false-positive rate of 0.189. With 15 simulator calls the surrogate's RMSE is 0.013 with maximum-variance design and 0.117 with random design.

## Fundamentals and follow-up

### Research design and matched baselines

**Fundamentals.** A learner reaches 70% after twice as many updates as a baseline reaching 68%. Which quantities should accompany the accuracy claim?

**Follow-up.** Design a minimal evaluation for whether the learner is more sample-efficient.

### Worked solutions

**Fundamentals.** Report both accuracies and update or compute budgets. The observed comparison changes the method and the budget together.

**Follow-up.** Use the same data streams, evaluation protocol and independent seeds for both methods. Evaluate at matched numbers of environment interactions or labeled examples and specify interpolation and stopping rules in advance. Compare learning curves and uncertainty. Report compute separately because a method can spend more computation per observation.
