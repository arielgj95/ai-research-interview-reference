# Training efficiency and hardware-aware model design

Model quality per unit of cost depends on two things: how many useful FLOPs the hardware delivers per second, and how much quality each FLOP buys. This chapter treats both. On the hardware side, it explains why tensor shapes determine GEMM efficiency (tile and wave quantization, alignment, and vocabulary padding), what fused optimizers, compilation, CUDA graphs, and sequence packing save, and how architecture choices (attention variants, GQA, MoE, depth against width) should be judged by measured throughput on the target hardware rather than by parameter or FLOP counts. On the statistical side, it covers hyperparameter transfer across model sizes with the maximal update parameterization (µP), compute-optimal and inference-aware model sizing, data quality as an efficiency lever, and neural architecture search with hardware objectives. A theory section then derives the hierarchical roofline and the tile size needed to reach the compute roof, a roofline for every operator of a decoder layer in prefill and decode, a depth–width latency model, the crossovers between architectural alternatives, µP from the spectral condition on weight updates, and an energy roofline, with a measured CPU roofline and a CPU coordinate check. A GPU laboratory, whose recorded results are historical, measures the shape effects, the gains from fused optimizers and compilation, packing efficiency, and learning-rate transfer under standard parameterization and µP.

## Shapes and the hardware

### Tile and wave quantization

A GEMM of shape $M\times N\times K$ is computed by thread blocks, each producing a tile of the output, for example $128\times128$ (Chapter 38). The number of tiles is $\lceil M/128\rceil\lceil N/128\rceil$. If $N=4097$, the last column of tiles computes one useful column and 127 wasted ones, an overhead of nearly $1/33$ on its own. **Wave quantization** is a coarser effect. A GPU with 108 SMs (A100), each running one tile at a time, executes tiles in waves of 108. A GEMM with 109 tiles needs two waves, and the second runs one tile while 107 SMs idle, so it takes almost twice as long as one with 108 tiles. Small changes in batch size or hidden size can therefore produce step changes in time. Libraries mitigate this with split-$K$ (dividing the reduction dimension to create more tiles) and stream-$K$ scheduling (giving each SM an equal share of the total iteration space), but the effect is visible in benchmarks.

**Alignment.** Tensor-core instructions operate on fragments of fixed shape, and vectorized loads need 16-byte alignment (8 FP16 elements). Dimensions that are multiples of 8 (better, 64 or 128) allow the fastest kernels. Odd dimensions force slower code paths or padding. NVIDIA's guidance is to make hidden sizes, vocabulary sizes, batch times sequence length, and head dimensions multiples of 64 or more for FP16 and BF16. A well-known example is GPT-2's vocabulary of 50,257 tokens. Padding it to 50,304, a multiple of 128, speeds up the output layer, which is one of the largest GEMMs in a small model. The extra rows must be excluded from the model's declared output vocabulary or explicitly masked to preserve the original probability distribution. Leaving them as valid logits changes the softmax denominator even when they are never targets. The laboratory measures this effect.

**Head dimension and attention.** FlashAttention kernels are compiled for specific head dimensions (64, 96, 128, 256), with 128 most common. Unusual head dimensions can fall back to slower paths. The number of heads times head dimension usually equals the hidden size, but it need not.

### Depth, width, and the critical path

For a fixed parameter count, a wider and shallower model has larger GEMMs (better tensor-core efficiency), fewer sequential layers (lower latency), and fewer all-reduces under tensor parallelism, and it is easier to pipeline evenly. A deeper and narrower model may be slightly better per parameter at some scales, but it runs less efficiently. Small models are often limited by kernel-launch overhead and memory-bound operations rather than GEMMs. Architecture comparisons should therefore report wall-clock time to a target loss on the target hardware, not FLOPs or parameters alone.

### Choosing efficient components

Many architectural choices are efficiency decisions that are presented as modelling decisions. Grouped-query attention and multi-head latent attention reduce the KV cache and decode bandwidth with little quality loss (Chapter 18). SwiGLU MLPs add a third projection but improve quality per FLOP. Mixture-of-experts layers increase parameters per FLOP at the cost of communication, memory, and load balancing (Chapter 20). Linear-attention and state-space layers (Chapter 19) change the asymptotics for long sequences, but are only worthwhile when the sequence length is large enough for attention's quadratic cost to dominate and when kernels for them are efficient. Removing biases, tying embeddings, and using RMSNorm instead of LayerNorm are small savings. Token-level dynamic computation, such as mixture-of-depths routing (only some tokens pass through a block), early exit, and token merging for vision, saves FLOPs but produces irregular shapes that are hard to batch efficiently. A good interview answer names the bottleneck (compute, memory capacity, memory bandwidth, communication, or latency), shows the arithmetic, and then picks components accordingly.

## Software efficiency

**Fused optimizers.** A naive Adam step loops over parameters in Python and launches several elementwise kernels per tensor. A model with hundreds of parameter tensors then pays thousands of launches per step, each reading and writing the same states. PyTorch's `foreach` implementation batches the operations across tensors (multi-tensor apply), and `fused=True` implements the whole update in one kernel per group of tensors. The optimizer step is memory-bound: it reads the parameter, gradient, $m$, and $v$ and writes three of them, about 28 bytes per parameter in FP32. The bandwidth bound $28P/\text{BW}$ is therefore the target, and fusion removes the launch overhead and repeated passes that keep unfused implementations far from it (the laboratory shows how far each implementation remains from it on one GPU).

**Compilation and graphs.** `torch.compile` fuses chains of elementwise and reduction operations into generated Triton kernels and reduces Python overhead (Chapters 39 and 47). CUDA graphs remove launch overhead for static shapes. Both help most for small models, small batches, and memory-bound operations, and least for large GEMM-dominated steps.

**Sequence packing.** Padding variable-length documents to the maximum length wastes compute on pad tokens. Packing concatenates documents into fixed-length sequences, with attention masks that block attention across document boundaries (variable-length FlashAttention kernels with cumulative offsets) and commonly with positions reset at each document. The mask, not the reset alone, isolates documents. Packing efficiency, the fraction of non-pad tokens, approaches 100% with good bin-packing, compared with often below 50% for padding to the maximum. Without boundary masks, packing lets documents attend to unrelated previous documents. Some pretraining pipelines intentionally permit such cross-document conditioning, but this is a different objective and must not be assumed harmless for independent-example training or evaluation.

**Data loading.** The input pipeline must never stall the GPU: tokenize offline, use enough worker processes, pin host memory for asynchronous copies, and prefetch (Chapter 43).

## Statistical efficiency

### Hyperparameter transfer with µP

Tuning the learning rate and initialization of a large model directly is too expensive. Under the standard parameterization (SP), where weights are initialized with variance $1/\text{fan-in}$ and all layers share one learning rate, the optimal learning rate shifts as width grows, so a value tuned on a small model is wrong for a large one. The **maximal update parameterization** (µP; Yang et al., 2022, "Tensor Programs V") chooses per-layer scalings of initialization, learning rate, and output multipliers so that, as width $n\to\infty$, every layer's activations and their updates remain of order one. Feature learning then neither vanishes nor explodes, and the optimal hyperparameters become approximately independent of width. One can tune a small proxy model ("µTransfer") and reuse its hyperparameters at scale.

**The heuristic.** Consider a hidden layer $h=Wx$ with $x\in\mathbb{R}^n$ having coordinates of order one. After one Adam step, the update $\Delta W$ has entries of order $\eta$, because Adam normalizes per coordinate, and is correlated with $x$ (it is built from outer products of the layer's inputs and backpropagated gradients). So $(\Delta W)x$ sums $n$ aligned terms and is of order $\eta n$. To keep it of order one, the hidden-layer learning rate must scale as $\eta\propto1/n$. The initial weights are random and uncorrelated with $x$, so $Wx$ sums $n$ terms with random signs and is of order $\sigma\sqrt n$, which requires $\sigma^2\propto1/n$, the usual fan-in initialization. For the output layer, µP additionally scales the logits by $1/n$ (or initializes the output weights with variance $1/n^2$ and uses learning rate $\propto1/n$), to control output updates and keep the output layer from dominating feature learning; under standard maximal-update conventions the initial logits tend to zero with width rather than keeping a fixed nonzero variance. Input-layer weights, whose fan-in is fixed, keep a width-independent learning rate. The summary for Adam: input weights with initialization variance $1/\text{fan-in}$ and learning rate $\eta$; hidden weights with variance $1/\text{fan-in}$ and learning rate $\eta\thinspace n_0/n$; output weights with variance $1/n^2$ (or a $1/n$ multiplier) and learning rate $\eta\thinspace n_0/n$, where $n_0$ is the width of the base model.

**What transfers, and what does not.** Learning rate, initialization scale, and output multipliers transfer across width. Transfer across depth needs additional scaling of residual branches (for example by $1/\sqrt L$, as in "depth-µP"). Regularization-related hyperparameters such as weight decay and dropout, and the batch size (which interacts with the critical batch size), do not transfer in the same way. µP was used to tune GPT-3-scale models from small proxies, and Cerebras-GPT and other open models used it. The laboratory demonstrates the shift of the optimal learning rate under SP and its stability under µP on a small MLP. That is a demonstration, not a proof of the asymptotic claims.

### Compute-optimal and inference-aware sizing

Chinchilla-style scaling (Chapter 12) gives the compute-optimal split, about 20 tokens per parameter for $C\approx6ND$, minimizing training compute for a target loss. A model that will serve many tokens should be smaller and trained longer than compute-optimal. The total cost is $6ND_{\text{train}}+2ND_{\text{infer}}$, and for large $D_{\text{infer}}$ the optimum moves toward smaller $N$ (Sardana and Frankle, 2024). This is why Llama-class models are trained on hundreds or thousands of tokens per parameter. Repeated data has diminishing value: a few epochs over unique data are nearly as good as fresh data, and many epochs are not (Muennighoff et al., 2023).

### Data quality as efficiency

Deduplication (exact and near-duplicate removal with MinHash), quality filtering (classifier-based selection, heuristics, and perplexity filters), and mixture optimization (choosing domain weights, for example with small proxy models as in DoReMi) change the loss reached per training FLOP, often more than architectural changes do. Curriculum and annealing on high-quality data near the end of training (with the learning-rate decay) improve benchmark performance per FLOP. Contamination checks keep these gains honest (Chapter 37).

## Hardware-aware architecture search

Neural architecture search (NAS) automates the choice of layer types, widths, depths, and kernel sizes. Early methods trained thousands of candidates with reinforcement learning or evolution and were very expensive. Weight-sharing supernets (ENAS, and DARTS with a continuous relaxation of the choice among operations, $\bar o(x)=\sum_k\mathrm{softmax}(\alpha)_ko_k(x)$, optimized by gradient descent) cut the cost but can be unstable and biased toward parameter-free operations. **Hardware-aware NAS** (MnasNet, ProxylessNAS, FBNet) adds measured or predicted latency on the target device to the objective, for example maximizing accuracy times $(\text{latency}/T)^w$, because FLOPs correlate poorly with latency across operation types and devices. **Once-for-all** networks train one supernet whose subnetworks of different width, depth, and resolution all work, then select a subnetwork per device without retraining. Slimmable networks and Matryoshka representations (nested prefixes of embeddings or widths) serve similar goals. For LLMs, search has been less important than scaling well-understood blocks, but hardware-aware choices of shapes, head counts, and expert counts are routine.

## A cost model starts with units and a measured bottleneck

A parameter count, FLOP count, memory footprint and latency are different quantities. Parameters describe stored degrees of freedom; FLOPs describe arithmetic under a declared algorithm; bytes describe storage or transfers across a particular boundary; latency includes scheduling and waiting. An optimization can improve one while making another worse. Begin a hardware-aware design discussion by stating which quantity is constrained and how it will be measured.

### Deriving arithmetic intensity for a dense projection

For $A\in\mathbb R^{M\times K}$ and $W\in\mathbb R^{K\times N}$, the matrix product has approximately $2MKN$ FLOPs. An idealized transfer count that reads each input once and writes the output once is $b(MK+KN+MN)$ bytes at $b$ bytes per stored element. Its arithmetic intensity is the ratio of these quantities. Actual implementations may read operands repeatedly or avoid some transfers through caching and fusion, so name the memory boundary and assumptions.

For a small decode batch with $M=B$ and large projection dimensions, weight reads can dominate. The intensity then approaches $2B/b$ FLOPs per byte. In bf16 this is roughly $B$ FLOPs per byte. Increasing batch size can therefore turn a bandwidth-limited weight-matrix operation into a compute-limited one. It also increases queueing delay, activation storage and KV-cache demand. A throughput gain is not automatically a latency gain for an interactive request.

The roofline lower bound is

$$
t\ge\max\left(\frac{F}{P},\frac{Q}{W}\right),
$$

where $F$ is required arithmetic, $Q$ is transferred bytes, $P$ is attainable arithmetic throughput for that operation and $W$ is attainable bandwidth at the same boundary. Using advertised peak values produces an optimistic lower bound. Reaching it requires suitable tile occupancy, overlap, alignment and scheduling; the formula does not promise those conditions. Launch costs, communication and dependencies can add further exposed time.

### A numerical projection example

Suppose a hypothetical device sustains 100 TFLOP/s for the relevant matrix shapes and 1 TB/s at the relevant memory boundary. A bf16 projection with intensity one FLOP per byte cannot use that arithmetic rate: bandwidth allows at most about one TFLOP/s for its traffic pattern. If weight reuse raises intensity to 100, the two limits meet. These are decimal rates and an illustrative balanced-point calculation, not a benchmark of a particular accelerator.

A faster arithmetic unit would not accelerate the intensity-one case unless memory movement also changed. Quantizing weights can reduce bytes but introduces dequantization, scaling and potential quality costs. Fusing an elementwise chain can reduce intermediate transfers. Increasing batch size amortizes weights but not every request's independent KV reads. The same roofline reasoning points toward different interventions depending on which bytes dominate.

## Shape efficiency and semantic equivalence are separate tests

### Tiling and waves are a scheduling model

If output tiles have shape $m_t\times n_t$, the nominal tile count is $\lceil M/m_t\rceil\lceil N/n_t\rceil$. Under a simplified model with $R$ simultaneously resident tile slots, the number of waves is $\lceil\text{tiles}/R\rceil$. Last-wave occupancy and wasted edge elements can explain discontinuous timing changes near shape boundaries.

Real kernels can have several resident blocks per SM, variable tile sizes, split reductions and different scheduling strategies. Register pressure or shared-memory use changes $R$. The one-tile-per-SM model is an explanatory toy, not an exact universal model of GEMM time. Verify its prediction against a profiler before redesigning a model around one observed step change.

Padding a dimension can increase arithmetic while reducing time if it enables a better kernel. Conversely, a nominally aligned shape can be slower after choosing a different algorithm or exhausting a workspace budget. Benchmark the surrounding region of shapes with warmup, synchronization and a controlled allocator state. An isolated asynchronous timer around a GPU call measures enqueue time unless completion is synchronized correctly.

### Vocabulary padding changes the output support unless masked

Consider a model with $V$ equally scored valid tokens. Its uniform next-token loss is $\log V$. Add $r$ equally scored rows to the output head without masking them. The loss becomes $\log(V+r)$, an increase of $\log(1+r/V)$, even if no added row is ever a target. The output probability of every original token has decreased.

A shape-only optimization should preserve the declared vocabulary by excluding padded rows from normalization, output sampling and top-$k$/top-$p$ operations. The matrix multiplication may still compute padded rows for alignment, but the probability operator must treat them as invalid. If the extra rows are intentionally valid tokens, this is a model change and should be trained and evaluated as such. "They will learn small logits" is neither exact semantic equivalence nor a justification for ignoring them at initialization.

The same discipline applies to hidden-width padding. Adding channels can alter normalization denominators, attention head layout and parameterization. Zero-padding a vector before RMSNorm changes its mean square if the dimensional denominator changes. Prove equivalence of the entire computation, not just of one matrix product, or label the change as architectural.

## Useful-token throughput and independent-document packing

For document lengths $\ell_i$, padding a batch to its maximum has token utilization $\sum_i\ell_i/(B\max_i\ell_i)$. That measures the fraction of token slots containing data. Linear projections roughly follow token-slot count, but dense attention follows squared sequence lengths unless the kernel skips masked structure. A single utilization fraction is not an exact speedup prediction for the complete model.

For lengths $(1,1,2,8)$, padding uses 32 slots for 12 tokens. Fully dense per-sequence attention touches a nominal 256 score positions, whereas independent variable-length attention needs only $1+1+4+64=70$ before any causal reduction. Concatenating all 12 tokens into one materialized square attention problem uses 144 score positions even if a mask blocks cross-document edges. A kernel that exploits independent segments can save more work than merely representing the same mask densely.

Packing must preserve the intended objective. Boundary loss masks, document identity, EOS placement and positions determine which examples are trained. If an implementation changes these while reporting a useful-token gain, the quality comparison includes a data-objective change. With loss tokens rather than input tokens as the numerator, prompt-only regions in instruction tuning require a separate utilization definition.

![More useful token slots do not necessarily imply the same reduction in dense attention work.](../diagrams/llm-packing-cost.pdf)

## Recomputing, fusing and overlapping without changing the claim

Activation checkpointing trades stored activations for repeated forward work during backward. If a checkpointed block is stochastic, recomputation must reproduce the relevant random choices or deliberately define another training rule. Measuring fewer allocated bytes does not establish an unchanged gradient. Compare the update or gradient against a small deterministic reference, and separately report added arithmetic and elapsed time.

Fusion can eliminate intermediate materializations and launches, but is constrained by register capacity, shared memory, data dependencies and parallelism. A fused kernel can become slower if its larger working set reduces occupancy or creates spills. A good explanation predicts which intermediate bytes were removed and which local resources became more demanding. "Fusion is always faster" is not a hardware principle.

Overlap reduces exposed time only when independent work exists and resources allow concurrent progress. If a 30 ms transfer is entirely hidden inside 80 ms of computation, step time can remain 80 ms; launching it after 70 ms exposes 20 ms. If communication and compute compete for the same memory bandwidth, assuming perfect overlap can be optimistic. Chapter 43 treats the dependency graph; this chapter emphasizes that an overlap claim needs a trace, not only two separately measured durations.

Compilation, autotuning and graph capture also have setup costs. For a short job, steady-state speedup can be outweighed by compilation or capture time. Report both time to first useful result and amortized throughput when they matter. A benchmark that excludes warmup is a statement about a warmed system, not automatically about a one-off training run.

## Statistical efficiency: derive the scaling trade-off

### Compute-optimal allocation under a stated loss model

Let the fitted loss model be $L=E+aN^{-\alpha}+bD^{-\beta}$, with parameter count $N$, training tokens $D$, positive coefficients and a fixed data/task family. Under training compute $C=6ND$, substitute $D=C/(6N)$ and differentiate with respect to $N$. The stationary condition is

$$
\alpha aN^{-\alpha}=\beta bD^{-\beta}.
$$

Solving gives

$$
N_*^{\alpha+\beta}=\frac{\alpha a}{\beta b}\left(\frac C6\right)^\beta,
\qquad
N_*\propto C^{\beta/(\alpha+\beta)},\quad
D_*\propto C^{\alpha/(\alpha+\beta)}.
$$

An approximately fixed token-to-parameter ratio arises only under suitable fitted exponents and scales. A particular "tokens per parameter" rule is an empirical fit, not an architecture-independent mathematical constant. Data reuse, tokenizer, domain, optimizer, context length and the chosen loss family can alter the fitted relationship. Extrapolating far outside observed scales adds uncertainty that a precise power-law equation does not remove.

The optimum here minimizes loss under a *training-compute* budget and this simplified compute model. It does not include deployment latency, inference demand, hardware-dependent utilization or memory feasibility. If one architecture uses arithmetic more efficiently, equal theoretical $C$ can correspond to different elapsed-time and monetary budgets. Match the decision's actual resource constraint.

### Why inference demand can favor a smaller model

At a fixed quality target, let $g(N)$ be the minimum training cost needed to reach it for a model of size $N$, including the required amount of data. Add inference demand $Q$ with simplified cost $2NQ$. The total objective is $g(N)+2NQ$ over a fixed feasible set. Suppose $N_1$ and $N_2$ are global minimizers for demands $Q_1<Q_2$. Optimality gives

$$
g(N_1)+2N_1Q_1\le g(N_2)+2N_2Q_1,
$$

$$
g(N_2)+2N_2Q_2\le g(N_1)+2N_1Q_2.
$$

Adding cancels the training terms and implies $(Q_2-Q_1)(N_2-N_1)\le0$. Hence the optimal size cannot increase as inference demand increases in this model. The proof does not require differentiability or a convex training-cost curve, but does require the same feasible set, the linear per-token inference model and actual global optima.

Real serving costs depend on batch, topology, quantization, KV length and quality requirements. Demand can change the efficient batching regime, so $2NQ$ is only a useful abstraction. The result motivates evaluating smaller longer-trained candidates; it does not prove that every deployed system should choose the smallest model or that a given small model can reach the required quality at all.

## Hyperparameter transfer requires a parameterization contract

### Why initialization and update scales are different

For $h=Wx$ with width $n$ and independent centered initialized weights, a variance of order $1/n$ keeps the initial activation variance of order one when input coordinates are order one. A learned update is not an independent random matrix: gradient outer products are correlated with the same input. Aligned update terms can add linearly in $n$ rather than cancel like a random walk. An initialization argument therefore does not determine the correct learning-rate scaling by itself.

For an illustrative Adam-scaled hidden matrix, coordinate updates can have magnitude of order the learning rate once gradient normalization is active. Summing aligned updates over $n$ inputs motivates an inverse-width learning-rate factor for that class of parameters. Input weights with fixed fan-in and output/readout parameters play different roles. A maximal-update parameterization specifies these roles, initialization, multipliers and optimizer scaling together; it is not merely a one-line global learning-rate formula.

The effect of rescaling parameters also depends on the optimizer. Under a positive constant gradient rescaling, Adam's first moment and square root of its second moment rescale together, but its epsilon term breaks exact cancellation. Weight decay, gradient clipping, warmup and finite-width transients can break simplified equivalences as well. A readout multiplier and a rescaled stored weight can have the same initialized forward function but different updates if their learning rates are not transformed consistently.

### What a transfer experiment should measure

Tune on several small widths, not just one proxy, and test whether the same normalized hyperparameter region remains useful at held-out larger widths. Inspect activation and update scales by layer and role. Keep task, data preprocessing, depth, optimizer conventions and evaluation protocol fixed for a width-transfer claim. A transfer across depth, context length or batch size requires additional reasoning and evidence.

The toy laboratory demonstrates one finite MLP convention; it is not a theorem about every Transformer, optimizer or scale. A failed transfer should first prompt checks of parameter roles, tied weights, readout scaling, normalization and optimizer epsilon, before concluding that the theory is false or that an arbitrary new schedule proves it. Conversely, a single successful run is weak evidence that a full large-model tuning procedure has been reproduced.

## Time to quality and a controlled engineering comparison

Suppose candidate A performs ten percent fewer FLOPs per step but needs twenty percent more steps to reach the same validated loss. Even at identical achieved FLOP/s, total useful arithmetic is $0.9\cdot1.2=1.08$ times the baseline. A per-step benchmark alone would recommend the wrong candidate. Include setup cost, data loading, checkpoint/recovery time, evaluation overhead and the observed probability of failed runs when they materially affect the resource budget.

A robust comparison freezes the dataset and split, defines a target quality with uncertainty, measures cost to that target over appropriate seeds, and reports operational constraints. If no candidate reaches the target, do not extrapolate a time-to-target number from an early loss trend without labeling the extrapolation. Pareto comparisons over quality, cost and latency are often more informative than inventing a single weighted score with unexplained coefficients.

Finally keep historical measurements separate from the current environment. A correctness rerun on CPU can validate an algebraic identity or a data-layout test. It does not refresh a GPU throughput benchmark. The new checks below are analytic and numerical examples; original hardware timings elsewhere in the chapter retain their recorded provenance.

### Executable efficiency and allocation checks

```python
# LLM-core derivation checks: support-preserving padding and constrained allocation.
def efficiency_derivation_checks():
    import numpy as np
    lengths = np.array([1,1,2,8])
    assert lengths.sum() == 12 and len(lengths)*lengths.max() == 32
    assert (lengths**2).sum() == 70 and len(lengths)*lengths.max()**2 == 256
    V,pad = 3,1
    assert np.isclose(np.log(V+pad)-np.log(V),np.log(1+pad/V))
    # Direct one-dimensional search checks the stationary allocation formula.
    a,b,alpha,beta,C = 2.,3.,.5,.75,600.
    expected = ((alpha*a/(beta*b))*(C/6)**beta)**(1/(alpha+beta))
    sizes = np.geomspace(expected/20,expected*20,20001)
    data = C/(6*sizes)
    loss = a*sizes**(-alpha)+b*data**(-beta)
    assert abs(np.log(sizes[np.argmin(loss)]/expected)) < 1e-3
    # Enumerate a fixed feasible set: greater linear inference demand favors smaller N.
    feasible = np.arange(1.,101.)
    training = 10000/feasible + feasible**2
    opt = [feasible[np.argmin(training+2*feasible*q)] for q in [0,10,100]]
    assert opt[0] >= opt[1] >= opt[2]
    assert np.isclose(.9*1.2,1.08)
    print('Efficiency: allocation optimum',expected,'inference-aware optima',opt,
          'useful slot fraction',lengths.sum()/(len(lengths)*lengths.max()))
efficiency_derivation_checks()
```

## Theory in depth: rooflines across the memory hierarchy, layer cost models and width-independent training

The roofline above uses one memory boundary and one operator. Expert questions go further: which level of the memory hierarchy limits a kernel, how large a tile must be to reach the compute roof, how the time of a whole decoder layer divides among its operators in prefill and in decode, how depth and width trade latency at a fixed parameter count, where architectural alternatives cross over, why µP's learning-rate rule follows from a condition on spectral norms, and how energy follows the same arithmetic. This section derives each and tests the measurable ones on the CPU of the machine that built the book.

### The hierarchical roofline and the tile-size requirement

A kernel moves data across several boundaries: DRAM or HBM to the last-level cache, the cache to on-chip shared memory or registers. For each boundary $\ell$ with sustained bandwidth $\mathrm{BW}_\ell$, the kernel has its own arithmetic intensity $I_\ell=F/Q_\ell$, where $Q_\ell$ is the number of bytes that actually cross that boundary. Reuse in faster memory makes $Q_\ell$ smaller for outer boundaries than for inner ones. The attainable throughput is bounded by every level at once,

$$
\text{attainable FLOP/s}\le\min\Big(P,\ \min_\ell\mathrm{BW}_\ell\thinspace I_\ell\Big),
$$

so a kernel can be compute-bound with respect to HBM and still bandwidth-bound with respect to the cache or shared memory.

For a matrix product $C=AB$ with $A\in\mathbb R^{M\times K}$ and $B\in\mathbb R^{K\times N}$, consider computing $C$ in $T\times T$ output tiles held in a fast memory. Each tile needs a $T\times K$ panel of $A$ and a $K\times T$ panel of $B$, so the slow-memory traffic is about $\frac{MN}{T^2}\cdot2KT=2MNK/T$ elements, or $2MNKb/T$ bytes at $b$ bytes per element. With $2MNK$ FLOPs, the intensity at that boundary is

$$
I=\frac{T}{b}\ \text{FLOP/byte},
$$

independent of the matrix size once $M,N\gg T$. To reach the compute roof across a boundary with ridge point $P/\mathrm{BW}$, the tile must satisfy $T\ge b\thinspace P/\mathrm{BW}$, and the fast memory must hold the tile and its panels, about $3T^2b$ bytes when the reduction is also blocked by $T$. Hong and Kung (1981, cited from knowledge) prove that any schedule of the classical algorithm with fast memory of $S$ words moves $\Omega(MNK/\sqrt S)$ words, so square tiling is optimal up to a constant. For a nominal accelerator with 989 TFLOP/s and 3.35 TB/s (ridge 295 FLOP/byte) in bf16, $T\ge590$ and the working set is about 2.1 MB, more than one SM's shared memory: the HBM-level reuse must come from the large shared L2 cache and from many SMs reading the same panels, while each SM's own tile (limited by its shared memory) sets a smaller intensity at the L2 boundary. The arithmetic shows why GPU GEMM performance depends on L2 behaviour, tile shapes and the order in which thread blocks visit the output (swizzling), not only on HBM bandwidth.

### Laboratory: a measured roofline

The laboratory measures a roofline on the CPU with PyTorch at eight threads in float32: the throughput of a read-only reduction and a vector add over 256 MB, a matrix–vector product and GEMMs of four sizes, each the best of seven runs. The empirical roofs are the best bandwidth implied by the three memory-bound kernels and the best GEMM rate, as in empirical roofline tools; each kernel is then compared with the roofline at its intensity. It also measures single-thread read bandwidth for working sets of 0.25, 2, 16 and 256 MiB, which fall in the L2 cache, between caches, in the 30 MB L3 cache and in DRAM. The timings depend on the machine and its load; the numbers below are from one recorded run. The second part computes, analytically, the FLOPs, bytes and intensity of every operator of a Llama-like decoder layer and its time bound on the nominal accelerator for prefill and decode; the third compares depth and width at a fixed parameter count with a latency model whose per-layer costs are stated assumptions.

```python
# A roofline measured on this CPU, and a whole-layer roofline of a decoder layer on a nominal accelerator.
import time, numpy as np, torch

s46_threads = torch.get_num_threads(); torch.set_num_threads(8)
def s46_time(fn, reps=7):
    """Best of several runs: a roofline describes attainable, not typical, rates."""
    fn(); ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return float(np.min(ts))
s46_g = torch.Generator().manual_seed(4600)
# Hierarchical roofline: single-thread read bandwidth by working-set size (L2, L3, DRAM).
s46_n = 2 ** 26
s46_b = torch.rand(s46_n, generator=s46_g)
torch.set_num_threads(1); s46_levels = []
for s46_sz in (2 ** 16, 2 ** 19, 2 ** 22, 2 ** 26):
    x = s46_b[:s46_sz]; reps = max(1, 2 ** 26 // s46_sz)
    def rd():
        for _ in range(reps): x.sum()
    s46_levels.append((s46_sz * 4 / 2 ** 20, reps * 4 * s46_sz / s46_time(rd)))
torch.set_num_threads(8)
print("single-thread read bandwidth by working set: " + ", ".join(f"{mb:g} MiB {bw / 1e9:.0f} GB/s" for mb, bw in s46_levels))
assert s46_levels[0][1] > 2 * s46_levels[-1][1]
# Kernels at eight threads: a read-only reduction and a vector add over 256 MB, GEMV, and GEMMs.
s46_c = torch.rand(s46_n, generator=s46_g); s46_a = torch.empty(s46_n)
s46_M = torch.rand(8192, 8192, generator=s46_g); s46_v = torch.rand(8192, generator=s46_g)
s46_rows = [("reduction 2^26", 1 / 4, s46_n / s46_time(lambda: s46_b.sum())),
            ("vector add 2^26", 1 / 12, s46_n / s46_time(lambda: torch.add(s46_b, s46_c, out=s46_a))),
            ("GEMV 8192", 2 * 8192 ** 2 / (4 * (8192 ** 2 + 2 * 8192)), 2 * 8192 ** 2 / s46_time(lambda: s46_M @ s46_v))]
for s46_k in (32, 128, 512, 2048):
    X = torch.rand(s46_k, s46_k, generator=s46_g); Y = torch.rand(s46_k, s46_k, generator=s46_g)
    reps = max(2, int(2e8 / s46_k ** 3))
    def mm():
        for _ in range(reps): X @ Y
    s46_rows.append((f"GEMM {s46_k}", 2 * s46_k ** 3 / (12 * s46_k ** 2), reps * 2 * s46_k ** 3 / s46_time(mm)))
# Empirical roofs: the best observed bandwidth (memory-bound kernels) and the best observed GEMM rate.
s46_bw = max(f / I for name, I, f in s46_rows[:3]); s46_peak = max(f for name, I, f in s46_rows[3:])
print(f"empirical roofs: bandwidth {s46_bw / 1e9:.1f} GB/s, compute {s46_peak / 1e9:.0f} GFLOP/s, ridge {s46_peak / s46_bw:.1f} FLOP/byte (8 threads, float32)")
for s46_name, s46_I, s46_f in s46_rows:
    s46_pred = min(s46_peak, s46_bw * s46_I)
    print(f"{s46_name:16s} intensity {s46_I:8.3f} FLOP/B: measured {s46_f / 1e9:8.1f} GFLOP/s, roofline {s46_pred / 1e9:8.1f} ({s46_f / s46_pred:.0%})")
assert s46_rows[-1][2] > 10 * s46_rows[2][2]                   # large GEMM far above GEMV
del s46_M, s46_b, s46_c, s46_a
torch.set_num_threads(s46_threads)

# Whole-layer roofline of a Llama-like decoder layer (d 4096, 32 query heads, 8 KV heads of 128,
# SwiGLU 14336) in bf16 on a nominal accelerator with 989 TFLOP/s and 3.35 TB/s.
s46_F, s46_BWh, s46_bytes = 989e12, 3.35e12, 2
s46_d, s46_hq, s46_hkv, s46_dh, s46_ff = 4096, 32, 8, 128, 14336
def s46_layer_ops(tokens, ctx, batch):
    """(name, FLOPs, bytes) for one layer; tokens = new tokens per sequence, ctx = cached+new length."""
    T = tokens * batch; kv = s46_hkv * s46_dh
    ops = []
    def lin(name, din, dout):
        ops.append((name, 2 * T * din * dout, s46_bytes * (din * dout + T * (din + dout))))
    ops.append(("RMSNorm", 4 * T * s46_d, s46_bytes * 2 * T * s46_d))
    lin("QKV projection", s46_d, s46_d + 2 * kv)
    ops.append(("attention", 4 * batch * s46_hq * s46_dh * tokens * ctx * (0.5 if tokens > 1 else 1.0),
                s46_bytes * batch * (2 * ctx * kv + 2 * tokens * s46_d)))
    lin("output projection", s46_d, s46_d)
    ops.append(("residual + RMSNorm", 6 * T * s46_d, s46_bytes * 4 * T * s46_d))
    lin("gate+up projection", s46_d, 2 * s46_ff)
    ops.append(("SwiGLU", 4 * T * s46_ff, s46_bytes * 3 * T * s46_ff))
    lin("down projection", s46_ff, s46_d)
    ops.append(("residual add", T * s46_d, s46_bytes * 3 * T * s46_d))
    return ops
s46_ridge = s46_F / s46_BWh
for s46_label, s46_args in (("prefill 4096 tokens, batch 1", (4096, 4096, 1)), ("decode, batch 1, context 4096", (1, 4096, 1)),
                            ("decode, batch 64, context 4096", (1, 4096, 64))):
    ops = s46_layer_ops(*s46_args); tot = 0.0; mem_t = 0.0; lines = []
    for name, fl, by in ops:
        t = max(fl / s46_F, by / s46_BWh); tot += t
        if by / s46_BWh > fl / s46_F: mem_t += t
        lines.append(f"{name} {fl / by:.0f}")
    print(f"{s46_label}: layer time bound {tot * 1e6:.1f} us, memory-bound share {mem_t / tot:.0%}; intensities (FLOP/B): " + ", ".join(lines))
print(f"ridge of the nominal accelerator: {s46_ridge:.0f} FLOP/B")

# Depth vs width at fixed parameters: decode latency per token at batch 1 with 8-way tensor parallelism.
s46_P = 7e9
for s46_L in (16, 32, 64, 128):
    d = np.sqrt(s46_P / (12 * s46_L))
    weights = 2 * s46_P / 8 / s46_BWh                                    # weight read per GPU
    comm = s46_L * 2 * 15e-6                                             # two all-reduces per layer, 15 us each
    launch = s46_L * 12 * 4e-6                                           # ~12 kernels per layer, 4 us each
    print(f"L={s46_L:3d}, d={d:5.0f}: weight read {weights * 1e3:.2f} ms + all-reduce latency {comm * 1e3:.2f} ms "
          f"+ launch {launch * 1e3:.2f} ms = {(weights + comm + launch) * 1e3:.2f} ms per token")
# Where attention overtakes the projections (FLOPs per token per layer): 4 S d vs 24 d^2 for MHA, d = 4096.
print(f"attention FLOPs exceed projection FLOPs beyond context {24 * 4096 ** 2 / (4 * 4096):,.0f} tokens (MHA, d=4096, full context)")
```

**Measured results** (one recorded run on an Intel Core i9-12900KF with PyTorch 2.8 on CPU; rerunning changes the timings, and the compute roof varied by up to about 40% between runs because the operating system places threads on performance or efficiency cores). Single-thread read bandwidth was 110 GB/s for a 0.25 MiB working set, 82 GB/s at 2 MiB, 78 GB/s at 16 MiB and 25 GB/s at 256 MiB: the same kernel has a different ceiling at each level of the hierarchy. At eight threads the empirical roofs were 55.8 GB/s and 783 GFLOP/s, a ridge of 14.0 FLOP/byte. The reduction, the vector add and the matrix–vector product reached 99%, 94% and 100% of the bandwidth roof. The 2048 GEMM (intensity 341 at the DRAM boundary) defines the compute roof, but the 512, 128 and 32 GEMMs reached only 51%, 42% and 15% of the roofline, although the first two are well above the ridge. Intensity above the ridge is necessary, not sufficient: small problems do not give eight threads enough independent tiles to fill their vector units (the CPU analogue of wave quantization) and pay a fixed overhead per call. The analytic layer model gives a bound of 2,140.9 µs per layer for prefill of 4,096 tokens, 9% of it in memory-bound operators; 135.3 µs for decode at batch 1, entirely memory-bound; and 456.8 µs for decode at batch 64, still entirely memory-bound on the nominal accelerator.

### A roofline for a whole decoder layer

The laboratory's second part applies the roofline operator by operator. In prefill of 4,096 tokens, the four projections and attention have intensities between 1,365 and 1,911 FLOP/byte, far above the ridge of 295, while the normalizations, the SwiGLU activation and the residual additions have intensity about 1. The layer's time bound is dominated by the GEMMs, and the memory-bound operators take only a small share, which fusion (Chapter 39) removes. In decode at batch 1, every operator has intensity at most 4 and the layer is entirely memory-bound; its time is the time to read the layer's weights and its share of the cache. At batch 64 the projections reach an intensity of about 62, still below the ridge, so the layer remains memory-bound, and attention, whose intensity does not grow with batch because each sequence reads its own cache, becomes a larger share. The conclusions an interviewer looks for follow directly: prefill is a compute problem, decode a bandwidth problem; batching helps the projections but not attention; and quantizing weights helps decode only until cache reads dominate (Chapter 44).

### Depth, width and latency

At a fixed parameter count $P\approx12Ld^2$, a deeper model is narrower, $d=\sqrt{P/(12L)}$. In bandwidth-bound decode, the weight-read time $2P/(t\thinspace\mathrm{BW})$ on $t$ tensor-parallel devices does not depend on the shape, but every layer adds fixed latencies: two all-reduces under tensor parallelism and a dozen or so kernel launches unless they are captured in a graph. The per-token latency is therefore about $2P/(t\thinspace\mathrm{BW})+L(2\alpha_{\mathrm{AR}}+k\thinspace\alpha_{\mathrm{launch}})$, which grows linearly in depth. With the laboratory's assumed 15 µs per all-reduce and 12 launches of 4 µs per layer, a 7B model on eight devices goes from 1.77 ms per token at 16 layers to 10.51 ms at 128, while the weight read stays at 0.52 ms. In training, depth also lengthens pipeline stages and the critical path of backward. Quality per parameter pulls the other way at small scale: MobileLLM (Liu et al., 2024, abstract) reports that deep-and-thin architectures, with embedding sharing and grouped-query attention, give better accuracy for sub-billion-parameter models. The design decision therefore weighs a measured quality difference against a latency model of the target device.

### Where architectural alternatives cross over

Three crossovers recur. *Attention versus projections:* per token and layer, the projections of a standard multi-head layer cost about $24d^2$ FLOPs (QKV, output and a 4× MLP), and attention over a context of $S$ tokens about $4Sd$, so attention dominates the arithmetic only beyond $S\approx6d$, 24,576 tokens for $d=4096$; below that, a cheaper attention variant cannot reduce FLOPs much, although it may reduce cache bytes. *Cache bytes per token:* per layer in bf16, multi-head attention with 32 heads of 128 stores 16 KiB, grouped-query attention with 8 KV heads 4 KiB, and multi-head latent attention with a 512-dimensional latent plus a 64-dimensional decoupled RoPE key 1,152 bytes (Chapter 18 derives the latent form). In decode these bytes, not FLOPs, set the cost of long contexts. *Softmax versus linear attention:* a linear-attention or state-space head with head dimension $d_h$ costs about $4d_h^2$ FLOPs per token for its state update and readout, against about $4Sd_h$ for softmax attention at context $S$, so the FLOP crossover is near $S\approx d_h$; in practice chunked kernels, the cost of the projections and the quality difference decide (Chapter 19).

### Hyperparameter transfer from a spectral condition

The µP rules stated earlier can be derived from one requirement. For a linear map $h=Wx$ from fan-in $n_{\mathrm{in}}$ to fan-out $n_{\mathrm{out}}$, with input coordinates of order one, $\Vert x\Vert_2\approx\sqrt{n_{\mathrm{in}}}$, feature learning at every width requires the output and its change after an update to have coordinates of order one: $\Vert h\Vert_2\approx\sqrt{n_{\mathrm{out}}}$ and $\Vert\Delta W\thinspace x\Vert_2\approx\sqrt{n_{\mathrm{out}}}$. Yang, Simon and Bernstein (2023, abstract) show this is achieved by scaling the spectral norms of the weights and of their updates as

$$
\Vert W\Vert_2\approx\Vert\Delta W\Vert_2\approx\sqrt{\frac{n_{\mathrm{out}}}{n_{\mathrm{in}}}}.
$$

The two halves are justified differently. A gradient update of one layer is a sum of outer products $\delta x^\top$ over the batch and is aligned with the inputs it will next see, so $\Vert\Delta Wx\Vert\approx\Vert\Delta W\Vert_2\Vert x\Vert$ (full alignment), which gives the condition on $\Delta W$. A random initial matrix with entries of variance $\sigma^2$ is not aligned with $x$, so $\Vert Wx\Vert\approx\sigma\sqrt{n_{\mathrm{out}}}\Vert x\Vert$, which gives the familiar $\sigma^2\propto1/n_{\mathrm{in}}$ for hidden layers. For Adam, early updates are close to sign matrices with entries $\pm\eta$; a rank-one sign matrix has spectral norm $\eta\sqrt{n_{\mathrm{in}}n_{\mathrm{out}}}$, so the condition requires $\eta\propto1/n_{\mathrm{in}}$. This gives µP's Adam rules: a width-independent learning rate for the input layer (fixed fan-in), $\eta\propto1/n$ for hidden layers, and $\eta\propto1/n$ for the readout, together with a readout initialization small enough that the output is not dominated by its random initial value. Under the standard parameterization with one learning rate, the hidden update's spectral norm grows linearly with width, so the change in hidden features grows with width and the optimal learning rate must shrink, the drift the earlier GPU sweep showed.

The derivation rests on the alignment assumption. Everett et al. (2024, abstract) measured the alignment in tens of thousands of models up to 26.8B parameters and found that prescriptions excluded by the full-alignment assumption often work better; they report that all parameterizations, not only µP, can transfer learning rates with the right per-layer rules, that a per-layer prescription for the standard parameterization outperformed µP, and that Adam's $\epsilon$ must be scaled with width to avoid gradient underflow. Depth adds its own condition: Depth-µP scales residual branches by $1/\sqrt L$ and transfers across depth for one-layer blocks, with limitations for deeper blocks such as Transformer layers (Tensor Programs VI, abstract). u-µP combines µP with unit scaling so that default values are near-optimal and FP8 training works (abstract). Muon, an optimizer that orthogonalizes each matrix update, controls the update's spectral norm directly; Liu et al. (2025, abstract) report that, with weight decay and an adjusted per-parameter update scale, it reaches about twice AdamW's computational efficiency in their scaling experiments.

### Laboratory: a coordinate check

The standard diagnostic for a parameterization is a coordinate check: train for a few steps at several widths and measure how much internal activations move. The laboratory trains a two-hidden-layer ReLU network (input 16, widths 64 to 2,048, 256 examples) for three Adam steps at base learning rate $2^{-6}$ under the standard parameterization and under µP (hidden and readout learning rates scaled by $64/n$, readout initialized with standard deviation $1/n$), and reports the RMS of the second hidden layer at initialization, the RMS change of that layer and of the output, and the spectral norm of the update to the hidden weight matrix.

```python
# Coordinate check: how much do hidden activations and outputs move after a few Adam steps,
# as width grows, under the standard parameterization and under muP? (CPU, float64)
import math, torch
import torch.nn.functional as F

def s46_coord_check(width, mup, steps=3, lr=2 ** -6, base=64, seed=4610):
    g = torch.Generator().manual_seed(seed)
    d_in, n = 16, 256
    X = torch.randn(n, d_in, generator=g, dtype=torch.float64); y = torch.randn(n, 1, generator=g, dtype=torch.float64)
    W1 = (torch.randn(d_in, width, generator=g, dtype=torch.float64) / math.sqrt(d_in)).requires_grad_()
    W2 = (torch.randn(width, width, generator=g, dtype=torch.float64) / math.sqrt(width)).requires_grad_()
    W3 = (torch.randn(width, 1, generator=g, dtype=torch.float64) * (1 / width if mup else 1 / math.sqrt(width))).requires_grad_()
    r = base / width if mup else 1.0
    opt = torch.optim.Adam([{"params": [W1], "lr": lr}, {"params": [W2, W3], "lr": lr * r}])
    def forward():
        h1 = F.relu(X @ W1); h2 = F.relu(h1 @ W2); return h2, h2 @ W3
    with torch.no_grad(): h0, out0 = forward(); W2_0 = W2.detach().clone()
    for _ in range(steps):
        opt.zero_grad(); h2, out = forward(); F.mse_loss(out, y).backward(); opt.step()
    with torch.no_grad():
        h, out1 = forward()
        dh = (h - h0).pow(2).mean().sqrt().item(); dout = (out1 - out0).pow(2).mean().sqrt().item()
        dW = torch.linalg.matrix_norm(W2 - W2_0, ord=2).item()           # spectral norm of the update (fan-in = fan-out)
    return h0.pow(2).mean().sqrt().item(), dh, dout, dW
s46_widths = (64, 128, 256, 512, 1024, 2048)
s46_cc = {}
for s46_mup in (False, True):
    rows = [s46_coord_check(w, s46_mup) for w in s46_widths]; s46_cc[s46_mup] = rows
    print(("muP" if s46_mup else "SP ") + " widths " + " ".join(f"{w:5d}" for w in s46_widths))
    for k, lab in enumerate(("RMS h (init)", "RMS delta h", "RMS delta out", "||delta W2||_2")):
        print(f"    {lab:15s} " + " ".join(f"{row[k]:5.3f}" for row in rows))
s46_growth = {m: s46_cc[m][-1][1] / s46_cc[m][0][1] for m in (False, True)}
print(f"growth of RMS delta h from width 64 to 2048: SP {s46_growth[False]:.1f}x, muP {s46_growth[True]:.2f}x")
assert s46_growth[False] > 5 * s46_growth[True]
```

**Measured results.** The RMS of the second hidden layer at initialization was between 0.452 and 0.508 at every width under both parameterizations, which share the hidden initialization. Under the standard parameterization, after three Adam steps the RMS change of that layer grew from 0.222 at width 64 to 1.668 at 1,024 and 1.529 at 2,048, the output change reached 16.832 at width 1,024, and the spectral norm of the hidden update grew from 0.920 to 49.830, a factor of 54 for a 32-fold increase in width, as the sign-matrix argument predicts to within the growth of the activations themselves. Under µP the RMS change stayed between 0.243 and 0.283, the output change between 0.156 and 0.191, and the update's spectral norm between 0.932 and 1.155. From width 64 to 2,048, the change in hidden features grew 6.9 times under SP and 1.01 times under µP. A coordinate check of this kind is cheap and catches parameterization bugs, such as a forgotten multiplier or a readout tied to the embedding, before any tuning; it does not show that the optimal learning rate transfers, which needs a sweep across widths.

### Energy is a roofline too

The energy of a kernel is approximately $E=F\thinspace e_{\mathrm{op}}+\sum_\ell Q_\ell\thinspace e_\ell$, with $e_{\mathrm{op}}$ the energy per arithmetic operation and $e_\ell$ the energy per byte moved across boundary $\ell$. Arithmetic dominates only when the intensity at each boundary exceeds $e_\ell/e_{\mathrm{op}}$, an *energy ridge* analogous to the time ridge. Horowitz's widely cited 45 nm estimates (ISSCC 2014, cited from knowledge) put a 32-bit floating-point multiply near 3.7 pJ and a 32-bit DRAM read near 640 pJ, or 160 pJ per byte, so the DRAM energy ridge was about 43 operations per byte. Current processes and HBM change the absolute values, and the exact ratio for a given accelerator should be measured or taken from its documentation, but data movement from off-chip memory remains far more expensive than arithmetic. A batch-1 decode step, with intensity near one, therefore spends most of its energy moving weights, and the levers that raise intensity (batching, weight quantization, keeping weights on chip) are energy levers as much as speed levers.

### Research state, 2024–2026

The theory of hyperparameter transfer moved from a single prescription to a family: the spectral condition gives an elementary derivation of µP, Everett et al. show that measured alignment and per-layer rules matter more than the choice of parameterization, u-µP removes most tuning and enables FP8, and Muon builds the spectral control into the optimizer. Compute-optimal sizing was reconciled: Porian et al. (2024, abstract) attribute the Kaplan–Chinchilla discrepancy to last-layer compute, warmup duration and scale-dependent optimizer tuning, and recover the Chinchilla law when these are corrected. Inference-aware and precision-aware sizing (Sardana and Frankle; Kumar et al., Chapter 45) push deployed models smaller, trained longer and possibly in lower precision. On the hardware side, the roofline remains the first model, but its practical use now includes several memory levels, communication links and energy. What remains open is a predictive model of end-to-end efficiency that combines these levels with scheduling, so that architecture choices can be ranked before training both variants.

## Implementation laboratory

The GPU sections of the following code ran on an RTX 3090 (82 SMs); without CUDA they are skipped, and only the packing simulation runs. It measures GEMM throughput around aligned and misaligned sizes, the effect of padding a 50,257-token vocabulary, a wave-quantization sweep, three Adam implementations, an eager versus compiled elementwise chain, packing efficiency, and learning-rate transfer across widths under the standard parameterization and µP.

```python
import torch, torch.nn as nn, torch.nn.functional as F, math, random, time
torch.manual_seed(0); dev = "cuda" if torch.cuda.is_available() else None
def bench(fn, it=20):
    for _ in range(3): fn()
    torch.cuda.synchronize(); s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record(); [fn() for _ in range(it)]; e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / it

if dev:  # GPU timing sections 1-4; the recorded numbers below are historical RTX 3090 results
    # 1. Alignment: N = 4096 vs 4095/4097, and vocabulary 50257 vs 50304 for the output layer.
    M, K = 8192, 4096
    for N in (4095, 4096, 4097):
        a, b = torch.randn(M, K, device=dev, dtype=torch.float16), torch.randn(K, N, device=dev, dtype=torch.float16)
        ms = bench(lambda: a @ b); print(f"GEMM {M}x{N}x{K}: {2 * M * N * K / ms / 1e9:.1f} TFLOP/s")
    h = torch.randn(8192, 768, device=dev, dtype=torch.float16)
    for V in (50257, 50304):
        Wv = torch.randn(768, V, device=dev, dtype=torch.float16)
        ms = bench(lambda: h @ Wv); print(f"output layer, vocab {V}: {ms:.3f} ms ({2 * 8192 * 768 * V / ms / 1e9:.1f} TFLOP/s)")

    # 2. Wave quantization: time vs number of 128x128 output tiles for a long-K GEMM.
    K2 = 16384
    for n_tiles in (80, 82, 84, 160, 164, 166):
        Mt = 128 * n_tiles // 2; a, b = torch.randn(Mt, K2, device=dev, dtype=torch.float16), torch.randn(K2, 256, device=dev, dtype=torch.float16)
        print(f"{n_tiles:4d} tiles of 128x128 (if that tile is chosen): {bench(lambda: a @ b):.3f} ms")

    # 3. Adam implementations on a model with many parameter tensors (memory-bound update).
    for count, side in ((200, 512), (2000, 64)):                                    # few large tensors vs many small ones
        params = [torch.randn(side, side, device=dev, requires_grad=True) for _ in range(count)]
        for p in params: p.grad = torch.randn_like(p)
        P = sum(p.numel() for p in params)
        for kw in ({"foreach": False}, {"foreach": True}, {"fused": True}):
            opt = torch.optim.Adam(params, lr=1e-3, **kw)
            ms = bench(opt.step); name = list(kw)[0] if kw.get(list(kw)[0]) else "for-loop"
            print(f"{count} tensors of {side}x{side}, Adam {name:8s}: {ms:.3f} ms, {28 * P / ms / 1e6:.0f} GB/s effective (28 bytes/param)")

    # 4. Eager vs compiled chain of elementwise operations (bias + GELU + dropout-free scale + residual).
    x, bias, res = torch.randn(8192, 4096, device=dev), torch.randn(4096, device=dev), torch.randn(8192, 4096, device=dev)
    def chain(x, bias, res): return F.gelu(x + bias) * 0.5 + res
    comp = torch.compile(chain)
    print(f"elementwise chain: eager {bench(lambda: chain(x, bias, res)):.3f} ms, compiled {bench(lambda: comp(x, bias, res)):.3f} ms")

else:
    print("GPU timing sections 1-4 skipped: no usable CUDA device")
# 5. Packing efficiency vs padding to the maximum (document lengths log-normal, context 2048).
random.seed(0); docs = [min(int(random.lognormvariate(5.5, 1.0)) + 1, 2048) for _ in range(5000)]
pad_eff = sum(docs) / (len(docs) * max(docs))
bins = []                                                                  # first-fit decreasing packing
for d in sorted(docs, reverse=True):
    for i, used in enumerate(bins):
        if used + d <= 2048: bins[i] += d; break
    else: bins.append(d)
print(f"padding efficiency {pad_eff:.1%}, first-fit-decreasing packing efficiency {sum(docs) / (2048 * len(bins)):.1%}")

if dev:  # section 6 trains on the GPU; its recorded numbers are historical
    # 6. Learning-rate transfer: 3-hidden-layer MLP regression, Adam, widths 64..1024, SP vs muP (base width 64).
    g = torch.Generator(device=dev).manual_seed(0)
    d_in, n_data = 32, 4096
    Xd = torch.randn(n_data, d_in, device=dev, generator=g); teacher = torch.randn(d_in, 1, device=dev, generator=g)
    Yd = torch.sin(Xd @ teacher) + 0.1 * torch.cos(3 * Xd[:, :1])
    def train(width, lr, mup, steps=300, base=64):
        torch.manual_seed(1)
        W_in = (torch.randn(d_in, width, device=dev) / math.sqrt(d_in)).requires_grad_()
        W_h = [(torch.randn(width, width, device=dev) / math.sqrt(width)).requires_grad_() for _ in range(2)]
        out_std = 1 / width if mup else 1 / math.sqrt(width)
        W_out = (torch.randn(width, 1, device=dev) * out_std).requires_grad_()
        r = base / width if mup else 1.0
        opt = torch.optim.Adam([{"params": [W_in], "lr": lr}, {"params": W_h + [W_out], "lr": lr * r}])
        for _ in range(steps):
            idx = torch.randint(0, n_data, (256,), device=dev)
            hdn = F.relu(Xd[idx] @ W_in)
            for Wh in W_h: hdn = F.relu(hdn @ Wh)
            loss = F.mse_loss(hdn @ W_out, Yd[idx]); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            hdn = F.relu(Xd @ W_in)
            for Wh in W_h: hdn = F.relu(hdn @ Wh)
            final = F.mse_loss(hdn @ W_out, Yd).item()
        return final if math.isfinite(final) else float("inf")
    lrs = [2 ** k for k in range(-14, -3)]
    for mup in (False, True):
        best = []
        for width in (64, 256, 1024):
            losses = [train(width, lr, mup) for lr in lrs]
            i = min(range(len(lrs)), key=lambda j: losses[j]); best.append((width, lrs[i], losses[i]))
        print(("muP" if mup else "SP ") + ": best lr per width " + ", ".join(f"w={w}: 2^{int(math.log2(l))} (loss {v:.4f})" for w, l, v in best))
else:
    print("GPU learning-rate sweep skipped: no usable CUDA device (see the CPU coordinate check above)")
```

**Measured results.** These are historical results from one run on the RTX 3090 with PyTorch 2.8; on a machine without CUDA the GPU sections are skipped and only the packing figures are reproduced. The $8192\times N\times4096$ FP16 GEMM ran at 65.2 TFLOP/s for $N=4096$, but 51.9 and 49.8 TFLOP/s for $N=4095$ and $4097$, so a one-element misalignment costs 20% to 24%. The GPT-2-sized output layer took 13.5 ms with 50,257 vocabulary entries and 9.75 ms with 50,304, which is 28% less time for 0.1% more entries. In the wave-quantization sweep with long reduction dimension, going from 82 to 84 nominal tiles raised the time from 0.647 to 0.794 ms (+23%), and from 164 to 166 tiles from 1.313 to 1.486 ms (+13%), while 80 and 82 tiles took about the same time. That is consistent with waves of 82 SMs. cuBLAS chooses its own tile shapes, so the "tile" counts are nominal. For 200 tensors of $512\times512$, the for-loop, foreach, and fused Adam steps took 5.5, 5.2, and 4.5 ms (in a separate run of the same code). For 2,000 tensors of $64\times64$, they took 48.4, 9.2, and 3.4 ms. Per-tensor launch overhead dominates with many small tensors, and multi-tensor and fused implementations remove most of it. Even the fused step reached only about 325 GB/s on large tensors, against 808 GB/s for a plain copy on the same GPU. The difference between the optimizer and the 28-bytes-per-parameter bound is a measured fact here, but its cause was not investigated. Compiling the bias–GELU–scale–residual chain reduced its time from 1.58 to 0.54 ms, close to the three-fold reduction in memory traffic expected from fusing four elementwise kernels into one. For log-normal document lengths with a 2,048-token context, padding to the longest document gave 19.0% efficiency, and first-fit-decreasing packing gave 99.9%. In the learning-rate sweep, the best learning rate under the standard parameterization moved from $2^{-8}$ at width 64 to $2^{-10}$ at 256 and $2^{-11}$ at 1,024, an eight-fold shift over a 16-fold width increase. Under µP it moved from $2^{-7}$ to $2^{-7}$ and $2^{-8}$, a two-fold shift, and µP reached lower loss at every width. This is one small regression task with one seed per configuration, and 300 steps. It illustrates the transfer property but is not a test of it, and the residual drift at width 1,024 may reflect the short training or the grid resolution.

## Interview questions with model answers

**"Why pad the vocabulary to a multiple of 64 or 128?"** The output projection is one of the largest GEMMs. Misaligned dimensions force slower kernels or partial tiles, so padding costs a few unused logits and buys measurable speed.

**"What is wave quantization?"** Output tiles are executed in waves of one tile per SM (or a few). A GEMM whose tile count slightly exceeds a multiple of the SM count needs an extra, nearly empty wave, which can almost double its time.

**"Explain µP in one minute."** It scales initialization, per-layer learning rates, and output multipliers with width so that activations and their updates stay of order one as width grows. Then the optimal learning rate does not drift with width, and a small proxy can be tuned and the settings transferred. For Adam, hidden and output learning rates scale as $1/\text{width}$, and the output is scaled down by $1/\text{width}$.

**"Why might a model with fewer FLOPs be slower?"** FLOPs ignore memory traffic, kernel efficiency, launch overhead, communication, and irregular shapes. Depthwise convolutions, attention variants with gathers, or dynamic token routing can have low FLOPs and poor hardware utilization.

**"How would you choose model size for a product that will serve trillions of tokens?"** Minimize total cost, training plus inference. Inference cost scales with $N$, so train a smaller model on more tokens than compute-optimal, subject to data availability and quality.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Efficiency questions reward candidates who estimate before optimizing: what fraction of time an optimization can affect, and where the bytes go.

**Q1 (math). "You make attention twice as fast. Attention was 30% of step time. What is the overall speedup?"** Amdahl's law: if a fraction $f$ of the time is accelerated by a factor $s$, the new time is $(1-f)+f/s$, so the speedup is $1/((1-f)+f/s)$. With $f=0.3$ and $s=2$, $1/(0.7+0.15)\approx1.18$; even an infinitely fast attention would give only $1/0.7\approx1.43$. The lesson for interviews is to profile first: measure the fraction of time each component takes at the target configuration (sequence length, batch size, parallelism), then estimate the ceiling of each candidate optimization. The attention fraction itself depends on sequence length (Chapter 16, Q2), so an optimization that matters at 32K tokens may be irrelevant at 2K. The same arithmetic applies to communication: hiding half of an exposed all-reduce that takes 20% of the step yields 11%, not 20%.

**Q2 (stats). "How much compute does padding waste, and what does packing recover?"** If sequences in a batch are padded to the longest one, the useful fraction is the mean length divided by the maximum length in the batch. With heavy-tailed length distributions, as in instruction data, a batch of 32 random sequences often has a maximum several times the mean, wasting most of the computation; in the laboratory's log-normal example the useful fraction is only 21%. Sorting or bucketing by length before batching recovers much of it at the cost of less random batches (fully sorting the laboratory's data gives essentially 100%, with batches of near-identical lengths); packing several sequences into fixed-length rows with block-diagonal attention masks (Chapter 35, Q6) recovers most of it while keeping batches random, 92% in the laboratory with naive greedy packing in random order and more with better bin-packing heuristics, and makes the number of tokens per step constant, which also stabilizes step time and the effective batch size in tokens. Variable-length attention kernels (FlashAttention's variable-length interface) avoid computing attention between packed sequences.

**Q3 (depth). "Why is data movement, not arithmetic, the main energy cost of ML hardware?"** Horowitz's widely cited estimates for a 45 nm process put a 32-bit floating-point multiply at a few picojoules, a read from a small on-chip SRAM at a few to tens of picojoules, and a read from off-chip DRAM at hundreds to over a thousand picojoules per 32-bit word: two to three orders of magnitude more than the arithmetic. Modern processes change the absolute numbers but not the ordering. Consequently energy efficiency, like speed for memory-bound kernels, depends on reusing data near the compute units: tiling, fusion, lower precision (fewer bytes per value), and keeping weights stationary in on-chip memory where possible, the principle behind systolic arrays and wafer-scale or SRAM-heavy accelerators. Architectural choices that reduce bytes moved per useful FLOP, such as grouped-query attention for decoding or larger batches, are therefore energy choices as well.

**Q4 (depth). "Which architectural choices make a model faster to serve at the same quality?"** Grouped-query or multi-query attention, and latent attention, shrink the KV cache and the bytes read per decoding step (Chapter 18, Q6); fewer, wider layers reduce sequential latency, since decoding latency scales with depth while width is parallel; sliding-window layers bound cache growth (Chapter 17, Q5); mixtures of experts reduce compute per token but increase memory and need large batches (Chapter 20, Q7); multi-token prediction heads enable self-speculative decoding; and vocabulary and hidden sizes chosen as multiples of the hardware tile sizes avoid waste (Chapter 38, Q4). Each choice should be compared at matched quality, which requires training both variants, because cheaper architectures often need more parameters or data to match. Training-compute-optimal models are not inference-optimal (Chapter 12, Q5), so the deployment volume should inform the architecture from the start.

**Q5 (depth). "What is adaptive computation, and why is it hard to make fast?"** Adaptive methods spend different amounts of compute on different inputs: early-exit networks stop at an intermediate layer when a classifier there is confident, mixture-of-depths routes only some tokens through each block, and speculative or cascaded systems try a small model first and fall back to a large one. The potential savings are large, since many tokens or inputs are easy. Making them fast is hard because hardware efficiency depends on uniform, batched work: tokens that exit early leave holes in the batch, and later layers still need their keys and values for attention (early-exited tokens must have their KV computed or approximated), so the realized speedup is often far below the FLOP reduction. Mixture-of-depths with a fixed capacity per block keeps shapes static, and cascades work well at the request level, where batching is easier, which is why request-level routing between models of different sizes is the most common form in production.


**Q6 (math). "Estimate the time of one decoder layer of an 8B Llama-like model in prefill and in decode on an H100, and say what limits each."** Count FLOPs and bytes per operator. With $d=4096$, 32 query and 8 KV heads of 128 and a SwiGLU width of 14,336, prefill of 4,096 tokens gives projection and attention intensities of 1,365 to 1,911 FLOP/byte, far above the ridge of about 295 for 989 TFLOP/s and 3.35 TB/s, so the layer takes at least about 2.1 ms, with only 9% of the bound in normalizations, activations and residual additions, which fusion removes. In decode at batch 1 every operator has intensity at most 4, so the layer is bound by reading its weights and cache, about 135 µs; at batch 64 the projections reach about 62 FLOP/byte and the layer is still memory-bound at about 457 µs, with attention's share growing because each sequence reads its own cache. The consequences are the standard ones: optimize prefill with better GEMMs and attention kernels, decode with fewer bytes (batching, weight and cache quantization, GQA or MLA).

**Q7 (depth). "Derive µP's learning-rate rule for Adam's hidden layers, and say how you would check an implementation."** Feature learning at every width needs $\Vert\Delta W\thinspace x\Vert\approx\sqrt{n_{\mathrm{out}}}$ for inputs with $\Vert x\Vert\approx\sqrt{n_{\mathrm{in}}}$. A gradient update is aligned with the inputs, so this is a condition on its spectral norm, $\Vert\Delta W\Vert_2\approx\sqrt{n_{\mathrm{out}}/n_{\mathrm{in}}}$. An early Adam update is close to a rank-one sign matrix with entries $\pm\eta$, whose spectral norm is $\eta\sqrt{n_{\mathrm{in}}n_{\mathrm{out}}}$, so $\eta\propto1/n_{\mathrm{in}}$: constant for the input layer, $1/n$ for hidden and readout layers. Check it with a coordinate check: train a few steps at several widths and plot the RMS change of each layer's activations and the update's spectral norm; under a correct µP they stay flat with width, while under the standard parameterization the laboratory's hidden-update norm grew from 0.920 to 49.830 between widths 64 and 2,048. Then confirm transfer with a learning-rate sweep at two or three widths. Everett et al. (2024) caution that the full-alignment assumption is not always accurate and that per-layer rules for the standard parameterization can transfer as well.

```python
# Checks for the interview answers of this section.
import numpy as np
rng = np.random.default_rng(0)

# Q1: Amdahl's law.
amdahl = lambda f, s: 1 / ((1 - f) + f / s)
print("Q1 speedup f=0.3, s=2:", round(amdahl(0.3, 2), 3), " s=inf:", round(1 / 0.7, 3), " hiding half of a 20% all-reduce:", round(amdahl(0.2, 2), 3))

# Q2: useful fraction with padding to the batch maximum vs packing.
lens = np.minimum(rng.lognormal(6, 0.9, 32 * 2000).astype(int) + 1, 8192).reshape(2000, 32)
pad_useful = lens.sum() / (lens.max(1) * 32).sum()
sorted_l = np.sort(lens.ravel()).reshape(2000, 32); bucket_useful = sorted_l.sum() / (sorted_l.max(1) * 32).sum()
row = 8192; flat = rng.permutation(lens.ravel()); rows, cur = [], 0     # greedy packing into fixed-length rows
for L in flat:
    if cur + L > row: rows.append(cur); cur = 0
    cur += L
pack_useful = np.sum(rows) / (len(rows) * row)
print(f"Q2 useful fraction: padding {pad_useful:.2f}, length bucketing {bucket_useful:.2f}, greedy packing {pack_useful:.2f}")
```

## Exercises

**Exercise 46.1.** A GEMM uses $128\times256$ tiles on a GPU with 132 SMs and one tile per SM. How many waves are needed for $M=8192$ and $N=4352$, and what is the efficiency of the last wave?

*Solution.* There are $64\times17=1088$ tiles. Since $1088/132=8.24$, 9 waves are needed. The last wave runs 32 tiles on 132 SMs, 24% busy, and overall utilization is $1088/(9\cdot132)=91.6\%$.

**Exercise 46.2.** Under µP with Adam and base width 256 with learning rate $\eta$, what learning rate do hidden layers get at width 4096?

*Solution.* $\eta\cdot256/4096=\eta/16$. Input-layer weights keep $\eta$.

**Exercise 46.3.** Estimate the time of a fused Adam step for a 1B-parameter model with FP32 states on a GPU with 2 TB/s.

*Solution.* About $28\times10^9$ bytes $/\thinspace 2\times10^{12}$ B/s $=14$ ms, which is small compared with the forward and backward passes of a large batch, but not negligible for small batches.

**Exercise 46.4.** Show that the total-cost-optimal model size is smaller than the training-compute-optimal one when inference demand is positive.

*Solution.* At fixed target loss, the training-optimal $(N,D)$ minimizes $6ND$ along the iso-loss curve. Adding $2ND_{\text{infer}}$, which is increasing in $N$, shifts the minimizer toward smaller $N$ and larger $D$ along the same curve, because the added term's derivative with respect to $N$ is positive.


**Exercise 46.5.** A GEMM in bf16 runs on a device with a ridge of 295 FLOP/byte at its HBM boundary. How large must square output tiles be for the HBM traffic not to limit it, and how much fast memory do they need?

*Solution.* The intensity of tiling with $T\times T$ tiles is $T/b$, so $T\ge2\cdot295=590$. The tile and its two panel blocks need about $3T^2b\approx2.1$ MB, more than one SM's shared memory, so the reuse at the HBM boundary must come from the shared L2 cache and from many thread blocks reading the same panels.

**Exercise 46.6.** Show that the matrix $\eta\thinspace\mathrm{sign}(u)\mathrm{sign}(v)^\top$ with $u\in\mathbb R^{n_{\mathrm{out}}}$ and $v\in\mathbb R^{n_{\mathrm{in}}}$ has spectral norm $\eta\sqrt{n_{\mathrm{in}}n_{\mathrm{out}}}$.

*Solution.* It is the rank-one matrix $\eta ab^\top$ with $a=\mathrm{sign}(u)$ and $b=\mathrm{sign}(v)$, whose only nonzero singular value is $\eta\Vert a\Vert\Vert b\Vert=\eta\sqrt{n_{\mathrm{out}}}\sqrt{n_{\mathrm{in}}}$.

**Exercise 46.7.** With 3.7 pJ per operation and 160 pJ per byte from DRAM, what fraction of the energy of a kernel with intensity 1 FLOP/byte goes to data movement?

*Solution.* Per byte, $160/(160+3.7)\approx97.7\%$. The energy ridge is $160/3.7\approx43$ operations per byte; below it, data movement dominates the energy as it dominates the time below the time ridge.

## Fundamentals and follow-up

### Roofline reasoning

**Fundamentals.** A chip can transfer 100 GB/s and perform 500 GFLOP/s. A workload does 2 floating-point operations per byte transferred. What upper bound comes from memory bandwidth?

**Follow-up.** An improved implementation doubles arithmetic intensity while keeping the needed operations fixed. Compute the new roofline and explain the limit of the predicted speedup.

### Worked solutions

**Fundamentals.** The transfer rate can supply $100\cdot2=200$ GFLOP/s, assuming compatible unit prefixes. This is below the stated compute limit.

**Follow-up.** Four operations per byte give a bandwidth ceiling of 400 GFLOP/s. The roofline is the smaller of this and 500, namely 400. Comparing ceilings suggests a factor of two only if the implementations operate close to their respective bandwidth ceilings. Occupancy, synchronization or launch overhead can dominate the measured result.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Deep Learning (Fall 2026)](source:C02); [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

For the theory sections: Williams, Waterman and Patterson, "Roofline" (*CACM*, 2009); Hong and Kung, "I/O complexity: the red-blue pebble game" (STOC 1981); Ivanov et al., "Data movement is all you need" ([arXiv:2007.00072](https://arxiv.org/abs/2007.00072)); Yang, Simon and Bernstein, "A spectral condition for feature learning" ([2310.17813](https://arxiv.org/abs/2310.17813)); Everett et al., "Scaling exponents across parameterizations and optimizers" ([2407.05872](https://arxiv.org/abs/2407.05872)); Blake et al., "u-µP" ([2407.17465](https://arxiv.org/abs/2407.17465)); Liu et al., "Muon is scalable for LLM training" ([2502.16982](https://arxiv.org/abs/2502.16982)); Porian et al. ([2406.19146](https://arxiv.org/abs/2406.19146)); Liu et al., "MobileLLM" ([2402.14905](https://arxiv.org/abs/2402.14905)); Horowitz, "Computing's energy problem" (ISSCC 2014).

NVIDIA, "Matrix multiplication background user's guide" and "Deep learning performance guide", cover tile and wave quantization and alignment. Yang et al., "Tensor Programs V: Tuning large neural networks via zero-shot hyperparameter transfer" (2021), introduces µP, and Yang et al., "Tensor Programs VI" (2023), covers depth. Hoffmann et al., "Training compute-optimal large language models" (2022). Sardana and Frankle, "Beyond Chinchilla-optimal" (2024). Muennighoff et al., "Scaling data-constrained language models" (2023). Xie et al., "DoReMi" (2023). Liu, Simonyan, and Yang, "DARTS" (2019). Tan et al., "MnasNet" (2019). Cai et al., "Once-for-all" (2020). Raposo et al., "Mixture-of-depths" (2024). Background on optimization is in [Algorithms for Optimization](source:B06), and on scaling and generalization in Chapter 12.
