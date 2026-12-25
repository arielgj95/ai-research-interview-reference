# Training efficiency and hardware-aware model design

An architecture with fewer arithmetic operations can still run more slowly if its matrix shapes leave much of the hardware idle. A faster training step can also be a poor trade if the model needs many more steps to reach the same loss. This chapter works through both questions. We start by counting how a matrix product fills the device, then use measured speed and held-out loss to compare training choices.

## Shapes and the hardware

### Tile and wave quantization

For a matrix product $C=AB$ with $A$ of shape $M\times K$ and $B$ of shape $K\times N$, the output has $M$ rows and $N$ columns. A GPU kernel can assign each thread block a rectangular region of that output. With tile sizes $T_M$ and $T_N$, it needs $\lceil M/T_M\rceil$ tiles vertically and $\lceil N/T_N\rceil$ horizontally. Every tile covers a subset of the output even though its dot products all reduce over the same inner dimension $K$.

Suppose $N=4097$ and $T_N=128$. The first 32 tile columns cover 4096 useful columns. The final tile column covers one useful column and up to 127 inactive positions. If it takes the same work as a full tile, the scheduled width is $33\cdot128=4224$ and the useful fraction is $`4097/4224\approx97.0\%`$. This is a simple upper estimate of wasted arithmetic. A kernel may use masks, a specialized edge tile, or a different tile shape, so the exact runtime effect must be measured.

A separate effect comes from how many blocks the GPU can run at once. In an idealized device with $108$ execution units and capacity for one tile per unit at a time, $108$ equal-duration tiles occupy one full wave. A grid with $109$ tiles needs a second wave in which just one unit has work. If both waves take the same time, only $`109/(2\cdot108)\approx50.5\%`$ of tile slots are useful. A real device may have more than one block resident per unit and an edge tile may take a different time. Use this model to identify a shape worth benchmarking. Splitting the inner dimension across several blocks can fill more slots, but their partial products have to be combined afterward.

**Alignment.** A kernel library may offer a faster path when rows and reduction dimensions meet particular alignment rules. For FP16, 16 bytes corresponds to eight elements. Larger multiples can help on some kernels and devices, but round numbers alone do not tell you which kernel will run. For example, rounding a vocabulary of 50,257 up to 50,304 makes the row count a multiple of 128 and adds 47 storage rows. The historical benchmark later in the chapter times both shapes. For a shape-only experiment, keep those rows invalid in the normalization and sampling as well as in the training targets. [NVIDIA, Matrix Multiplication Performance Guide, §3–4](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/).

**Head dimension and attention.** Attention kernels are often specialized for certain head widths. A width may be supported but use a different kernel, register allocation or tile size. When comparing head counts, hold the model width, context and attention mask fixed wherever the design permits. Measure bytes and arithmetic as well as elapsed time, because increasing the number of query heads need not increase the number of stored key–value heads.

### Depth, width, and the critical path

At a fixed parameter count, a wider, shallower model may use larger matrix products and fewer sequential layer boundaries. Larger products can improve device utilization, and fewer layers can reduce collective launches when each layer uses the same communication pattern. Wider layers also change activation sizes, and a shallow stack can leave fewer places to divide pipeline stages. A deeper and narrower model may be slightly better per parameter at some scales, but it runs less efficiently. Small models are often limited by kernel-launch overhead and memory-bound operations rather than GEMMs. Architecture comparisons should therefore report wall-clock time to a target loss on the target hardware, not FLOPs or parameters alone.

### Choosing efficient components

Many architectural choices are efficiency decisions that are presented as modelling decisions. Grouped-query attention and multi-head latent attention reduce the KV cache and decode bandwidth with little quality loss (Chapter 18). SwiGLU MLPs add a third projection but improve quality per FLOP. Mixture-of-experts layers increase parameters per FLOP at the cost of communication, memory, and load balancing (Chapter 20). Linear-attention and state-space layers (Chapter 19) change the asymptotics for long sequences, but are only worthwhile when the sequence length is large enough for attention's quadratic cost to dominate and when kernels for them are efficient. Removing biases, tying embeddings, and using RMSNorm instead of LayerNorm are small savings. Token-level dynamic computation, such as mixture-of-depths routing (only some tokens pass through a block), early exit, and token merging for vision, saves FLOPs but produces irregular shapes that are hard to batch efficiently. A good interview answer names the bottleneck (compute, memory capacity, memory bandwidth, communication, or latency), shows the arithmetic, and then picks components accordingly.

## Software efficiency

**Fused optimizers.** A naive Adam step loops over parameters in Python and launches several elementwise kernels per tensor. A model with hundreds of parameter tensors then pays thousands of launches per step, each reading and writing the same states. PyTorch's `foreach` implementation batches the operations across tensors (multi-tensor apply), and `fused=True` implements the whole update in one kernel per group of tensors. The optimizer step is memory-bound: it reads the parameter, gradient, $m$, and $v$ and writes three of them, about 28 bytes per parameter in FP32. The bandwidth bound $28P/\text{BW}$ is therefore the target, and fusion removes the launch overhead and repeated passes that keep unfused implementations far from it (the laboratory shows how far each implementation remains from it on one GPU).

**Compilation and graphs.** `torch.compile` fuses chains of elementwise and reduction operations into generated Triton kernels and reduces Python overhead (Chapters 39 and 47). CUDA graphs remove launch overhead for static shapes. Both help most for small models, small batches, and memory-bound operations, and least for large GEMM-dominated steps.

**Sequence packing.** Padding variable-length documents to the maximum length wastes compute on pad tokens. Packing concatenates documents into fixed-length sequences, with attention masks that block attention across document boundaries (variable-length FlashAttention kernels with cumulative offsets) and commonly with positions reset at each document. The mask, not the reset alone, isolates documents. Packing efficiency, the fraction of non-pad tokens, approaches 100% with good bin-packing, compared with often below 50% for padding to the maximum. Without boundary masks, packing lets documents attend to unrelated previous documents. Some pretraining pipelines intentionally permit such cross-document conditioning, but this is a different objective and must not be assumed harmless for independent-example training or evaluation.

**Data loading.** The input pipeline must never stall the GPU: tokenize offline, use enough worker processes, pin host memory for asynchronous copies, and prefetch (Chapter 43).

## Statistical efficiency

### Hyperparameter transfer with µP

A large training run is an expensive place to search for a learning rate. One approach is to run the search on narrower networks built with a parameterization designed to keep their feature updates comparable as width changes. This is the idea behind maximal update parameterization, written $\mu\text{P}$, and the tuning procedure called $\mu\text{Transfer}$. A *parameterization* here includes the distributions used to initialize each kind of weight, any explicit multipliers in the forward pass, and the optimizer settings for each kind of weight. Changing just one of these can move the training run to a different convention.

It helps to see why initialization and updates scale differently. Consider one row in a hidden layer with $n$ inputs, $h_i=\sum_j W_{ij}x_j$. If the initialized weights are independent, centered and have variance $\sigma^2$, then for fixed $x$, $\mathop{\mathrm{Var}}\nolimits (h_i\mid x)=\sigma^2\sum_j x_j^2$. If the features have typical magnitude one, the sum is of order $n$, so variance proportional to $1/n$ keeps the initial output scale bounded. Updates are made from the data. In a one-example, one-row toy problem, each gradient entry is the backpropagated scalar times $x_j$. An Adam step with negligible epsilon can make those coordinate updates have nearly the same magnitude and signs aligned with $x_j$ (up to a common sign). Their effect on the same row of activations then has magnitude roughly $\eta\sum_j|x_j|$, of order $\eta n$. An inverse-width learning rate keeps that example's update of order one. Real batches need not align this way. The argument motivates the hidden-matrix rule without claiming that every layer, batch or optimizer has the same scaling.

The laboratory uses a concrete *effective-weight* convention for Adam: a fixed learning rate for the input matrix with fixed fan-in, and a learning rate multiplied by $n_0/n$ for its hidden and readout matrices, where $n_0$ is the base width. The readout is initialized with standard deviation $1/n$. An implementation using an explicit forward readout multiplier can encode a related convention through different stored weights and learning rates. To compare the implementations, track the effective weights and their updates. Width-transfer claims also need their own evidence when depth, batch size or regularization changes. [Yang et al., Tensor Programs V, §3 and Appendix J](https://arxiv.org/abs/2203.03466).

### Compute-optimal and inference-aware sizing

Chinchilla-style scaling (Chapter 12) gives the compute-optimal split, about 20 tokens per parameter for $C\approx6ND$, minimizing training compute for a target loss. A model that will serve many tokens should be smaller and trained longer than compute-optimal. The total cost is $6ND_{\text{train}}+2ND_{\text{infer}}$, and for large $D_{\text{infer}}$ the optimum moves toward smaller $N$ (Sardana and Frankle, 2024). This is why Llama-class models are trained on hundreds or thousands of tokens per parameter. Repeated data has diminishing value: a few epochs over unique data are nearly as good as fresh data, and many epochs are not (Muennighoff et al., 2023).

### Data quality as efficiency

Deduplication (exact and near-duplicate removal with MinHash), quality filtering (classifier-based selection, heuristics, and perplexity filters), and mixture optimization (choosing domain weights, for example with small proxy models as in DoReMi) change the loss reached per training FLOP, often more than architectural changes do. Curriculum and annealing on high-quality data near the end of training (with the learning-rate decay) improve benchmark performance per FLOP. Contamination checks keep these gains honest (Chapter 37).

## Hardware-aware architecture search

Neural architecture search (NAS) automates the choice of layer types, widths, depths, and kernel sizes. Early methods trained thousands of candidates with reinforcement learning or evolution and were very expensive. Weight-sharing supernets (ENAS, and DARTS with a continuous relaxation of the choice among operations, $`\bar o(x)=\sum_k\mathrm{softmax}(\alpha)_ko_k(x)`$, optimized by gradient descent) cut the cost but can be unstable and biased toward parameter-free operations. **Hardware-aware NAS** (MnasNet, ProxylessNAS, FBNet) adds measured or predicted latency on the target device to the objective, for example maximizing accuracy times $(\text{latency}/T)^w$, because FLOPs correlate poorly with latency across operation types and devices. **Once-for-all** networks train one supernet whose subnetworks of different width, depth, and resolution all work, then select a subnetwork per device without retraining. Slimmable networks and Matryoshka representations (nested prefixes of embeddings or widths) serve similar goals. For LLMs, search has been less important than scaling well-understood blocks, but hardware-aware choices of shapes, head counts, and expert counts are routine.

## A cost model starts with units and a measured bottleneck

A parameter count, FLOP count, memory footprint and latency are different quantities. Parameters describe stored degrees of freedom; FLOPs describe arithmetic under a declared algorithm; bytes describe storage or transfers across a particular boundary; latency includes scheduling and waiting. An optimization can improve one while making another worse. Begin a hardware-aware design discussion by stating which quantity is constrained and how it will be measured.

### Deriving arithmetic intensity for a dense projection

For $A\in\mathbb R^{M\times K}$ and $W\in\mathbb R^{K\times N}$, the matrix product has approximately $2MKN$ FLOPs. An idealized transfer count that reads each input once and writes the output once is $b(MK+KN+MN)$ bytes at $b$ bytes per stored element. Its arithmetic intensity is the ratio of these quantities. Actual implementations may read operands repeatedly or avoid some transfers through caching and fusion, so name the memory boundary and assumptions.

For a small decode batch with $M=B$ and large projection dimensions, weight reads can dominate. The intensity then approaches $2B/b$ FLOPs per byte. In bf16 this is roughly $B$ FLOPs per byte. Increasing batch size can therefore turn a bandwidth-limited weight-matrix operation into a compute-limited one. It also increases queueing delay, activation storage and KV-cache demand. A throughput gain is not automatically a latency gain for an interactive request.

The roofline lower bound is

```math
t\ge\max\left(\frac{F}{P},\frac{Q}{W}\right),
```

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

A shape-only optimization should preserve the declared vocabulary by excluding padded rows from normalization, output sampling and top-$`k`$/top-$`p`$ operations. The matrix multiplication may still compute padded rows for alignment, but the probability operator must treat them as invalid. If the extra rows are intentionally valid tokens, this is a model change and should be trained and evaluated as such. "They will learn small logits" is neither exact semantic equivalence nor a justification for ignoring them at initialization.

The same discipline applies to hidden-width padding. Adding channels can alter normalization denominators, attention head layout and parameterization. Zero-padding a vector before RMSNorm changes its mean square if the dimensional denominator changes. Prove equivalence of the entire computation, not just of one matrix product, or label the change as architectural.

## Useful-token throughput and independent-document packing

For document lengths $\ell_i$, padding a batch to its maximum has token utilization $\sum_i\ell_i/(B\max_i\ell_i)$. That measures the fraction of token slots containing data. Linear projections roughly follow token-slot count, but dense attention follows squared sequence lengths unless the kernel skips masked structure. A single utilization fraction is not an exact speedup prediction for the complete model.

For lengths $(1,1,2,8)$, padding uses 32 slots for 12 tokens. Fully dense per-sequence attention touches a nominal 256 score positions, whereas independent variable-length attention needs only $1+1+4+64=70$ before any causal reduction. Concatenating all 12 tokens into one materialized square attention problem uses 144 score positions even if a mask blocks cross-document edges. A kernel that exploits independent segments can save more work than merely representing the same mask densely.

To check whether packing preserves the training examples, write down the actual next-token targets. Take two independent documents, `[A, B, EOS]` and `[C, D, EOS]`, and use each document's last ordinary token to predict EOS. There are four supervised transitions: $A\to B$, $B\to\mathrm{EOS}$, $C\to D$ and $D\to\mathrm{EOS}$. The packed sequence has an additional adjacent pair, the first EOS followed by C. Give that position no target. Separately, a query may see keys from the same document at its own position or earlier positions. Reset positions to $0,1,2$ inside each document if that is how the standalone model sees them. A position reset cannot block an attention edge, and an attention mask cannot remove a cross-document training target.

With the same weights and no cross-example operation, the independent and packed computations should produce the same supervised logits and gradients. Compare sums of the individual token losses before dividing by the total supervised count. Two documents with different supervised counts need different weights in an average of document means. The laboratory uses unequal lengths, an explicit EOS target and an output row padded for alignment. It checks which logits can be sampled and compares the loss and both learned matrices' gradients with the independent computation. With stochastic layers, matching a training step also requires the same logical random draws.

**Practice.** For lengths $(1,1,2,8)$, how many query–key pairs survive exact independent causal attention? Position $j$ in a document (starting at 1) can read $j$ keys. The total is $1+1+(1+2)+(1+\cdots+8)=41$, against $12\cdot13/2=78$ without document boundaries in a single packed causal sequence. These are counts of legal pairs. The kernel's actual score calculations can be larger.

![More useful token slots do not necessarily imply the same reduction in dense attention work.](../diagrams/llm-packing-cost.svg)

## Recomputing, fusing and overlapping without changing the claim

Activation checkpointing trades stored activations for repeated forward work during backward. If a checkpointed block is stochastic, recomputation must reproduce the relevant random choices or deliberately define another training rule. Measuring fewer allocated bytes does not establish an unchanged gradient. Compare the update or gradient against a small deterministic reference, and separately report added arithmetic and elapsed time.

Fusion can eliminate intermediate materializations and launches, but is constrained by register capacity, shared memory, data dependencies and parallelism. A fused kernel can become slower if its larger working set reduces occupancy or creates spills. A good explanation predicts which intermediate bytes were removed and which local resources became more demanding. "Fusion is always faster" is not a hardware principle.

Overlap reduces exposed time only when independent work exists and resources allow concurrent progress. If a 30 ms transfer is entirely hidden inside 80 ms of computation, step time can remain 80 ms; launching it after 70 ms exposes 20 ms. If communication and compute compete for the same memory bandwidth, assuming perfect overlap can be optimistic. Chapter 43 treats the dependency graph; this chapter emphasizes that an overlap claim needs a trace, not only two separately measured durations.

Compilation, autotuning and graph capture also have setup costs. For a short job, steady-state speedup can be outweighed by compilation or capture time. Report both time to first useful result and amortized throughput when they matter. A benchmark that excludes warmup is a statement about a warmed system, not automatically about a one-off training run.

### Follow a fused bias, GELU, dropout and residual chain

Take $n$ BF16 entries in an activation tensor $x$ and a residual tensor $r$. Add a broadcast bias, apply GELU, multiply by a fixed dropout mask divided by its keep probability, then add $r$. With four separate forward kernels and full materialization at the boundary being counted, the first three steps each read and write $n$ activation elements, and the last reads two $n$-entry inputs and writes $n$ outputs. Ignoring the bias and mask traffic shared by both models, that is $9n$ BF16 element transfers, or $18n$ bytes. A fused forward can load $x$ and $r$, keep the intermediate values local and write the final result, for $3n$ elements or $6n$ bytes. At one million entries, the modeled reduction is 12 MB. If the intermediates stay in cache, the reduction at HBM can be smaller. Registers, spills, mask generation and the tensors needed later by backward can all change the result.

To compare gradients, take a fixed Boolean mask $m$ and keep probability $p$. For $z=x+b$, use $f(z)=z\Phi(z)$ for exact GELU. Given an incoming derivative $g$, the chain sends $g$ to $r$ and sends $g(m/p)(\Phi(z)+z\varphi(z))$ to $x$, where $\varphi$ is the standard normal density. Bias entries are shared across rows, so sum the corresponding derivative over rows. The laboratory checks this formula against an unfused PyTorch reference using the same mask on both sides. The check measures equivalence. Actual fusion speed and peak allocations require a compiler or device trace.

## Statistical efficiency: derive the scaling trade-off

### Compute-optimal allocation under a stated loss model

Let the fitted loss model be $L=E+aN^{-\alpha}+bD^{-\beta}$, with parameter count $N$, training tokens $D$, positive coefficients and a fixed data/task family. Under training compute $C=6ND$, substitute $D=C/(6N)$ and differentiate with respect to $N$. The stationary condition is

```math
\alpha aN^{-\alpha}=\beta bD^{-\beta}.
```

Solving gives

```math
N_*^{\alpha+\beta}=\frac{\alpha a}{\beta b}\left(\frac C6\right)^\beta,
\qquad
N_*\propto C^{\beta/(\alpha+\beta)},\quad
D_*\propto C^{\alpha/(\alpha+\beta)}.
```

An approximately fixed token-to-parameter ratio arises only under suitable fitted exponents and scales. A particular "tokens per parameter" rule is an empirical fit, not an architecture-independent mathematical constant. Data reuse, tokenizer, domain, optimizer, context length and the chosen loss family can alter the fitted relationship. Extrapolating far outside observed scales adds uncertainty that a precise power-law equation does not remove.

The optimum here minimizes loss under a *training-compute* budget and this simplified compute model. It does not include deployment latency, inference demand, hardware-dependent utilization or memory feasibility. If one architecture uses arithmetic more efficiently, equal theoretical $C$ can correspond to different elapsed-time and monetary budgets. Match the decision's actual resource constraint.

### Why inference demand can favor a smaller model

At a fixed quality target, let $g(N)$ be the minimum training cost needed to reach it for a model of size $N$, including the required amount of data. Add inference demand $Q$ with simplified cost $2NQ$. The total objective is $g(N)+2NQ$ over a fixed feasible set. Suppose $N_1$ and $N_2$ are global minimizers for demands $Q_1< Q_2$. Optimality gives

```math
g(N_1)+2N_1Q_1\le g(N_2)+2N_2Q_1,
```

```math
g(N_2)+2N_2Q_2\le g(N_1)+2N_1Q_2.
```

Adding cancels the training terms and implies $(Q_2-Q_1)(N_2-N_1)\le0$. Hence the optimal size cannot increase as inference demand increases in this model. The proof does not require differentiability or a convex training-cost curve, but does require the same feasible set, the linear per-token inference model and actual global optima.

Real serving costs depend on batch, topology, quantization, KV length and quality requirements. Demand can change the efficient batching regime, so $2NQ$ is only a useful abstraction. The result motivates evaluating smaller longer-trained candidates; it does not prove that every deployed system should choose the smallest model or that a given small model can reach the required quality at all.

## Hyperparameter transfer requires a parameterization contract

### Why initialization and update scales are different

For $h=Wx$ with width $n$ and independent centered initialized weights, a variance of order $1/n$ keeps the initial activation variance of order one when input coordinates are order one. A learned update is not an independent random matrix: gradient outer products are correlated with the same input. Aligned update terms can add linearly in $n$ rather than cancel like a random walk. An initialization argument therefore does not determine the correct learning-rate scaling by itself.

For an illustrative Adam-scaled hidden matrix, coordinate updates can have magnitude of order the learning rate once gradient normalization is active. Summing aligned updates over $n$ inputs motivates an inverse-width learning-rate factor for that class of parameters. Input weights with fixed fan-in and output/readout parameters play different roles. A maximal-update parameterization specifies these roles, initialization, multipliers and optimizer scaling together; it is not merely a one-line global learning-rate formula.

An explicit multiplier changes how to specify the optimizer. Suppose $v=ru$ is the effective stored weight in the original model and $u$ is the parameter in a model that applies multiplier $r>0$ in forward. For the same effective $v$, the chain rule gives $g_u=rg_v$. With matching Adam histories, the first moment scales by $r$ and the second by $r^2$. If the epsilon in the $u$ optimizer is also $r$ times the epsilon in the $v$ optimizer, the normalized Adam direction is identical. To give $v$ the same effective step, choose $\eta_u=\eta_v/r$, because $\Delta v=r\Delta u$. A factor $n_0/n$ applied to both the forward multiplier and the stored learning rate without changing the rest would impose that width factor twice.

The effect of rescaling parameters also depends on the optimizer. Under a positive constant gradient rescaling, Adam's first moment and square root of its second moment rescale together, but its epsilon term breaks exact cancellation. Weight decay, gradient clipping, warmup and finite-width transients can break simplified equivalences as well. A readout multiplier and a rescaled stored weight can have the same initialized forward function but different updates if their learning rates are not transformed consistently.

### What a transfer experiment should measure

Tune on several small widths, not just one proxy, and test whether the same normalized hyperparameter region remains useful at held-out larger widths. Inspect activation and update scales by layer and role. Keep task, data preprocessing, depth, optimizer conventions and evaluation protocol fixed for a width-transfer claim. A transfer across depth, context length or batch size requires additional reasoning and evidence.

The toy laboratory demonstrates one finite MLP convention; it is not a theorem about every Transformer, optimizer or scale. A failed transfer should first prompt checks of parameter roles, tied weights, readout scaling, normalization and optimizer epsilon, before concluding that the theory is false or that an arbitrary new schedule proves it. Conversely, a single successful run is weak evidence that a full large-model tuning procedure has been reproduced.

## Time to quality and a controlled engineering comparison

Suppose candidate A performs ten percent fewer FLOPs per step but needs twenty percent more steps to reach the same validated loss. Even at identical achieved FLOP/s, total useful arithmetic is $0.9\cdot1.2=1.08$ times the baseline. A per-step benchmark alone would recommend the wrong candidate. Include setup cost, data loading, checkpoint/recovery time, evaluation overhead and the observed probability of failed runs when they materially affect the resource budget.

Use a frozen data split and a quality threshold set before running the comparisons. If a run ends at the experiment’s time budget before reaching that threshold, its time to target is right-censored: you know it is greater than the budget. A run that diverges or fails should have its failure reason recorded, because its stopping time may depend on the training configuration.

**Practice.** Each candidate has five runs and an eight-hour budget per run. Candidate A reaches the quality target at 4 and 5 hours, with three runs still below target at eight hours. Candidate B reaches it at 5, 6, 6, and 7 hours, with one run still below target at eight hours. Reporting the means of only the successful runs gives A 4.5 hours and B 6 hours. That comparison discards most of A’s runs. At the common budget the observed success rates are $2/5$ and $4/5$, and only B has an observed median time to target within the budget. With five runs the uncertainty is substantial. Report the completion counts, time budget and individual times or a time-to-target curve alongside serving latency and quality.

Finally keep historical measurements separate from the current environment. A correctness rerun on CPU can validate an algebraic identity or a data-layout test. It does not refresh a GPU throughput benchmark. The new checks below are analytic and numerical examples; original hardware timings elsewhere in the chapter retain their recorded provenance.

### Executable efficiency and allocation checks

```python
# Check support-preserving padding and constrained allocation.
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

### Laboratory: unchanged gradients after fusion and packing

```python
import math
import torch
import torch.nn.functional as F

rng = torch.Generator().manual_seed(46)
x = torch.randn(4, 3, generator=rng, dtype=torch.float64, requires_grad=True)
bias = torch.randn(3, generator=rng, dtype=x.dtype, requires_grad=True)
residual = torch.randn(x.shape, generator=rng, dtype=x.dtype, requires_grad=True)
upstream = torch.randn(x.shape, generator=rng, dtype=x.dtype)
mask = torch.rand(x.shape, generator=rng) < 0.75
scale = mask.to(x.dtype) / 0.75
z = x + bias
reference = F.gelu(z, approximate="none") * scale + residual
actual = torch.autograd.grad(reference, (x, bias, residual), upstream)
with torch.no_grad():
    cdf = (1 + torch.erf(z / math.sqrt(2))) / 2
    density = torch.exp(-z.square() / 2) / math.sqrt(2 * math.pi)
    fused_formula = z * cdf * scale + residual
    grad = upstream * scale * (cdf + z * density)
    torch.testing.assert_close(fused_formula, reference)
    for result, expected in zip(actual, (grad, grad.sum(dim=0), upstream)):
        torch.testing.assert_close(result, expected)

# Tiny causal attention oracle with positions reset in each document.
# ID 4 is EOS. Output row 5 is physical padding rather than a valid class.
docs = (torch.tensor([0, 1, 4]), torch.tensor([2, 0, 3, 4]))
embedding = torch.randn(5, 3, generator=rng, dtype=x.dtype, requires_grad=True)
head = torch.randn(3, 5, generator=rng, dtype=x.dtype, requires_grad=True)

def logits(tokens, positions, visible):
    states = embedding[tokens] + positions[:, None] * embedding.new_tensor([.1, 0., -.1])
    scores = (states @ states.T) / math.sqrt(states.shape[-1])
    attention = scores.masked_fill(~visible, -torch.inf).softmax(dim=-1)
    return (attention @ states) @ head

separate = []
for document in docs:
    positions = torch.arange(len(document))
    separate.append(logits(document, positions, positions[:, None] >= positions[None, :])[:-1])
separate_logits = torch.cat(separate)
labels = torch.cat([document[1:] for document in docs])
loss1 = F.cross_entropy(separate_logits, labels, reduction="sum") / labels.numel()

positions = torch.cat([torch.arange(len(document)) for document in docs])
doc_ids = torch.repeat_interleave(torch.arange(len(docs)), torch.tensor([len(d) for d in docs]))
visible = (doc_ids[:, None] == doc_ids[None, :]) & (positions[:, None] >= positions[None, :])
supervised = torch.tensor([True, True, False, True, True, True, False])
packed = logits(torch.cat(docs), positions, visible)[supervised]
torch.testing.assert_close(packed, separate_logits)
padded = torch.cat((packed, packed.new_full((len(packed), 1), 99.0)), dim=-1)
valid = torch.arange(padded.shape[-1]) < head.shape[-1]
masked = padded.masked_fill(~valid, -torch.inf)
assert (masked.softmax(dim=-1)[:, -1] == 0).all()
assert (masked.topk(2).indices < head.shape[-1]).all()
loss2 = F.cross_entropy(masked, labels, reduction="sum") / labels.numel()
torch.testing.assert_close(loss1, loss2)
for first, second in zip(torch.autograd.grad(loss1, (embedding, head)),
                         torch.autograd.grad(loss2, (embedding, head))):
    torch.testing.assert_close(first, second)
print("A fixed dropout chain and packed attention match their independent gradients.")
```

## Theory in depth: rooflines across the memory hierarchy, layer cost models and width-independent training

The roofline above uses one memory boundary and one operator. Expert questions go further: which level of the memory hierarchy limits a kernel, how large a tile must be to reach the compute roof, how the time of a whole decoder layer divides among its operators in prefill and in decode, how depth and width trade latency at a fixed parameter count, where architectural alternatives cross over, why µP's learning-rate rule follows from a condition on spectral norms, and how energy follows the same arithmetic. This section derives each and tests the measurable ones on the CPU of the machine that built the book.

### The hierarchical roofline and the tile-size requirement

A kernel moves data across several boundaries: DRAM or HBM to the last-level cache, the cache to on-chip shared memory or registers. For each boundary $\ell$ with sustained bandwidth $`\mathrm{BW}_\ell`$, the kernel has its own arithmetic intensity $I_\ell=F/Q_\ell$, where $Q_\ell$ is the number of bytes that actually cross that boundary. Reuse in faster memory makes $Q_\ell$ smaller for outer boundaries than for inner ones. The attainable throughput is bounded by every level at once,

```math
\text{attainable FLOP/s}\le\min\Big(P,\ \min_\ell\mathrm{BW}_\ell\thinspace I_\ell\Big),
```

so a kernel can be compute-bound with respect to HBM and still bandwidth-bound with respect to the cache or shared memory.

For a matrix product $C=AB$ with shapes $(M,K)$ and $(K,N)$, consider a square output tile of side $T$. To form that tile, stream in one $T\times K$ panel of $A$ and one $K\times T$ panel of $B$. Each panel has $KT$ elements. Each of the $T^2$ outputs uses $K$ multiply-adds, so the tile costs $2T^2K$ operations. If each stored input and output element uses $b$ bytes, each input panel is read once, and the fresh output is written once, the traffic is $b(2KT+T^2)$. Dividing yields

```math
I=\frac{2TK}{b(2K+T)}.
```

This tends to $T/b$ when $K$ greatly exceeds $T$. If the old output needs to be read as well, or on-chip capacity requires splitting and spilling the accumulators, the traffic increases.

Consider a ridge point of 295 FLOP/byte and BF16 inputs and outputs, so $b=2$. In the large-$`K`$ limit the required tile side is at least about 590. For $K=4096$, keeping the output write in the formula gives $T\ge636$. If the inner dimension is also processed in tiles of side $T$, two BF16 input tiles and one FP32 accumulator tile occupy $2T^2+2T^2+4T^2=8T^2$ bytes, about 3.24 MB at $T=636$. The stored output's BF16 dtype does not determine the live accumulator's dtype. A single thread block need not hold a tile that large. Reuse across thread blocks and shared L2 can provide more effective HBM reuse than a single block's shared memory allows. [Hong and Kung, Corollary 6.2](https://www.eecs.harvard.edu/~htk/publication/1981-stoc-hong-kung.pdf).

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

```math
\Vert W\Vert_2\approx\Vert\Delta W\Vert_2\approx\sqrt{\frac{n_{\mathrm{out}}}{n_{\mathrm{in}}}}.
```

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

The energy of a kernel is approximately $E=F\thinspace e_{\mathrm{op}}+\sum_\ell Q_\ell\thinspace e_\ell$, with $e_{\mathrm{op}}$ the energy per arithmetic operation and $e_\ell$ the energy per byte moved across boundary $\ell$. Arithmetic dominates only when the intensity at each boundary exceeds $e_\ell/e_{\mathrm{op}}$, an *energy ridge* analogous to the time ridge. A historical 45 nm estimate gives about 3.7 pJ for a 32-bit floating-point multiply and 1.3–2.6 nJ for a 64-bit DRAM access. The low end is approximately 160 pJ per byte, giving an illustrative ridge of about 43 multiplies per byte. [Horowitz, ISSCC 2014, Figure 1.1.9](https://pages.cs.wisc.edu/~markhill/restricted/isscc2014_horowitz_power_scaling.pdf). Current processes and HBM change the absolute values, and the exact ratio for a given accelerator should be measured or taken from its documentation, but data movement from off-chip memory remains far more expensive than arithmetic. A batch-1 decode step, with intensity near one, therefore spends most of its energy moving weights, and the levers that raise intensity (batching, weight quantization, keeping weights on chip) are energy levers as much as speed levers.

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

### Check a fused epilogue with the same dropout mask

A matrix multiplication's **epilogue** transforms its output before writing it out. Consider a bias addition, followed by GELU and dropout. For the input $u=xW+b$, exact GELU computes $u\Phi(u)$, where $\Phi$ is the standard normal cumulative distribution function. Its derivative is $\Phi(u)+u\phi(u)$, where $\phi$ is the corresponding density. With dropout keep indicator $m$ and keep probability $q$, the training output is $m\thinspace u\Phi(u)/q$. In backward, the gradient at $u$ equals the upstream gradient times $m/q$ times the GELU derivative. The derivatives for the input, weight and bias then follow from the matrix product and the broadcast addition.

Compare two executions using the exact same mask. Drawing independent masks can make correct implementations disagree. If bias, GELU and dropout are three separate kernels, they can write a bias result and a GELU result that later kernels must read. Fusing these adjacent operations can avoid those two intermediate writes and two reads. The executable reference checks the output and all three gradients. It does not time a fused GPU implementation.

```python
import math
import torch

x = torch.tensor([[1., -2.], [3., 1.]], dtype=torch.float64, requires_grad=True)
w = torch.tensor([[0.1, 0.3, -0.5], [0.2, 0.7, 0.6]], dtype=x.dtype, requires_grad=True)
bias = torch.tensor([0.1, -0.2, 0.4], dtype=x.dtype, requires_grad=True)
mask = torch.tensor([[True, False, True], [False, True, True]])
keep = 0.75
upstream = torch.tensor([[2., -1., 3.], [4., 1., -2.]], dtype=x.dtype)
u = x @ w + bias
reference = torch.nn.functional.gelu(u, approximate="none") * mask / keep
reference_grads = torch.autograd.grad(reference, (x, w, bias), upstream)
with torch.no_grad():
    cdf = (1 + torch.erf(u / math.sqrt(2))) / 2
    density = torch.exp(-u.square() / 2) / math.sqrt(2 * math.pi)
    fused_formula = (mask / keep) * u * cdf
    derivative = upstream * (mask / keep) * (cdf + u * density)
    expected_grads = (derivative @ w.T, x.T @ derivative, derivative.sum(0))
    torch.testing.assert_close(fused_formula, reference)
    for actual, expected in zip(reference_grads, expected_grads):
        torch.testing.assert_close(actual, expected)
```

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

*Solution.* There are $64\times17=1088$ tiles. Since $1088/132=8.24$, 9 waves are needed. Eight full waves schedule $8\cdot132=1056$ tiles, so the last wave has 32 tiles and is about 24.2% full. Overall slot utilization is $`1088/(9\cdot132)\approx91.6\%`$.

**Exercise 46.2.** Under µP with Adam and base width 256 with learning rate $\eta$, what learning rate do hidden layers get at width 4096?

*Solution.* $\eta\cdot256/4096=\eta/16$. Input-layer weights keep $\eta$.

**Exercise 46.3.** Estimate the time of a fused Adam step for a 1B-parameter model with FP32 states on a GPU with 2 TB/s.

*Solution.* About $28\times10^9$ bytes $/\thinspace 2\times10^{12}$ B/s $=14$ ms, which is small compared with the forward and backward passes of a large batch, but not negligible for small batches.

**Exercise 46.4.** Show that the total-cost-optimal model size is smaller than the training-compute-optimal one when inference demand is positive.

*Solution.* At fixed target loss, the training-optimal $(N,D)$ minimizes $6ND$ along the iso-loss curve. Adding $2ND_{\text{infer}}$, which is increasing in $N$, shifts the minimizer toward smaller $N$ and larger $D$ along the same curve, because the added term's derivative with respect to $N$ is positive.


**Exercise 46.5.** A GEMM in bf16 runs on a device with a ridge of 295 FLOP/byte at its HBM boundary. How large must square output tiles be for the HBM traffic not to limit it, and how much fast memory do they need?

*Solution.* In the large-$`K`$ limit the intensity tends to $T/b$, so $T\ge590$ when $b=2$. If $K=4096$ and the BF16 output write is included, use $2TK/[2(2K+T)]\ge295$. Multiplying by the positive denominator gives $(K-295)T\ge590K$. The smallest integer side is $\lceil590\cdot4096/(4096-295)\rceil=636$. Keeping two BF16 input tiles and one FP32 accumulation tile of this size takes $8\cdot636^2=3{,}235{,}968$ bytes in this square-tile model. That is a working-set calculation. A real GEMM can share data across tiles and need not stage those bytes in a single thread block.

**Exercise 46.6.** Assume every coordinate of $u$ and $v$ is nonzero and $\eta>0$. Show that the matrix $\eta\thinspace\mathrm{sign}(u)\mathrm{sign}(v)^\top$ with $u\in\mathbb R^{n_{\mathrm{out}}}$ and $v\in\mathbb R^{n_{\mathrm{in}}}$ has spectral norm $\eta\sqrt{n_{\mathrm{in}}n_{\mathrm{out}}}$.

*Solution.* It is the rank-one matrix $\eta ab^\top$ with $a=\mathrm{sign}(u)$ and $b=\mathrm{sign}(v)$, whose only nonzero singular value is $\eta\Vert a\Vert\Vert b\Vert=\eta\sqrt{n_{\mathrm{out}}}\sqrt{n_{\mathrm{in}}}$.

**Exercise 46.7.** With 3.7 pJ per operation and 160 pJ per byte from DRAM, what fraction of the energy of a kernel with intensity 1 FLOP/byte goes to data movement?

*Solution.* Per byte, $`160/(160+3.7)\approx97.7\%`$. The energy ridge is $160/3.7\approx43$ operations per byte; below it, data movement dominates the energy as it dominates the time below the time ridge.

**Exercise 46.8.** An attention kernel processed many short documents side by side in padded rows. After switching to a single packed row per block, throughput rose from 84,000 to 120,000 executed token slots per second. The fraction of slots with supervised targets changed from 0.60 to 0.91. What is the change in supervised throughput? What do you check before comparing training speed?

*Solution.* Multiply slot throughput by the fraction contributing to the loss. The old run processes $84{,}000\cdot0.60=50{,}400$ supervised targets per second. The new run processes $120{,}000\cdot0.91=109{,}200$, about $2.17$ times as many. Check that the packed mask prevents cross-document attention and excludes targets crossing a document boundary. Confirm position and end-of-document token conventions, compare the token-weighted loss and gradients on the same small batch, and measure time to the same validation result. The throughput figure alone says how fast targets are consumed.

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
