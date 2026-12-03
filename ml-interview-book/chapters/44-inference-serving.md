# Inference and serving of large models

Serving a language model is a different engineering problem from training it. There are no gradients or optimizer states, but there are latency targets per request, a key-value cache that grows with every generated token, requests that arrive at random and have unknown output lengths, and a cost per token to minimize. This chapter derives the performance model of autoregressive inference: prefill against decode, the roofline of each, and the batch size at which decoding stops being bound by memory bandwidth. It then explains the mechanisms of modern serving engines: KV caching, continuous batching, paged KV memory, prefix caching, chunked prefill, disaggregated prefill and decode, speculative decoding with its proof of exactness, parallelism and quantization for inference, and the metrics and capacity planning that tie them to service-level objectives. A theory section then derives the queueing models a serving engineer needs (Pollaczek–Khinchine, M/M/1 tails, Kingman, Erlang C sizing), models a continuously batched server as a birth–death chain, treats admission order and preemption, prefix-cache hit rates under routing, the goodput trade-off of disaggregation, multi-draft speculation and its batch-size limit, and the error of KV-cache quantization and eviction, with simulators that test each result. The implementation laboratory checks KV-cached decoding against recomputation, measures how decode throughput scales with batch size, simulates paged allocation and continuous batching, and verifies that speculative sampling preserves the target distribution.

## Requirements and metrics

A serving design starts from requirements, not from the architecture. **Time to first token (TTFT)** is the delay from request arrival to the first output token: queueing plus prefill. **Time per output token (TPOT)**, or inter-token latency, is the interval between subsequent tokens during decoding. End-to-end latency is $\text{TTFT}+(n_{\text{out}}-1)\cdot\text{TPOT}$. Throughput is measured in output tokens per second per GPU, and cost per million tokens follows from it. Service-level objectives are usually stated as percentiles, for example 99th-percentile TTFT below 1 s and TPOT below 50 ms. **Goodput** is the throughput of requests that meet their objectives, the quantity a scheduler should maximize. Interactive chat needs low TTFT and a TPOT faster than reading speed (about 20 to 50 ms). Batch offline workloads care only about throughput. Agents that chain many calls care about end-to-end latency.

**Little's law.** In steady state, the average number of requests in the system equals the arrival rate times the average time in the system, $N=\lambda W$. It needs no distributional assumptions. If a server sustains a concurrency of 64 sequences and each request takes 10 s end to end, it serves at most 6.4 requests per second. Pushing more load grows queues and TTFT without bound.

## The performance model

### Prefill and decode

Generation has two phases. **Prefill** processes the prompt's $S$ tokens in parallel: the matrix multiplications have $S$ rows, are compute-bound for prompts of a few hundred tokens or more, and produce the first output token plus the keys and values of every prompt token. **Decode** produces one token per step for each sequence. Each step multiplies a batch of $B$ token vectors by every weight matrix and attends to each sequence's whole cache.

**Decode is bound by memory bandwidth.** A dense model with $P$ parameters in 16-bit precision performs about $2PB$ FLOPs per decode step and must read $2P$ bytes of weights, so its arithmetic intensity is about $B$ FLOPs per byte. A GPU whose ratio of peak compute to bandwidth (its machine balance) is $F/\text{BW}$ is memory-bound while $B<F/\text{BW}$. For an H100 SXM, $989\times10^{12}/3.35\times10^{12}\approx295$, and for the RTX 3090, $71\times10^{12}/0.936\times10^{12}\approx76$. Below that batch size, the step time is approximately the time to read the weights plus the KV cache:

$$
\text{TPOT}\ \gtrsim\ \frac{2P+\text{KV bytes read}}{\text{BW}}.
$$

A 70B model in BF16 has 140 GB of weights. On one H100 (if it fit), each decode step would take at least $140/3.35\approx42$ ms, regardless of batch size up to about 300. Tokens per second therefore scale almost linearly with batch size in this regime, which makes batching the central lever of serving efficiency.

**The KV cache.** Each token stores keys and values in each layer: $2Ln_{\text{kv}}d_{\text{head}}$ elements. For Llama 2 70B ($L=80$, $n_{\text{kv}}=8$ with grouped-query attention, $d_{\text{head}}=128$, BF16), that is $2\cdot80\cdot8\cdot128\cdot2=327{,}680$ bytes, 320 KiB per token, or 1.25 GiB for a 4,096-token sequence. Without GQA (64 KV heads), it would be 8 times larger. Every decode step reads each sequence's entire cache, so KV traffic grows with batch size times context length. Unlike weight traffic, it is not amortized across the batch. For long contexts and large batches, KV reads dominate, and the cache size, not compute, limits concurrency. This is why GQA, multi-head latent attention, KV quantization, and sliding-window layers (Chapter 18) matter so much for serving.

**Prefill cost.** Prefill takes about $2PS$ FLOPs plus attention, $4LS^2d_{\text{model}}/2$ with causal masking. At a usable throughput $F_{\text{eff}}$, $\text{TTFT}_{\text{exec}}\approx2PS/F_{\text{eff}}$. A 4,000-token prompt on a 70B model needs $5.6\times10^{14}$ FLOPs, about 1.1 s at 50% of one H100's peak, or 0.14 s on 8 GPUs with tensor parallelism. Long prompts make prefill expensive, and a long prefill running in the same batch as decodes delays all of them.

### Tensor parallelism for latency

Splitting each layer over $t$ GPUs (Chapter 42) divides the per-GPU weight and KV reads by $t$, so the bandwidth-bound TPOT falls by nearly $t$. Each layer then adds two all-reduces of a $B\times h$ activation, small and latency-bound, costing perhaps 10 to 30 µs each on NVLink, which adds up over 80 layers. Use the smallest tensor-parallel degree that meets memory and latency targets, and replicate for throughput. Pipeline parallelism does not reduce per-token latency, because a token passes through all stages sequentially. It increases capacity and, with many concurrent requests, throughput. Expert parallelism serves MoE models whose total parameters exceed a node, with all-to-all traffic per layer and load imbalance as the main issues. MoE decode reads only the activated experts' weights per token, but with large batches nearly all experts are active, so the weight traffic approaches that of a dense model of the total size.

## Serving-engine mechanisms

### KV caching

Without a cache, generating token $t+1$ reruns the model on the entire prefix: summed over generation, the linear projections cost quadratically in output length and dense attention can cost cubically. Caching removes that repeated projection work; exact full-context attention still reads a growing history and costs quadratically over the whole output. With a cache, each step computes $q$, $k$, and $v$ only for the new token, appends $k$ and $v$ to the cache, and attends to the full cache. The position of the new token must be passed explicitly: rotary embeddings are applied to $q$ and $k$ at their absolute positions before $k$ is cached, and cached keys are never re-rotated. A one-token query needs no causal mask within the step, since everything in the cache is in its past, but batches of sequences with different lengths need per-sequence lengths so that each sequence attends only to its own valid entries. The laboratory checks that cached decoding reproduces full recomputation.

### Continuous batching

Static batching waits for a batch of requests, runs them together until the longest finishes, and only then admits new ones. Short requests idle, and slots are wasted. **Continuous (iteration-level) batching** (Orca, Yu et al., 2022) makes scheduling decisions at every decode step: finished sequences leave the batch immediately and waiting requests join. The batch then stays full, which raises throughput several-fold when output lengths vary. The forward pass for such a batch operates on ragged inputs: each sequence contributes one decode token or several prefill tokens, flattened into a single token dimension with per-sequence offsets, and attention kernels take per-sequence lengths and cache locations.

### Paged KV memory

Reserving a contiguous cache region of the maximum length per request wastes most of it, because most requests are shorter than the maximum and their final length is unknown. vLLM's **PagedAttention** (Kwon et al., 2023) stores the cache in fixed-size blocks (for example 16 tokens) drawn from a global pool, with a per-sequence block table mapping logical token positions to physical blocks, like virtual memory pages. Blocks are allocated on demand as sequences grow. Waste is limited to the unfilled part of each sequence's last block (internal fragmentation of at most one block per sequence), and there is no external fragmentation. Attention kernels gather keys and values through the block table. Small blocks reduce waste but make gathers less efficient and enlarge the tables. When the pool is exhausted, the scheduler preempts sequences, either swapping their blocks to CPU memory or discarding them and recomputing later. Admission control must therefore account for the KV memory a request will need, not just the number of requests.

**Prefix caching.** Requests that share a prefix (a system prompt, few-shot examples, a long document, or earlier turns of a conversation) can share its KV blocks. Blocks are hashed by their token contents and the content of all previous blocks, or organized in a radix tree of token sequences (SGLang's RadixAttention). They are reference-counted and evicted with a least-recently-used policy when no request uses them. A cache hit skips that part of prefill, cutting TTFT and compute. Copy-on-write handles the first divergent token. Prefix sharing across tenants can leak information through timing (a cache hit is faster), so multi-tenant services scope prefix caches per tenant or per trust domain.

### Chunked prefill and disaggregation

A long prompt's prefill, scheduled as one iteration, stalls every decode in the batch for its duration, which shows up as a TPOT spike. **Chunked prefill** splits the prompt into chunks (for example 512 tokens) and processes one chunk per iteration alongside the ongoing decodes. That limits the amount of newly scheduled prefill work and can reduce TPOT spikes, at the cost of a longer TTFT for the long request. The actual iteration time still depends on context lengths and decode load; chunk size alone is not a latency guarantee. The chunks must attend causally to all earlier chunks of the same prompt through the cache. **Disaggregated serving** (DistServe, Splitwise, Mooncake) runs prefill and decode on separate GPU pools: prefill nodes compute the cache, transfer it to decode nodes, and each pool is sized and parallelized for its own regime (compute-bound against bandwidth-bound) without interfering with the other. The cost is the transfer of the KV cache, $S$ times the per-token size, over the interconnect.

### CUDA graphs and the host

At small batch sizes, a decode step's GPU time can be a few milliseconds while the Python and launch overhead for hundreds of kernels is comparable. Engines capture the decode step as a CUDA graph (Chapter 38) for a set of batch-size buckets and pad each batch to the nearest bucket. Graphs fix tensor addresses and shapes, so inputs are copied into static buffers, and per-request sampling parameters are passed as tensors. Sampling (temperature, top-$k$, top-$p$, repetition penalties, and grammar constraints; Chapter 33) runs on the GPU to avoid transferring logits to the host.

## Speculative decoding

Decode steps are bandwidth-bound, so verifying several candidate tokens in one forward pass of the large target model costs about the same as generating one. **Speculative decoding** (Leviathan et al., 2023; Chen et al., 2023) uses a cheap draft model $q$ to propose $\gamma$ tokens autoregressively, then runs the target model $p$ once on all of them, accepting a prefix and correcting the first rejection.

**The acceptance rule.** For each proposed token $x\sim q(\cdot)$ (conditioned on the accepted context), accept it with probability $\min\big(1,p(x)/q(x)\big)$. On rejection, sample a replacement from the residual distribution

$$
r(x)=\frac{\max\big(0,p(x)-q(x)\big)}{\sum_{x'}\max\big(0,p(x')-q(x')\big)},
$$

and stop. If all $\gamma$ are accepted, sample one extra token from the target's next distribution, which is available from the same forward pass.

**Proof that the output is distributed exactly as $p$.** For one position, a token $x$ is produced either by proposing and accepting $x$, with probability $q(x)\min(1,p(x)/q(x))=\min(q(x),p(x))$, or by rejecting any proposal and then sampling $x$ from $r$. The total rejection probability is $\beta=1-\sum_{x'}\min(q(x'),p(x'))=\sum_{x'}\max(0,p(x')-q(x'))$, where the second equality uses $\sum p=\sum q=1$ and $p-\min(p,q)=\max(0,p-q)$. Therefore

$$
\Pr[x]=\min\big(q(x),p(x)\big)+\beta\cdot\frac{\max\big(0,p(x)-q(x)\big)}{\beta}=\min(q,p)+\max(0,p-q)=p(x).
$$

By induction over positions (each conditioned on the accepted prefix), the generated sequence has exactly the target's distribution. Speculative decoding is therefore a lossless speedup, not an approximation. With greedy decoding, it reduces to accepting draft tokens while they equal the target's argmax.

**Expected speedup.** If each token is accepted independently with probability $\alpha=1-\beta$ (the expected acceptance rate), the number of tokens produced per target forward pass is $1+\alpha+\dots+\alpha^\gamma=\frac{1-\alpha^{\gamma+1}}{1-\alpha}$. With $\alpha=0.8$ and $\gamma=4$, that is 3.36 tokens per target pass. The wall-clock speedup is lower: it also pays $\gamma$ draft steps and the slightly more expensive verification pass. Speculation helps most when decoding is memory-bound (small batches) and the draft agrees often (code, structured output, or a well-aligned draft). At large batch sizes, the target's forward pass becomes compute-bound, and the extra tokens per pass are no longer free. Variants avoid a separate draft model: Medusa adds extra decoding heads, EAGLE drafts from the target's hidden features, and lookahead or prompt-lookup decoding drafts from n-grams in the context. Tree-structured speculation verifies several candidate continuations in one pass with a tree attention mask.

## Quantization and other accelerations

Weight-only quantization (INT8, INT4 with group scales, FP8) shrinks weight traffic and memory and so directly reduces bandwidth-bound TPOT at small batch sizes (Chapters 39 and 45). KV-cache quantization (FP8 or INT8 per head or per channel) doubles the context or concurrency that fits and halves KV traffic. Activation quantization (W8A8, FP8) speeds up compute-bound prefill and large-batch decode. Quality must be validated on the target tasks, including long-context retrieval, which is sensitive to KV quantization. Other accelerations include early exit (stopping at an intermediate layer when a classifier is confident, at the cost of KV entries missing for skipped layers), token pruning and merging for vision and multimodal inputs, and sparse or local attention variants for very long contexts.

## Capacity planning and system design

To size a deployment: estimate the request mix (input and output length distributions, arrival rate, and burstiness); compute KV memory per request from the per-token size; subtract weights and workspace from GPU memory to find the KV pool and hence maximum concurrency; find the decode batch that meets the TPOT objective from the bandwidth model, and the prefill capacity that meets TTFT; then choose the parallel degree and replica count to serve the peak arrival rate with headroom, using Little's law to relate concurrency, latency, and throughput. Measure with realistic traces, because averages hide the tail. Queueing delay grows sharply as utilization approaches one: in an M/M/1 queue, the mean waiting time is $\rho/(1-\rho)$ times the service time.

**Robustness and isolation.** Admission control based on token budgets (prompt plus maximum output) prevents a few huge requests from exhausting KV memory. Per-request limits on prompt and output length, cancellation of abandoned requests, and timeouts protect capacity. Load balancers should route conversations to replicas that hold their prefix cache (session affinity). For regulated or multi-tenant settings (a bank, for example), dedicated pools per tenant give physical isolation at the cost of batching efficiency. Logical isolation shares GPUs but must partition prefix caches and logs. Model artifacts need provenance and integrity checks, audit logs must avoid storing sensitive prompts in plain text, and a draft model in speculative decoding is part of the trusted computing base, since it sees all prompts.

## Deriving a service that meets its latency budget

The mechanisms above are useful only when their resource costs fit together. A serving estimate should connect the bytes read per step, the tokens retained in memory, the work already admitted, and the distribution of request lengths. This section supplies that connection and distinguishes an exact decoding identity from a performance model that still needs measurement.

### A decode roofline that includes the cache

Let $W$ be weight bytes, $c$ cache bytes per stored token, $S$ the current context length, and $B$ the number of active sequences. An ideal decode iteration reads about $W+BSc$ bytes and performs approximately $2PB$ projection FLOPs. With achieved aggregate bandwidth $\mathrm{BW}$ and compute throughput $F$, a first lower bound is

$$
T_{\mathrm{step}}\ge
\max\left(\frac{W+BSc}{\mathrm{BW}},\frac{2PB}{F}\right).
$$

This omits cache writes, attention score/value FLOPs, routing, collective latency, sampling, and host overhead. It assumes weights and cache are evenly partitioned and that each required byte is read once. The bound is useful precisely because any measured time below it signals incompatible units, a different precision, a different scope, or an incorrect count.

For the 70B BF16 example with $c=327{,}680$ bytes, eight devices each sustaining 3.35 TB/s give an ideal aggregate 26.8 TB/s. At $B=64$ and $S=8192$, weights contribute 140 GB and cache reads 171.8 GB, for a bandwidth bound of 11.63 ms per iteration. Ignoring the cache would predict 5.22 ms, more than twice as optimistic. These are decimal bandwidth units; the same 327,680 bytes is 320 KiB, not 320 kB. A tensor-parallel group that replicates KV heads or crosses a slow link will not achieve the assumed ideal partition or aggregate bandwidth.

The projection arithmetic intensity is now $2PB/(W+BSc)$, not simply $B$. For BF16 $W=2P$, it tends to $2P/(Sc)$ as $B$ grows. At $S=8192$ this limit is only 52.2 FLOPs per byte for the example. If the machine balance is higher, increasing $B$ alone cannot make the projection-plus-cache model compute-bound. The attention FLOPs omitted here also grow with context, so use the complete kernel mix when applying a roofline to very long sequences. Weight quantization reduces $W$ but leaves cache traffic unchanged unless the cache is quantized too; the latency gain can therefore be much smaller than the reduction in weight size.

### Memory capacity, prefix sharing, and admission

If the total physical cache pool has $M_{\mathrm{KV}}$ bytes, its token capacity is $\lfloor M_{\mathrm{KV}}/c\rfloor$ before block rounding and replication overhead. For a 40 GiB pool with the preceding cache format, that is 131,072 tokens: sixteen sequences of length 8,192, or thirty-two of length 4,096, assuming no shared prefixes and no reserved growth. A request's prompt fits at admission but its output may exhaust the pool later. A scheduler must either reserve a response budget, allow overcommit with an explicit preemption policy, or enforce output limits. Paged allocation makes allocation efficient; it does not predict future output lengths.

With block size $b$, a sequence of length $s_i$ consumes $b\lceil s_i/b\rceil$ logical token slots. For nonempty sequences, waste is less than $b$ tokens each, and it is approximately $(b-1)/2$ only when length residues are uniform. Metadata, allocator buffers, and cache scales take additional bytes. Prefix sharing changes the count to physical blocks with positive reference counts, not the sum of logical sequence lengths. A block needed by an active request cannot be evicted just because a different request released it.

Cache identity must include all inputs that affect the cached state: token prefix, model weights/version, adapter, position conventions, and any relevant multimodal state. A token-only hash reused across two model versions produces incorrect logits. Trust-domain separation and private cache namespaces also matter when timing reveals whether a prefix was used before. Exact prefix reuse and approximate cache compression are different operations and require different correctness checks.

### Chunked prefill requires an offset causal mask

Suppose a request has $P$ cached prefix tokens and a new chunk of $C$ tokens. Query row $i$ in that chunk has absolute position $P+i$ and may attend to keys $j\le P+i$. The correct mask has shape $C\times(P+C)$ and condition

$$
\mathrm{allowed}(i,j)\iff j\le P+i.
$$

An ordinary upper-left triangular mask would instead allow $j\le i$, masking most of the old prefix. This bug can survive a cache test that prefills the whole prompt once and then decodes one token at a time, because those cases do not exercise a multi-token chunk with nonempty history. The laboratory now compares one-shot prefill with several cached chunks and then compares their logits and cache content.

In ragged batches, each request needs its own prefix length, chunk offsets, and block table. Padding rows must not become cache entries. Position ids refer to semantic positions, not physical block addresses, and cached RoPE keys must not be rotated a second time. Tests should include a partial last block, a prompt spanning several blocks, two requests sharing a prefix then diverging, and cancellation that releases only the cancelled request's references.

Chunking bounds newly admitted prefill work per iteration, but does not by itself impose a TPOT bound: attention cost still depends on the accumulated prefix and the active decodes. A practical scheduler budgets tokens and predicted time, measures actual iteration time, and adjusts the prefill allowance. A small chunk can lower decode interference while raising the long request's TTFT through more launches and scheduling waits.

![A cached four-token prefix and three-token chunk need an offset causal mask. The ordinary upper-left triangle hides valid prefix keys from the new queries.](../diagrams/cached-chunk-mask.pdf)

### When disaggregation repays the transfer

Moving a prefilled cache to a decode worker transfers $Sc$ bytes per request in the absence of shared state or compression. At $S=8192$ and the example cache format, that is 2.684 GB, taking at least 53.7 ms over an effective 50 GB/s path. This excludes serialization, synchronization, conversion between layouts, and queueing at the receiver. If a prefill/decode split saves less than that on the relevant critical path, it cannot improve that request's latency unless the transfer overlaps with other necessary work.

For arrival rate $\lambda$, a stable handoff link needs average payload demand $\lambda\mathbb E[S]c$ below its usable bandwidth. Tail prompts can still create head-of-line blocking, and a server needs capacity in both pools: fast prefill with an overloaded decode queue merely moves the wait. The purpose of disaggregation is independent placement, scaling, and interference control; it is not a universal latency improvement. Shared prompt caches and differing parallel degrees make the ownership and transport protocol part of the design.

### Tail latency depends on the second moment

Little's law relates averages and requires a stable system; it does not supply a tail-latency guarantee or prove that an admitted concurrency is sustainable. A useful counterexample comes from an M/G/1 queue with Poisson arrivals, independent service times $X$, a single server, and first-come-first-served service. Its mean queue wait is

$$
\mathbb E[W_q]=\frac{\lambda\mathbb E[X^2]}{2(1-\rho)},\qquad
\rho=\lambda\mathbb E[X]<1.
$$

One way to see the second moment is that an arrival during a service interval sees length-biased intervals and must wait for their residual duration, whose mean is $\mathbb E[X^2]/(2\mathbb E[X])$. The remaining queued work produces the factor $1/(1-\rho)$. At utilization 0.8 and mean service time one unit, deterministic service gives mean wait 2 units. A mixture with 90% of requests taking 0.5 and 10% taking 5.5 has the same mean, but second moment 3.25 and mean wait 6.5. Mean request length alone misses that difference.

A continuously batched GPU server is not literally an M/G/1 server: service rates depend on batch size and prefill/decode interference. The example explains why a length histogram and burst model are necessary; its formula is not a forecast for vLLM. Benchmark open-loop arrivals independently of completions to expose overload. A client that sends its next request only after the last finishes suppresses offered load during stalls and can hide the queueing tail. Report achieved goodput together with offered rate, rejection rate, prompt/output distributions, and latency percentiles.

### Exact speculation and the economic block length

For a fixed prefix, the one-token speculative acceptance probability is

$$
\alpha=\sum_x\min(p(x),q(x))
=1-\tfrac12\sum_x\vert p(x)-q(x)\vert.
$$

It is one minus total variation distance, not the probability that two independently sampled tokens happen to match. Target and proposal distributions here include the actual temperature, truncation, grammar mask, and other sampling transforms. A proposal need not cover all target tokens: the positive residual can produce a token absent from $q$. If $p=q$, rejection has probability zero and the residual branch must never divide by its zero normalizer.

For a proposal block of length $\gamma$, let $A_i$ denote acceptance of proposal $i$. Before EOS and output-limit effects, the expected committed-token count is exactly

$$
\mathbb E[N_{\mathrm{commit}}]=1+\sum_{i=1}^{\gamma}\Pr(A_1\cap\cdots\cap A_i).
$$

Only under a constant independent acceptance approximation does this become $1+\alpha+\cdots+\alpha^\gamma$. If one ordinary target step costs $t_p$, one draft step $t_q$, and block verification $t_v(\gamma)$, approximate speedup is

$$
\frac{t_p(1+\alpha+\cdots+\alpha^\gamma)}
{\gamma t_q+t_v(\gamma)}.
$$

The numerator saturates at $t_p/(1-\alpha)$ while draft cost keeps rising, so longer blocks can be slower despite returning more tokens per target call. Verification cost also rises when the target becomes compute-bound. The laboratory evaluates this trade-off under a stated synthetic cost model rather than claiming a measured engine speedup.

After rejection, speculative KV entries beyond the accepted prefix must be discarded or marked invalid in both engines. The replacement token and all-accepted bonus token must be incorporated at the correct position before the next block. Exactness refers to the target's sampling distribution under the assumed arithmetic and transforms, not to bitwise agreement across different kernel shapes or quantized implementations. Greedy verification has a different acceptance rule and should be tested separately from stochastic sampling.

### Laboratory: serving budgets and exact sampling identities

```python
import numpy as np

Pc, cachec, bandwidthc = 70e9, 327680, 8 * 3.35e12
Bc, Sc = 64, 8192
bytesc = 2*Pc + Bc*Sc*cachec
print(f'Decode bytes {bytesc/1e9:.3f} GB; lower bound {bytesc/bandwidthc*1000:.2f} ms')
print(f'Weights-only bound {2*Pc/bandwidthc*1000:.2f} ms; limiting projection intensity {2*Pc/(Sc*cachec):.1f} FLOPs/byte')
capacityc = (40 * 2**30) // cachec
assert capacityc == 131072
print('40 GiB cache tokens / 8192-token sequences:', capacityc, capacityc//8192)
transferc = Sc * cachec
print(f'Disaggregated handoff: {transferc/1e9:.3f} GB, {transferc/50e9*1000:.1f} ms at 50 GB/s')
lengthsc = np.array([1, 15, 16, 17, 63, 129])
allocatedc = ((lengthsc+15)//16)*16
assert ((allocatedc-lengthsc) >= 0).all() and ((allocatedc-lengthsc) < 16).all()
print('Paged allocation: useful / allocated slots', lengthsc.sum(), allocatedc.sum())

# Validate the offset mask independently of the decoder implementation below.
import torch
Pcache, Cchunk = 7, 4
maskok = torch.arange(Pcache+Cchunk)[None, :] <= Pcache+torch.arange(Cchunk)[:, None]
maskwrong = torch.ones(Cchunk, Pcache+Cchunk, dtype=torch.bool).tril()
assert maskok.sum(1).tolist() == [8, 9, 10, 11]
assert not torch.equal(maskok, maskwrong)
print('Chunk mask valid-key counts:', maskok.sum(1).tolist())
arrivalc = 0.8
for namec, timesc, probsc in [('constant', np.array([1.]), np.array([1.])),
                            ('mixture', np.array([.5, 5.5]), np.array([.9, .1]))]:
    meanc, secondc = probsc @ timesc, probsc @ timesc**2
    assert np.isclose(meanc, 1.)
    waitc = arrivalc*secondc/(2*(1-arrivalc*meanc))
    print(f'M/G/1 {namec}: second moment {secondc:.2f}, mean queue wait {waitc:.2f}')

# Enumerate accepted mass + rejected/resampled mass, including q(x)=0.
ptarget = np.array([.2, .3, .5]); qdraft = np.array([.6, .4, 0.])
acceptedc = np.minimum(ptarget, qdraft)
rejectc = 1-acceptedc.sum()
residualc = np.maximum(ptarget-qdraft, 0)
assert np.isclose(rejectc, residualc.sum())
outputc = acceptedc + rejectc*residualc/residualc.sum()
assert np.allclose(outputc, ptarget, atol=1e-15)
assert np.isclose(acceptedc.sum(), 1-.5*np.abs(ptarget-qdraft).sum())
assert np.isclose(np.minimum(ptarget, ptarget).sum(), 1.)
print('Exact speculative output including a target token outside draft support:', outputc)
# Synthetic timings: target step 10 ms, draft step 1 ms, verification 10+0.5*gamma ms.
speedsc = {}
for blockc in range(1, 17):
    committedc = sum(.8**i for i in range(blockc+1))
    speedsc[blockc] = 10*committedc/(blockc+10+.5*blockc)
bestc = max(speedsc, key=speedsc.get)
assert speedsc[bestc] > speedsc[16]
print(f'Synthetic speculation: best block {bestc}, speedup {speedsc[bestc]:.3f}; block 16 {speedsc[16]:.3f}')
```

## Theory in depth: queues, batches, caches and speculation

The previous section derived budgets for one request. A serving system is a queue with many requests, a scheduler, a cache shared between them and an accelerator whose speed depends on how many requests it batches. This section supplies the models an expert uses to predict its behaviour: the classical queueing formulas and when they apply, a model of a continuously batched server, the theory of admission order and preemption, hit rates of prefix caches and their interaction with routing, a goodput model for disaggregation, speculation with several drafts and under batching, and the error of KV-cache compression. Two laboratories test every formula by simulation.

### Queueing models for a serving system

**Pollaczek–Khinchine.** Consider a single server with Poisson arrivals at rate $\lambda$, independent service times $X$ with mean $\mathbb E[X]$ and second moment $\mathbb E[X^2]$, first-come-first-served order and utilization $\rho=\lambda\mathbb E[X]<1$. A newly arriving request waits for the remaining service of the request in service, if any, plus the full service of everyone already queued. Poisson arrivals see time averages (the PASTA property), so the expected number queued is the time-average $\mathbb E[N_q]=\lambda\mathbb E[W_q]$ by Little's law, and the server is busy with probability $\rho$. A request in service is found with its residual service time, whose mean is $\mathbb E[X^2]/(2\mathbb E[X])$ because a random arrival is more likely to fall into a long service interval (length-biased sampling). Adding the two contributions,

$$
\mathbb E[W_q]=\lambda\mathbb E[W_q]\thinspace\mathbb E[X]+\rho\frac{\mathbb E[X^2]}{2\mathbb E[X]}
\quad\Longrightarrow\quad
\mathbb E[W_q]=\frac{\lambda\mathbb E[X^2]}{2(1-\rho)}.
$$

The waiting time depends on the second moment of the service time, and it diverges as $1/(1-\rho)$. Deterministic service has $\mathbb E[X^2]=\mathbb E[X]^2$ and exponential service $2\mathbb E[X]^2$, so at equal mean an exponential server queues twice as long, and a heavy-tailed mixture longer still.

**Tails.** For exponential service (M/M/1), the response time $T=W_q+X$ is exactly exponential with rate $\mu-\lambda$, where $\mu=1/\mathbb E[X]$. Its $q$-quantile is $-\ln(1-q)/(\mu-\lambda)$, so the 99th percentile is $\ln100/(\mu-\lambda)\approx4.6/(\mu(1-\rho))$: 23 service times at $\rho=0.8$ and 46 at $\rho=0.9$. A service-level objective on a high percentile therefore forces utilization well below one even when the mean looks comfortable. For general service times, the tail of the waiting time is governed by the tail of $X$; with heavy-tailed service the waiting-time tail is heavier still, which is the queueing reason to bound output lengths and to separate long requests.

**Bursty arrivals.** When arrivals are not Poisson, Kingman's approximation for a G/G/1 queue is

$$
\mathbb E[W_q]\approx\frac{\rho}{1-\rho}\cdot\frac{c_a^2+c_s^2}{2}\cdot\mathbb E[X],
$$

with $c_a^2$ and $c_s^2$ the squared coefficients of variation of inter-arrival and service times. It is exact for M/M/1 ($c_a^2=c_s^2=1$) and becomes accurate in heavy traffic. Bursts ($c_a^2>1$) multiply waiting in the same way as variable service, which is why load tests must use realistic arrival processes rather than Poisson streams or closed loops.

**Many servers and replica sizing.** With $c$ identical servers fed from one queue (M/M/$c$) and offered load $a=\lambda/\mu$ Erlangs, the probability that an arrival waits is the Erlang C formula

$$
C(c,a)=\frac{\dfrac{a^c}{c!}\dfrac{c}{c-a}}{\displaystyle\sum_{k=0}^{c-1}\frac{a^k}{k!}+\frac{a^c}{c!}\frac{c}{c-a}},
\qquad
P(W_q>t)=C(c,a)\thinspace e^{-(c\mu-\lambda)t}.
$$

The formula is evaluated stably through the Erlang B recursion $B_k=aB_{k-1}/(k+aB_{k-1})$, $B_0=1$, and $C=cB_c/(c-a(1-B_c))$. Sizing a fleet for a waiting-time objective means finding the smallest $c$ that meets it. The required headroom $c-a$ grows only like $\sqrt a$ (the square-root staffing rule of Halfin and Whitt, 1981, cited from knowledge), so utilization at the objective rises with scale: large pooled fleets are cheaper per request than many small isolated ones. This is the quantitative argument against dedicated per-tenant pools unless isolation requires them. Treating each replica as one server with exponential request times ignores batching inside a replica, which the next model addresses.

### A continuously batched server as a birth–death chain

A replica that batches continuously serves all admitted sequences at once. Model its decode iteration time as $T(n)=a+bn$ for $n$ active sequences, where $a$ is the time to read the weights and $b$ the per-sequence cost (cache reads and the sequence's share of compute), with a memory cap $n\le B_{\max}$. If output lengths are geometric with mean $\bar L$ (each generated token ends the request with probability $1/\bar L$, independently), the number of requests in the system is a birth–death process with birth rate $\lambda$ and death rate

$$
\mu(n)=\frac{\min(n,B_{\max})}{\bar L\thinspace\big(a+b\min(n,B_{\max})\big)},
$$

because each active sequence produces a token every $T(n)$ seconds and each token completes it with probability $1/\bar L$. The stationary distribution is $\pi(n)\propto\prod_{k=1}^{n}\lambda/\mu(k)$, the mean number in the system follows, and Little's law gives the mean response time. The chain is stable if and only if $\lambda$ is below the capacity

$$
\lambda_{\max}=\frac{B_{\max}}{\bar L(a+bB_{\max})},
$$

which with $a=20$ ms, $b=0.5$ ms, $B_{\max}=64$ and $\bar L=200$ is 6.15 requests per second, against 0.244 without batching. The gain is the factor $B_{\max}(a+b)/(a+bB_{\max})$ by which batching amortizes the weight reads. The time per output token at a given load is $a+b\thinspace\mathbb E[n]$, so TPOT rises linearly with concurrency while throughput saturates: that is the latency–throughput trade-off of a batched server in one formula.

Real output lengths are not geometric, and arrivals join only at iteration boundaries, so the chain is an approximation; the laboratory measures its accuracy. The structural conclusion holds more generally. Dai et al. (2025, abstract) prove, in a fluid-limit framework for batched processing networks, that a broad class of *work-conserving* schedulers, those that never leave a batch slot idle while requests wait and memory allows, achieve the maximum throughput for single requests and for agent workloads with fork–join structure; they find that Orca and Sarathi-Serve are throughput-optimal in this sense while static batching and a version of vLLM's default scheduler are not maximally stable. Static batching wastes the capacity that finished sequences leave idle until the longest sequence in the batch ends, so its stability region is strictly smaller.

### Scheduling: what to admit and what to preempt

When memory caps the batch, the scheduler decides which waiting request to admit next. For a single server and a set of jobs available together, ordering by shortest processing time minimizes the mean completion time: if a longer job $i$ immediately precedes a shorter job $j$, exchanging them shortens $j$'s completion by $x_i$ and lengthens $i$'s by $x_j<x_i$, so the sum falls. With arrivals and preemption allowed, shortest-remaining-processing-time is optimal for mean response time (Schrage, 1968, cited from knowledge). An LLM server does not know output lengths in advance, so it can only order by a *predicted* length, from a classifier on the prompt or the request's declared limit. Ordering by prediction reduces the mean and median latency, degrades gracefully with prediction noise, and penalizes long requests, whose tail latency grows and which can starve under sustained load without an aging rule. A fairness policy such as the virtual-token counter of Sheng et al. (2023, abstract) instead equalizes service across clients rather than minimizing the mean. The objective (mean, tail, per-client fairness) decides the policy; none is best for all three.

**Preemption: swap or recompute.** When the cache pool is exhausted, a running sequence of $S$ tokens can be preempted by copying its cache to host memory and back, which costs about $2Sc/\mathrm{BW}_{\mathrm{host}}$, or by discarding the cache and recomputing it by prefill later, which costs about $2PS/F_{\mathrm{eff}}$ plus attention. The ratio

$$
\frac{t_{\mathrm{recompute}}}{t_{\mathrm{swap}}}\approx\frac{P\thinspace\mathrm{BW}_{\mathrm{host}}}{F_{\mathrm{eff}}\thinspace c}
$$

does not depend on $S$ to first order, so the choice is a property of the model and the machine. For the 70B GQA model with $c=327{,}680$ bytes per token on eight GPUs at 50% of peak and 25 GB/s of host bandwidth per GPU, recomputing a token costs 35.4 µs and swapping it out and in 3.28 µs, a ratio of 10.8. Without GQA the cache would be eight times larger and the ratio 1.3, so small models with large caches and slow host links can favour recomputation. Swapping also consumes host memory and link bandwidth shared with other transfers, and recomputation consumes accelerator time that other requests need; the per-token ratio is the starting point, not the decision.

### Laboratory: queueing formulas and a batched server

```python
# Queueing laboratory: Pollaczek-Khinchine, M/M/1 tails, Kingman, Erlang C sizing,
# a continuously batched server as a birth-death chain, and admission order.
import numpy as np, math

s44_rng = np.random.default_rng(4401)

def s44_fcfs_waits(inter, serv):
    """Lindley recursion: W_{k+1} = max(0, W_k + S_k - A_{k+1})."""
    w = np.empty(len(serv)); w[0] = 0.0
    for k in range(len(serv) - 1):
        w[k + 1] = max(0.0, w[k] + serv[k] - inter[k + 1])
    return w

# 1. M/G/1: mean wait lambda E[X^2] / (2(1-rho)) for three service laws with mean 1, rho = 0.8.
s44_n = 400_000; s44_lam = 0.8
s44_inter = s44_rng.exponential(1 / s44_lam, s44_n)
s44_laws = {"deterministic": np.ones(s44_n),
            "exponential": s44_rng.exponential(1.0, s44_n),
            "mixture 0.5/5.5": np.where(s44_rng.random(s44_n) < 0.9, 0.5, 5.5)}
for s44_name, s44_serv in s44_laws.items():
    s44_w = s44_fcfs_waits(s44_inter, s44_serv)[20_000:]
    s44_pk = s44_lam * np.mean(s44_serv ** 2) / (2 * (1 - s44_lam * np.mean(s44_serv)))
    print(f"M/G/1 {s44_name:16s}: simulated mean wait {s44_w.mean():.3f}, Pollaczek-Khinchine {s44_pk:.3f}")
    assert abs(s44_w.mean() - s44_pk) / s44_pk < 0.08

# 2. M/M/1 response-time tail: T ~ Exp(mu - lambda), so p99 = ln(100)/(mu - lambda).
s44_resp = s44_fcfs_waits(s44_inter, s44_laws["exponential"]) + s44_laws["exponential"]
s44_p99 = np.quantile(s44_resp[20_000:], 0.99)
print(f"M/M/1 rho=0.8: p99 response {s44_p99:.2f} service times, theory {math.log(100) / 0.2:.2f}; mean {s44_resp[20_000:].mean():.2f}, theory {1 / 0.2:.2f}")
assert abs(s44_p99 - math.log(100) / 0.2) / (math.log(100) / 0.2) < 0.06

# 3. Kingman: bursty arrivals (hyperexponential, squared CV 4) and exponential service.
def s44_hyperexp(mean, scv, n, rng):
    p = 0.5 * (1 + math.sqrt((scv - 1) / (scv + 1)))          # balanced-means H2
    m1, m2 = mean / (2 * p), mean / (2 * (1 - p))
    return np.where(rng.random(n) < p, rng.exponential(m1, n), rng.exponential(m2, n))
s44_burst = s44_hyperexp(1 / s44_lam, 4.0, s44_n, s44_rng)
s44_wk = s44_fcfs_waits(s44_burst, s44_rng.exponential(1.0, s44_n))[20_000:]
s44_king = s44_lam / (1 - s44_lam) * (np.var(s44_burst) * s44_lam ** 2 + 1) / 2 * 1.0
print(f"G/M/1 bursty arrivals (ca^2={np.var(s44_burst) * s44_lam ** 2:.2f}): simulated mean wait {s44_wk.mean():.2f}, Kingman {s44_king:.2f}, Poisson-arrival value {0.8 / 0.2:.2f}")

# 4. Erlang C: probability of waiting and replica sizing for a waiting-time objective.
def s44_erlang_c(c, a):
    b = 1.0
    for k in range(1, c + 1): b = a * b / (k + a * b)         # Erlang B recursion, stable for large c
    return c * b / (c - a * (1 - b))
def s44_mmc_sim(c, lam, mu, n, rng):
    arr = np.cumsum(rng.exponential(1 / lam, n)); free = np.zeros(c); waits = np.empty(n)
    serv = rng.exponential(1 / mu, n)
    for i in range(n):
        j = free.argmin(); start = max(arr[i], free[j]); waits[i] = start - arr[i]; free[j] = start + serv[i]
    return waits
s44_c, s44_a = 10, 8.0                                         # 10 servers, offered load 8 Erlangs
s44_ws = s44_mmc_sim(s44_c, s44_a, 1.0, 200_000, s44_rng)[10_000:]
print(f"M/M/10, a=8: P(wait) simulated {np.mean(s44_ws > 0):.3f}, Erlang C {s44_erlang_c(s44_c, s44_a):.3f}; "
      f"mean wait {s44_ws.mean():.3f}, theory {s44_erlang_c(s44_c, s44_a) / (s44_c - s44_a):.3f}")
assert abs(np.mean(s44_ws > 0) - s44_erlang_c(s44_c, s44_a)) < 0.02
# Sizing: smallest c with P(Wq > t) = C(c,a) exp(-(c mu - lambda) t) <= 1%, t = 0.25 service times.
for s44_load in (8.0, 80.0, 800.0):
    c = int(s44_load) + 1
    while s44_erlang_c(c, s44_load) * math.exp(-(c - s44_load) * 0.25) > 0.01: c += 1
    print(f"offered load {s44_load:5.0f}: replicas needed {c}, utilization {s44_load / c:.3f}, "
          f"headroom {(c - s44_load) / math.sqrt(s44_load):.2f} sqrt(a)")

# 5. A continuously batched server as a birth-death chain. Iteration time a + b n for n active
#    sequences (n <= Bmax); output lengths geometric with mean Lbar, so the departure rate with n
#    in service is n / (Lbar (a + b n)).
s44_a_it, s44_b_it, s44_Bmax, s44_Lbar = 0.020, 0.0005, 64, 200.0     # 20 ms + 0.5 ms per sequence
def s44_bd_mean_response(lam, nmax=3000):
    mu = lambda n: min(n, s44_Bmax) / (s44_Lbar * (s44_a_it + s44_b_it * min(n, s44_Bmax)))
    logp = [0.0]
    for n in range(1, nmax): logp.append(logp[-1] + math.log(lam) - math.log(mu(n)))
    p = np.exp(np.array(logp) - max(logp)); p /= p.sum()
    return (np.arange(nmax) * p).sum() / lam
s44_cap = s44_Bmax / (s44_Lbar * (s44_a_it + s44_b_it * s44_Bmax))
print(f"batched server capacity {s44_cap:.3f} requests/s (unbatched {1 / (s44_Lbar * (s44_a_it + s44_b_it)):.3f})")
def s44_iter_sim(lam, horizon, rng, lengths="geometric", policy="fcfs", pred_sigma=0.0, Bmax=s44_Bmax):
    t = 0.0; arrivals = np.cumsum(rng.exponential(1 / lam, int(lam * horizon * 1.2) + 10))
    arrivals = arrivals[arrivals < horizon]
    if lengths == "geometric": L = rng.geometric(1 / s44_Lbar, len(arrivals))
    else: L = np.maximum(1, rng.lognormal(np.log(s44_Lbar) - 0.5 * 1.2 ** 2, 1.2, len(arrivals)).astype(int))
    pred = L * np.exp(pred_sigma * rng.normal(size=len(L)))
    nxt = 0; waiting = []; active = {}; done = np.full(len(arrivals), np.nan)
    while nxt < len(arrivals) or waiting or active:
        while nxt < len(arrivals) and arrivals[nxt] <= t: waiting.append(nxt); nxt += 1
        if not waiting and not active: t = arrivals[nxt]; continue
        if waiting and len(active) < Bmax:
            if policy == "sjf": waiting.sort(key=lambda i: pred[i])
            while waiting and len(active) < Bmax:
                i = waiting.pop(0); active[i] = L[i]
        t += s44_a_it + s44_b_it * len(active)
        for i in list(active):
            active[i] -= 1
            if active[i] == 0: done[i] = t; del active[i]
    resp = done - arrivals
    return resp[len(resp) // 10:]
for s44_rho in (0.5, 0.8, 0.9):
    lam = s44_rho * s44_cap
    sim = s44_iter_sim(lam, 6000, np.random.default_rng(4402)).mean()
    simln = s44_iter_sim(lam, 6000, np.random.default_rng(4403), lengths="lognormal").mean()
    print(f"load {s44_rho:.1f} of capacity: mean response birth-death {s44_bd_mean_response(lam):.2f} s, "
          f"iteration simulation {sim:.2f} s (geometric lengths), {simln:.2f} s (log-normal lengths)")

# 6. Admission order when memory caps the batch: FCFS vs shortest-predicted-first.
s44_lam6 = 0.9 * 8 / (s44_Lbar * (s44_a_it + s44_b_it * 8))
for s44_pol, s44_sig in (("fcfs", 0.0), ("sjf", 0.0), ("sjf", 0.5), ("sjf", 1.5)):
    r = s44_iter_sim(s44_lam6, 20000, np.random.default_rng(4404), lengths="lognormal", policy=s44_pol, pred_sigma=s44_sig, Bmax=8)
    print(f"Bmax=8, load 0.9, {s44_pol} (prediction noise {s44_sig}): mean {r.mean():6.1f} s, p50 {np.median(r):6.1f} s, p99 {np.quantile(r, 0.99):7.1f} s")

# 7. Preemption: swap the cache over the host link or recompute it by prefill.
s44_P, s44_kv, s44_gpus = 70e9, 327_680, 8
s44_F = s44_gpus * 989e12 * 0.5; s44_pcie = s44_gpus * 25e9
s44_rec = 2 * s44_P / s44_F; s44_swp = 2 * s44_kv / s44_pcie
print(f"per token: recompute {s44_rec * 1e6:.1f} us vs swap out+in {s44_swp * 1e6:.2f} us (ratio {s44_rec / s44_swp:.1f}); "
      f"without GQA (8x cache) ratio {s44_rec / (8 * s44_swp):.1f}")
```

**Measured results.** At utilization 0.8 with mean service time one, the simulated mean waits were 2.006, 3.996 and 6.390 for deterministic, exponential and two-point mixture service, against Pollaczek–Khinchine values of 2.000, 3.994 and 6.475; the mixture converges slowly because rare long services dominate. The M/M/1 99th-percentile response was 22.47 service times against $\ln100/0.2=23.03$, with mean 5.00 against 5.00. With hyperexponential arrivals of squared coefficient of variation 3.91, the mean wait was 10.07 against Kingman's 9.81 and 4.00 for Poisson arrivals at the same load. For ten servers at eight Erlangs, the probability of waiting was 0.416 against Erlang C's 0.409, and the mean wait 0.212 against 0.205. Meeting $P(W_q>0.25)\le1\%$ needed 14 servers at 8 Erlangs (utilization 0.571), 92 at 80 (0.870) and 816 at 800 (0.980): the excess capacity grew from 6 to 12 to 16 servers, far slower than the load. The batched server's capacity was 6.154 requests per second against 0.244 unbatched. At loads of 0.5, 0.8 and 0.9 of capacity, the birth–death chain predicted mean response times of 5.92, 8.08 and 9.41 s; the iteration-level simulation gave 5.80, 7.98 and 9.26 s with geometric lengths and 5.93, 8.09 and 10.20 s with log-normal lengths of the same mean, so the chain is accurate for this model below 0.8 and optimistic for heavy-tailed lengths near saturation. With a batch cap of 8 at load 0.9 and log-normal lengths, FCFS admission gave mean, median and 99th-percentile response times of 12.2, 8.4 and 50.8 s; shortest-predicted-first with exact predictions gave 6.9, 3.1 and 62.8 s, and with log-normal prediction noise of 0.5 and 1.5, 7.1, 3.2, 64.9 s and 7.9, 3.4, 73.9 s. Ordering by prediction halved the mean even with noisy predictions and raised the 99th percentile by 24% to 45%, the trade-off the theory predicts. The preemption arithmetic gave 35.4 µs to recompute and 3.28 µs to swap a token (ratio 10.8), and a ratio of 1.3 without GQA.

### Prefix-cache hit rates and cache-aware routing

The value of a prefix cache is its hit rate, which depends on the popularity distribution of prefixes and on capacity. Under the independent reference model, prefix $i$ is requested with probability $q_i$ per request, independently. Che, Tung and Wang's approximation (2002, cited from knowledge) for an LRU cache holding $K$ items introduces a characteristic time $T_C$, the time an item survives in the cache after its last request, defined by $\sum_i(1-e^{-q_iT_C})=K$; item $i$ is in the cache at a request with probability $1-e^{-q_iT_C}$, so the hit rate is

$$
h(K)=\sum_iq_i\big(1-e^{-q_iT_C}\big).
$$

The approximation is accurate for large catalogues and is easy to evaluate for any popularity law. For Zipf-like popularity, $h$ grows sublinearly in $K$: doubling the cache gives less than double the hits, and the marginal value of capacity falls as the tail of rarely used prefixes is reached. Prefix caches hold blocks of different sizes, so in practice $K$ is a byte budget and items are weighted by their size; the same characteristic-time reasoning applies with bytes.

Routing changes the effective capacity. With $R$ replicas each holding $K$ items, random routing sends every prefix to every replica, so each cache sees the full popularity distribution and the hit rate is $h(K)$. Routing by a hash of the prefix sends each prefix to one replica, so the replicas partition the catalogue and the system behaves like one cache of $RK$ items, with hit rate close to $h(RK)$. The price is load imbalance: the replica that owns the most popular prefixes receives more than its share of the traffic, and a single prefix with probability $q_1>1/R$ cannot be balanced at all. Practical routers (SGLang's cache-aware load balancer, described in its documentation and cited from knowledge; Preble's distributed prompt scheduling and Mooncake's KV-cache-centric scheduling, at abstract level) combine the two, routing by prefix while the target replica's load is within a bound and falling back to the least-loaded replica otherwise, and replicate very popular prefixes. Exact prefix matching also requires every input that affects the cache (model version, adapter, position convention, multimodal content) to be part of the key, as derived earlier.

### When disaggregation raises goodput

Colocating prefill and decode on the same accelerators couples their latencies: a prefill chunk added to an iteration lengthens that iteration for every decoding sequence, and decode iterations delay the next prefill chunk. Disaggregation removes the coupling at the cost of a cache transfer and a split of the hardware. A first model makes the trade-off explicit. With $G_p$ prefill accelerators each serving whole prompts first-come-first-served, the prefill pool is an M/G/$G_p$ queue whose service time is the prefill time $\kappa S$ of a prompt of length $S$, so TTFT is the queueing delay of the Pollaczek–Khinchine or Erlang analysis above plus $\kappa S$ plus the transfer. The decode pool is the batched server of the previous model, whose TPOT is $a+b\thinspace\mathbb E[n]$ and is untouched by prefill. In the colocated system, each iteration that carries $m$ prefill tokens lasts $a+bn+\kappa m$, so TPOT inflates by the prefill tokens per iteration and TTFT grows with chunking.

The consequence is that the benefit depends on the service-level objective. When the TPOT objective is tight relative to $a$, any prefill added to decode iterations violates it, and a separate decode pool can run at high concurrency while still meeting it. When TPOT is loose and TTFT tight, colocation lets every accelerator take part in prefill, while a disaggregated system with a fixed split has fewer prefill servers. DistServe (Zhong et al., 2024, abstract) chooses the number of prefill and decode instances and the parallelism of each to maximize goodput, the request rate at which a target fraction of requests meets both objectives, and reports large gains on its workloads; Splitwise and Mooncake make the same split for cost and for KV-cache-centric scheduling. DeepSeek-V3 deploys its MoE model with separate prefill units of 32 GPUs (expert parallelism 32) and decode units of 320 GPUs (expert parallelism 320, one expert per GPU, with 64 GPUs hosting redundant and shared experts), and duplicates high-load experts based on load statistics refreshed about every ten minutes (Section 3.4, checked in the HTML version). The disaggregation there also lets each stage use the expert-parallel degree its batch size needs.

### Speculation with several drafts, and under batching

**Several drafts.** A single draft is accepted with probability $1-\mathrm{TV}(p,q)$. Proposing $k$ independent drafts from $q$ and verifying them in turn with *recursive* rejection keeps exactness and raises acceptance. Let $r_1=p$. At round $j$, draw $x\sim q$ and accept it with probability $\min(1,r_j(x)/q(x))$; on rejection set $r_{j+1}=\max(r_j-q,0)/\beta_j$, where $\beta_j=\sum_x\max(r_j(x)-q(x),0)$ is the rejection probability; after $k$ rejections, sample from $r_{k+1}$. Each round is an ordinary speculative step whose target is $r_j$, so by the single-draft identity it outputs $x$ with probability $\min(q,r_j)(x)$ and otherwise passes to round $j+1$ with total mass $\beta_jr_{j+1}(x)=\max(r_j(x)-q(x),0)$. Since $\min(q,r_j)+\max(r_j-q,0)=r_j$, induction from the last round shows the output distribution is $r_1=p$. The acceptance probability after $k$ rounds is $1-\prod_j\beta_j$. SpecInfer verifies trees of drafts with a rule of this kind (cited from knowledge), SpecTr chooses the acceptance rule by optimal transport over the set of drafts (abstract); Hu et al. (2025, abstract) study the optimal acceptance rate for multiple drafts. Block verification (Sun et al., 2024, abstract) instead verifies a single block of $\gamma$ drafts jointly and proves that its expected number of accepted tokens is optimal among valid verification rules and never worse than token-by-token verification, with reported wall-clock gains of 5% to 8%.

**Batching limits speculation.** Speculation trades extra arithmetic for fewer weight reads, so it pays only while verification is memory-bound. With the roofline step time $t(m)=\max(W/\mathrm{BW},\thinspace2Pm/F)$ for $m$ tokens in a forward pass, a batch of $B$ sequences each verifying $\gamma+1$ tokens costs $t(B(\gamma+1))$, and the drafts cost $\gamma t_q(B)$. The speedup over ordinary decoding is

$$
\frac{\mathbb E[N]\thinspace t(B)}{t(B(\gamma+1))+\gamma t_q(B)},
$$

with $\mathbb E[N]$ the expected tokens per verification. While $B(\gamma+1)$ is below the ridge $m^\star=WF/(2P\thinspace\mathrm{BW})$, the verification costs the same as one step and the speedup is $\mathbb E[N]/(1+\gamma t_q/t)$; once $B(\gamma+1)$ exceeds the ridge, verification cost grows linearly and the speedup falls below one at a batch size near $m^\star\mathbb E[N]/(\gamma+1)$, ignoring the draft cost. Engines therefore disable or shorten speculation at high load, and drafts that reuse the target's features (EAGLE, EAGLE-2's dynamic draft trees, EAGLE-3's multi-layer feature fusion with "training-time test") aim to raise $\mathbb E[N]$ enough to keep a gain at moderate batch sizes; EAGLE-3 reports up to 6.5 times speedup and a 1.38 times throughput gain at batch 64 in SGLang (abstract).

### KV-cache compression

**Quantization axis.** The keys of many trained models have a few channels with large magnitude across all tokens, while the values have no such channel structure. A per-token scale for keys is set by the outlier channels and leaves the ordinary channels with a coarse grid, whereas a per-channel scale (computed over a group of tokens) adapts to each channel. Values enter the output as a convex combination, so their per-token errors average out. This is the argument behind KIVI's choice of per-channel quantization for keys and per-token quantization for values at 2 bits (Liu et al., 2024, abstract); KVQuant adds per-channel pre-RoPE key quantization and non-uniform levels (abstract). Errors in keys act through the softmax, so the right metric is the change in attention weights, for example their total variation, not the error of the keys themselves.

**Eviction.** Keeping only a subset $S$ of the cached tokens and renormalizing the attention over them gives an output $\hat o=\sum_{i\in S}a_iv_i/A_S$, where $A_S=\sum_{i\in S}a_i$ is the retained attention mass. Writing $o=A_S\hat o+\sum_{i\notin S}a_iv_i$,

$$
\Vert o-\hat o\Vert=\Big\Vert\sum_{i\notin S}a_iv_i-(1-A_S)\hat o\Big\Vert\le2(1-A_S)\max_i\Vert v_i\Vert.
$$

The error is controlled by the evicted attention mass, so a good eviction policy keeps the tokens with the largest attention. Attention sinks (Xiao et al., 2023, abstract), early tokens that receive large attention regardless of content, explain why a pure sliding window fails and keeping the first few tokens plus a window works; heavy-hitter policies such as H2O (abstract) keep tokens with large accumulated attention. The bound uses the attention of the current query, which an online policy does not know in advance; policies estimate it from past queries, and tokens that become important later (a fact needed at the end of a long document) are the failure case.

### Laboratory: caches, goodput, multi-draft speculation and KV compression

```python
# Prefix-cache hit rates and routing, colocated vs disaggregated goodput, multi-draft
# speculative sampling, the batch-size limit of speculation, and KV-cache compression.
import numpy as np, math
from collections import OrderedDict
from scipy import optimize

# 1. LRU hit rate under Zipf popularity: simulation vs the Che approximation.
s44b_rng = np.random.default_rng(4411)
s44b_items, s44b_alpha, s44b_K = 10_000, 0.9, 500
s44b_q = 1 / np.arange(1, s44b_items + 1) ** s44b_alpha; s44b_q /= s44b_q.sum()
def s44b_che(q, K):
    Tc = optimize.brentq(lambda T: np.sum(1 - np.exp(-q * T)) - K, 1e-9, 1e12)
    return float(np.sum(q * (1 - np.exp(-q * Tc))))
def s44b_lru(stream, K):
    cache = OrderedDict(); hits = 0
    for x in stream:
        if x in cache: hits += 1; cache.move_to_end(x)
        else:
            cache[x] = True
            if len(cache) > K: cache.popitem(last=False)
    return hits / len(stream)
s44b_stream = s44b_rng.choice(s44b_items, 400_000, p=s44b_q)
s44b_sim = s44b_lru(s44b_stream[50_000:], s44b_K)
print(f"LRU, Zipf({s44b_alpha}) over {s44b_items} prefixes, capacity {s44b_K}: simulated hit rate {s44b_sim:.3f}, Che {s44b_che(s44b_q, s44b_K):.3f}")
assert abs(s44b_sim - s44b_che(s44b_q, s44b_K)) < 0.01
# Routing over 8 replicas: random routing (each cache sees all prefixes) vs prefix-hash affinity.
s44b_R = 8
s44b_rand = np.mean([s44b_lru(s44b_stream[50_000:][s44b_rng.integers(0, s44b_R, 350_000) == r], s44b_K) for r in range(2)])
s44b_owner = s44b_rng.integers(0, s44b_R, s44b_items)
s44b_aff_hits = []; s44b_loads = []
for r in range(s44b_R):
    sub = s44b_stream[50_000:][s44b_owner[s44b_stream[50_000:]] == r]
    s44b_aff_hits.append(s44b_lru(sub, s44b_K) * len(sub)); s44b_loads.append(len(sub))
s44b_aff = sum(s44b_aff_hits) / sum(s44b_loads)
print(f"8 replicas: hit rate random routing {s44b_rand:.3f} (Che {s44b_che(s44b_q, s44b_K):.3f}), hash affinity {s44b_aff:.3f} "
      f"(Che with 8x capacity {s44b_che(s44b_q, 8 * s44b_K):.3f}); busiest replica gets {max(s44b_loads) / sum(s44b_loads):.3f} of traffic "
      f"(top prefix alone {s44b_q[0]:.3f})")

# 2. Goodput of two GPUs: colocated (each serves half the traffic, prefill and decode mixed)
#    vs disaggregated (one prefill GPU, one decode GPU). Synthetic cost model of one GPU:
#    decode iteration 15 ms + 0.2 ms per sequence; prefill 0.08 ms per prompt token (chunked
#    in the colocated case into chunks of at most 512 tokens added to the iteration);
#    KV transfer 2 ms per request in the disaggregated case.
s44b_dec_a, s44b_dec_b, s44b_pf, s44b_chunk, s44b_xfer = 0.015, 0.0002, 0.00008, 512, 0.002
def s44b_requests(lam, horizon, rng):
    arr = np.cumsum(rng.exponential(1 / lam, int(lam * horizon * 1.3) + 10)); arr = arr[arr < horizon]
    S = np.clip(rng.lognormal(np.log(1500), 0.8, len(arr)).astype(int), 50, 16000)
    L = np.clip(rng.lognormal(np.log(250), 0.7, len(arr)).astype(int), 5, 4000)
    return arr, S, L
def s44b_colocated(arr, S, L):
    """One GPU, iteration-level: each iteration runs all decodes plus up to one chunk of prefill (FCFS)."""
    n = len(arr); t = 0.0; nxt = 0; queue = []; left = {}; dec = {}; first = np.full(n, np.nan); fin = np.full(n, np.nan)
    while nxt < n or queue or dec:
        while nxt < n and arr[nxt] <= t: queue.append(nxt); left[nxt] = S[nxt]; nxt += 1
        if not queue and not dec: t = arr[nxt]; continue
        budget = s44b_chunk; pf_tokens = 0; completed = []
        for i in queue:
            take = min(budget, left[i]); left[i] -= take; budget -= take; pf_tokens += take
            if left[i] == 0: completed.append(i)
            if budget == 0: break
        t += s44b_dec_a + s44b_dec_b * len(dec) + s44b_pf * pf_tokens
        for i in list(dec):
            dec[i] -= 1
            if dec[i] == 0: fin[i] = t; del dec[i]
        for i in completed:
            queue.remove(i); first[i] = t; dec[i] = L[i] - 1
            if dec[i] == 0: fin[i] = t; del dec[i]
    return first - arr, (fin - first) / np.maximum(L - 1, 1)
def s44b_disaggregated(arr, S, L):
    n = len(arr); first = np.full(n, np.nan); fin = np.full(n, np.nan)
    free = 0.0                                                  # prefill GPU: FCFS, whole prompts
    ready = np.empty(n)
    for i in range(n):
        start = max(arr[i], free); free = start + s44b_pf * S[i]; first[i] = free; ready[i] = free + s44b_xfer
    order = np.argsort(ready); t = 0.0; k = 0; dec = {}
    while k < n or dec:
        while k < n and ready[order[k]] <= t: i = order[k]; dec[i] = L[i] - 1; k += 1
        if not dec: t = ready[order[k]]; continue
        t += s44b_dec_a + s44b_dec_b * len(dec)
        for i in list(dec):
            dec[i] -= 1
            if dec[i] <= 0: fin[i] = t; del dec[i]
    return first - arr, (fin - ready) / np.maximum(L - 1, 1)
def s44b_attain(ttft, tpot, slo_ttft, slo_tpot):
    k = len(ttft) // 10
    return np.mean((ttft[k:] <= slo_ttft) & (tpot[k:] <= slo_tpot))
def s44b_goodput(kind, slo_ttft, slo_tpot, target=0.9):
    best = 0.0
    for lam in np.arange(0.5, 8.01, 0.25):                     # total requests/s over two GPUs
        rng = np.random.default_rng(4412)
        if kind == "colocated":
            arr, S, L = s44b_requests(lam / 2, 1500, rng); ttft, tpot = s44b_colocated(arr, S, L)
        else:
            arr, S, L = s44b_requests(lam, 1500, rng); ttft, tpot = s44b_disaggregated(arr, S, L)
        if s44b_attain(ttft, tpot, slo_ttft, slo_tpot) >= target: best = lam
        else: break
    return best
for s44b_slo in ((1.0, 0.025), (2.5, 0.040), (1.0, 0.100)):
    g_co = s44b_goodput("colocated", *s44b_slo); g_di = s44b_goodput("disaggregated", *s44b_slo)
    print(f"SLO TTFT<={s44b_slo[0]} s and TPOT<={s44b_slo[1] * 1000:.0f} ms for 90% of requests: goodput of two GPUs "
          f"colocated {g_co:.2f} req/s, disaggregated {g_di:.2f} req/s")

# 3. Multi-draft speculative sampling with recursive rejection: exact, and acceptance grows with k.
s44b_p = np.array([0.35, 0.25, 0.15, 0.10, 0.08, 0.05, 0.02]); s44b_qd = np.array([0.10, 0.30, 0.25, 0.05, 0.15, 0.10, 0.05])
def s44b_multidraft(p, q, k, n, rng):
    out = np.empty(n, int); accepted = 0
    for t in range(n):
        res = p.copy(); done = False
        for _ in range(k):
            x = rng.choice(len(q), p=q)
            if rng.random() < min(1.0, res[x] / q[x]):
                out[t] = x; done = True; accepted += 1; break
            res = np.maximum(res - q, 0); res /= res.sum()      # residual after this rejection
        if not done: out[t] = rng.choice(len(res), p=res)
    return out, accepted / n
s44b_rng3 = np.random.default_rng(4413)
for s44b_k in (1, 2, 4):
    out, acc = s44b_multidraft(s44b_p, s44b_qd, s44b_k, 100_000, s44b_rng3)
    emp = np.bincount(out, minlength=len(s44b_p)) / len(out)
    print(f"{s44b_k} drafts: acceptance {acc:.3f}, max |empirical - target| {np.abs(emp - s44b_p).max():.4f}")
    assert np.abs(emp - s44b_p).max() < 0.006
print(f"single-draft acceptance theory 1 - TV = {np.minimum(s44b_p, s44b_qd).sum():.3f}")

# 4. Speculation stops paying when verification becomes compute-bound (roofline cost model).
s44b_W, s44b_P, s44b_BW, s44b_F = 140e9, 70e9, 3.35e12 * 8, 989e12 * 8 * 0.6
def s44b_step(tokens): return max(s44b_W / s44b_BW, 2 * s44b_P * tokens / s44b_F)
def s44b_speedup(B, gamma=4, alpha=0.8, draft_frac=0.05):
    tokens = sum(alpha ** i for i in range(gamma + 1))
    spec = s44b_step(B * (gamma + 1)) + gamma * draft_frac * s44b_step(B)
    return tokens * s44b_step(B) / spec
for s44b_B in (1, 16, 32, 64, 128, 512):
    print(f"batch {s44b_B:4d}: speculative speedup {s44b_speedup(s44b_B):.2f} (gamma 4, alpha 0.8, draft 5% of target)")
s44b_cross = optimize.brentq(lambda B: s44b_speedup(B) - 1, 1, 4000)
print(f"speedup falls to 1 at batch {s44b_cross:.0f}; ridge of the cost model {s44b_W / s44b_BW * s44b_F / (2 * s44b_P):.0f} tokens per step")

# 5. KV-cache compression. (a) Keys with outlier channels: per-token vs per-channel scales.
s44b_rng5 = np.random.default_rng(4415)
s44b_T, s44b_d = 1024, 64
s44b_Kc = s44b_rng5.normal(size=(s44b_T, s44b_d)); s44b_Kc[:, [3, 17]] *= 15        # two outlier channels
s44b_Vc = s44b_rng5.normal(size=(s44b_T, s44b_d))
s44b_qs = s44b_rng5.normal(size=(64, s44b_d))
def s44b_attn(Q, K, V):
    s = Q @ K.T / math.sqrt(K.shape[1]); s -= s.max(1, keepdims=True); a = np.exp(s); a /= a.sum(1, keepdims=True)
    return a @ V, a
def s44b_quant(X, bits, axis):
    lo = X.min(axis, keepdims=True); hi = X.max(axis, keepdims=True); st = (hi - lo) / (2 ** bits - 1)
    return np.round((X - lo) / st) * st + lo
s44b_ref, s44b_A = s44b_attn(s44b_qs, s44b_Kc, s44b_Vc)
for s44b_bits in (4, 2):
    for s44b_name, s44b_ax in (("per-token", 1), ("per-channel", 0)):
        _, a = s44b_attn(s44b_qs, s44b_quant(s44b_Kc, s44b_bits, s44b_ax), s44b_Vc)
        print(f"{s44b_bits}-bit keys, {s44b_name:11s} scales: mean total variation of attention weights {0.5 * np.abs(a - s44b_A).sum(1).mean():.3f}")
# (b) Eviction: the output error is at most 2 (evicted attention mass) max ||v||.
s44b_logits = s44b_rng5.normal(size=(64, s44b_T)) * 2.5; s44b_logits[:, 0] += 8.0      # a sink token
s44b_logits[:, s44b_rng5.choice(s44b_T, 20, replace=False)] += 5.0                       # a few heavy hitters
s44b_Aw = np.exp(s44b_logits - s44b_logits.max(1, keepdims=True)); s44b_Aw /= s44b_Aw.sum(1, keepdims=True)
s44b_Vs = s44b_Vc.copy(); s44b_Vs[0] *= 0.02                                              # the sink carries a near-zero value
s44b_o = s44b_Aw @ s44b_Vs
s44b_vmax = np.linalg.norm(s44b_Vs, axis=1).max(); s44b_budget = 128
s44b_heavy = np.argsort(-s44b_Aw.sum(0))[:s44b_budget]
for s44b_name, s44b_keep in (("recent window", np.arange(s44b_T - s44b_budget, s44b_T)),
                             ("sink + window", np.r_[0, np.arange(s44b_T - s44b_budget + 1, s44b_T)]),
                             ("heavy hitters", s44b_heavy)):
    a = s44b_Aw[:, s44b_keep]; mass = a.sum(1)
    oh = (a / mass[:, None]) @ s44b_Vs[s44b_keep]
    err = np.linalg.norm(oh - s44b_o, axis=1); bound = 2 * (1 - mass) * s44b_vmax
    assert np.all(err <= bound + 1e-12)
    print(f"keep {s44b_budget} of {s44b_T} by {s44b_name:13s}: retained mass {mass.mean():.3f}, mean relative output error "
          f"{(err / np.linalg.norm(s44b_o, axis=1)).mean():.3f}, mean error {err.mean():.3f} <= mean bound {bound.mean():.3f}")
```

**Measured results.** *Prefix cache.* For 10,000 prefixes with Zipf(0.9) popularity and room for 500, LRU hit 0.456 of requests and the Che approximation predicted 0.455. Over eight replicas, random routing hit 0.457, while routing by prefix hash hit 0.798 (Che at eight times the capacity: 0.803); the busiest replica received 0.187 of the traffic against a fair share of 0.125, with the most popular prefix alone accounting for 0.064. *Disaggregation.* Under the synthetic cost model (decode iteration 15 ms plus 0.2 ms per sequence, prefill 0.08 ms per prompt token, prompts log-normal around 1,500 tokens, outputs around 250), two colocated GPUs sustained 2.00 requests per second with 90% of requests meeting TTFT ≤ 1 s and TPOT ≤ 25 ms, and a one-prefill, one-decode split sustained 3.50. With TTFT ≤ 2.5 s and TPOT ≤ 40 ms the figures were 4.00 and 4.75, and with TTFT ≤ 1 s and TPOT ≤ 100 ms both sustained 3.50: the advantage of disaggregation shrinks as the TPOT objective loosens. These numbers depend on the cost model, the 1:1 split and the chunk size; they illustrate the trade-off, not a measured engine. *Multi-draft speculation.* With one, two and four drafts, acceptance was 0.701, 0.745 and 0.814 (single-draft theory 0.700), and the output distribution matched the target to within 0.0015 in every case. *Batching.* Under the roofline cost model for the 70B example with $\gamma=4$, $\alpha=0.8$ and a draft costing 5% of a target step, the speedup was 2.80 up to batch 32, 1.68 at 64, 0.88 at 128 and 0.65 at 512; it fell to one at batch 112, against a ridge of 177 tokens per step. *KV compression.* With two key channels fifteen times larger than the rest, 4-bit keys changed the attention weights by a mean total variation of 0.244 with per-token scales and 0.124 with per-channel scales; at 2 bits the figures were 0.829 and 0.497. Keeping 128 of 1,024 cached tokens, a recent window retained 0.109 of the attention mass (mean relative output error 2.959), a sink plus window 0.291 (1.175) and the heavy hitters 0.795 (0.331); the derived bound held for every query. The heavy-hitter policy here is an oracle that uses the true attention of these queries, and relative errors above one mean the approximation is worse than outputting zero, which is what evicting most of the mass does.

### Research state, 2024–2026

Serving research has acquired a theory. Dai et al. (2025) establish throughput optimality of work-conserving batch schedulers in a fluid model; Jaillet et al. (2025) prove that no deterministic online algorithm has a constant competitive ratio for latency under KV-cache constraints with arbitrary arrivals and give an algorithm with a constant ratio under conditions; Ao et al. (2025) derive fluid-guided scheduling with memory constraints; and Li et al. (2026) show that a $c\mu$ priority rule, with an effective service rate combining compute, bandwidth and memory occupancy, is optimal in a fluid model (all at abstract level). On the systems side, FlashInfer provides customizable attention kernels for paged and ragged caches, NanoFlow overlaps compute-, memory- and network-bound operations inside a device, Llumnix migrates requests between replicas for load balance, and vAttention keeps virtually contiguous caches using the GPU's own paging instead of a block table (abstracts). For speculation, the EAGLE line, block verification and multi-draft acceptance theory are the main developments, and Sharma (2026, abstract) gives certificates of acceptance for the greedy and relaxed criteria that engines use in practice and exact sampling theory does not cover. What remains open is a predictive model of a real engine under heavy-tailed, bursty, multi-tenant traffic with prefix sharing, where the simple models above are accurate only in parts.

## Implementation laboratory

The correctness examples run on CPU or CUDA. The weight-stack timing section runs only when CUDA is available; the earlier RTX 3090 measurements are historical and are not CPU performance claims. It builds a small decoder with random weights, checks that KV-cached decoding reproduces full recomputation, measures decode-step time and throughput as a function of batch size for a 1.6B-parameter stack of weight matrices, simulates paged allocation against contiguous reservation, compares static and continuous batching, and checks the exactness and acceptance length of speculative sampling.

```python
import torch, torch.nn.functional as F, math, random
torch.manual_seed(0); dev = "cuda" if torch.cuda.is_available() else "cpu"

# 1. KV-cached decoding equals full recomputation (2-layer decoder with RoPE, random weights).
L_, h, nh = 2, 64, 4; dh = h // nh
W = [{k: torch.randn(h, h, device=dev) / math.sqrt(h) for k in ("q", "k", "v", "o")} for _ in range(L_)]
emb = torch.randn(100, h, device=dev)
def rope(x, pos):                                    # x: (heads, T, dh), pos: (T,)
    f = 1.0 / (10000 ** (torch.arange(0, dh, 2, device=dev) / dh)); ang = pos[:, None] * f[None]
    c, s = ang.cos(), ang.sin(); x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)
def forward(tokens, pos, cache=None):
    x = emb[tokens]
    for l, w in enumerate(W):
        q, k, v = ((x @ w[n]).view(-1, nh, dh).transpose(0, 1) for n in ("q", "k", "v"))
        q, k = rope(q, pos), rope(k, pos)
        if cache is not None:
            if l in cache: k, v = torch.cat([cache[l][0], k], 1), torch.cat([cache[l][1], v], 1)
            cache[l] = (k, v)
        allowed = torch.arange(k.shape[1], device=dev)[None, :] <= pos[:, None]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        x = x + o.transpose(0, 1).reshape(-1, h) @ w["o"]
    return x @ emb.T
prompt = torch.randint(0, 100, (12,), device=dev); seq = prompt.clone(); cache = {}
logits = forward(prompt, torch.arange(12, device=dev), cache)
for t in range(8):
    nxt = logits[-1].argmax()[None]; seq = torch.cat([seq, nxt])
    logits = forward(nxt, torch.tensor([len(seq) - 1], device=dev), cache)
full = forward(seq, torch.arange(len(seq), device=dev))
print("cached vs recomputed last logits, max diff:", (logits[-1] - full[-1]).abs().max().item())
assert torch.allclose(logits[-1], full[-1], atol=2e-4, rtol=2e-4)
chunk_cache = {}; chunk_logits = []
for start in range(0, len(seq), 5):
    chunk_logits.append(forward(seq[start:start+5], torch.arange(start, min(start+5, len(seq)), device=dev), chunk_cache))
chunk_logits = torch.cat(chunk_logits)
assert torch.allclose(chunk_logits, full, atol=2e-4, rtol=2e-4)
for layer in cache:
    for one_shot, chunked in zip(cache[layer], chunk_cache[layer]):
        assert torch.allclose(one_shot, chunked, atol=2e-4, rtol=2e-4)
print("cached chunked-prefill logits and KV entries agree with recomputation")

# 2. Decode step = read all weights: time vs batch for 24 layers of 4 [4096x4096] fp16 matrices (1.6B params).
if dev == "cuda":
    Ws = [torch.randn(4096, 4096, device=dev, dtype=torch.float16) for _ in range(24 * 4)]
    P = sum(w.numel() for w in Ws)
    def step(B):
        x = torch.randn(B, 4096, device=dev, dtype=torch.float16)
        for w in Ws: x = x @ w * 0.01
        return x
    for B in (1, 8, 32, 64, 128, 256, 512):
        for _ in range(3): step(B)
        torch.cuda.synchronize(); s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); [step(B) for _ in range(10)]; e.record(); torch.cuda.synchronize(); ms = s.elapsed_time(e) / 10
        print(f"B={B:4d}: step {ms:6.2f} ms, {B / ms * 1e3:8.0f} tok/s, weight-read bandwidth {2 * P / ms / 1e6:6.0f} GB/s, "
              f"{2 * P * B / ms / 1e9:5.1f} TFLOP/s")
    del Ws; torch.cuda.empty_cache()
else:
    print("CUDA weight-stack benchmark skipped: no usable CUDA device")

# 3. Paged versus contiguous KV allocation.
random.seed(0)
lens = [min(int(random.lognormvariate(6.0, 0.9)), 4096) for _ in range(2000)]  # final lengths, unknown in advance
block = 16
paged = sum(math.ceil(n / block) * block for n in lens); contiguous = len(lens) * 4096; used = sum(lens)
print(f"KV slots used {used}: paged allocates {paged} ({used / paged:.1%} utilized), max-length reservation {contiguous} ({used / contiguous:.1%})")

# 4. Static versus continuous batching (time in decode steps; batch capacity 32; all requests waiting at t=0).
outs = [min(int(random.expovariate(1 / 200)) + 1, 2000) for _ in range(512)]
static = sum(max(outs[i:i + 32]) for i in range(0, len(outs), 32))
slots, queue, t = [0] * 32, list(outs), 0
while queue or any(slots):
    for i in range(32):
        if slots[i] == 0 and queue: slots[i] = queue.pop()
    t += 1; slots = [max(0, s - 1) for s in slots]
print(f"total decode steps: static batching {static}, continuous batching {t} ({static / t:.2f}x fewer steps)")

# 5. Speculative sampling preserves the target distribution; tokens per target pass vs theory.
V = 6
p = torch.tensor([0.40, 0.25, 0.15, 0.10, 0.07, 0.03]); q = torch.tensor([0.25, 0.30, 0.20, 0.05, 0.15, 0.05])
alpha = torch.minimum(p, q).sum().item()
g = torch.Generator().manual_seed(1); N = 400_000
x = torch.multinomial(q, N, replacement=True, generator=g)
acc = torch.rand(N, generator=g) < (p[x] / q[x]).clamp(max=1)
resid = (p - q).clamp(min=0); resid /= resid.sum()
y = torch.where(acc, x, torch.multinomial(resid, N, replacement=True, generator=g))
emp = torch.bincount(y, minlength=V).float() / N
print("empirical output distribution:", [round(v, 4) for v in emp.tolist()], "| target:", p.tolist())
gamma = 4
accept_run = []
for _ in range(100_000):                              # i.i.d. acceptance with prob alpha at each of gamma drafts
    k = 0
    while k < gamma and random.random() < alpha: k += 1
    accept_run.append(k + 1)                          # accepted drafts + 1 token from the target (correction or bonus)
print(f"alpha = {alpha:.2f}: tokens per target pass {sum(accept_run) / len(accept_run):.3f}, theory {(1 - alpha ** (gamma + 1)) / (1 - alpha):.3f}")
print(f"KV bytes/token for Llama-2-70B-like GQA (L=80, n_kv=8, d=128, bf16): {2 * 80 * 8 * 128 * 2 / 1024:.0f} KiB")
```

**Measured results.** On the RTX 3090, KV-cached decoding reproduced the recomputed logits to $6.7\times10^{-6}$ in float32, which is rounding from a different order of operations. For the 1.6B-parameter weight stack, the decode step took 4.9 ms from batch 1 to batch 32, with an effective weight-read bandwidth of 662 to 683 GB/s, about 71% of the 936 GB/s peak. Throughput therefore grew almost linearly, from 206 to 6,787 tokens per second. The step time began to rise at batch 64 (5.3 ms) and doubled with the batch from 128 onward, saturating at 58 TFLOP/s and 18,000 tokens per second. That places the crossover between 64 and 128, consistent with the 3090's machine balance of about 76 FLOPs per byte. For 2,000 log-normally distributed sequence lengths, paged allocation with 16-token blocks used 98.8% of allocated slots, against 14.7% for reservation at the 4,096 maximum. With exponentially distributed output lengths (mean 200), continuous batching finished 512 requests in 3,652 decode steps, against 12,375 for static batches of 32, 3.4 times fewer steps. Speculative sampling produced an output distribution matching the target to within $\pm0.001$ over 400,000 samples. With $\alpha=0.80$ and $\gamma=4$, the simulated number of tokens per target pass was 3.357, against 3.362 from the formula. The simulation assumes independent acceptances, which real drafts violate.

## Interview questions with model answers

**"Why is decode memory-bound, and what is the crossover batch size?"** Each step reads all weights to do $2PB$ FLOPs, so intensity is about $B$ FLOPs per byte in 16-bit precision. It is memory-bound until $B$ exceeds the machine balance $F/\text{BW}$, about 300 on an H100. In practice, KV-cache reads push the crossover higher, because they are not amortized.

**"How big is the KV cache, and how do you reduce it?"** It is $2Ln_{\text{kv}}d_{\text{head}}$ elements per token: 320 KiB per token for a 70B GQA model in BF16. Reduce it with GQA or MQA, MLA, KV quantization, sliding-window or local layers, and prefix sharing.

**"Explain PagedAttention."** It allocates the KV cache in fixed blocks from a pool, with per-sequence block tables, so memory waste is at most one partial block per sequence and allocation follows actual length. This enables high concurrency, prefix sharing with reference counts, and preemption.

**"Prove that speculative decoding is exact."** The probability of emitting $x$ is $\min(p,q)$ from acceptance plus the rejection mass times the residual, $\max(0,p-q)$. The sum is $p(x)$.

**"Why does chunked prefill help TPOT?"** A long prefill in one iteration blocks all co-scheduled decodes. Chunking bounds each iteration's work, so decodes progress steadily.

**"Your TTFT p99 is bad but the median is fine. What do you look at?"** Look at queueing (utilization near capacity), long prompts without chunking, prefix-cache misses, preemption and recomputation under KV pressure, head-of-line blocking from large requests, and cold starts or autoscaling. Use traces of the slow requests.

**"When does speculative decoding not help?"** It does not help when the batch is already large enough to be compute-bound, when draft acceptance is low, or when the draft model's cost is not small relative to the target's.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Inference questions are increasingly common for research engineers, because serving cost and latency now constrain model design. The answers use nominal hardware figures for arithmetic only.

**Q1 (math). "Estimate the time per output token of a 70B model in bfloat16 served on 8 H100s with tensor parallelism, at batch size one."** Decoding at batch size one is memory-bound: each step reads all weights. The weights are $140$ GB, $17.5$ GB per GPU with 8-way tensor parallelism; at $3.35$ TB/s, reading them takes at least $5.2$ ms. The KV cache adds a little at short contexts (320 KiB per token for this model, Chapter 17, Q4, so 1.3 GB for a 4K context, split over 8 GPUs). Each layer also needs two all-reduces of a tiny activation, about $16$ KB, whose cost is dominated by latency, perhaps 10 to 20 μs each, so $160$ all-reduces add 2 to 3 ms. A realistic time per output token is therefore 8 to 10 ms, about 100 to 125 tokens per second for one user. Larger batches amortize the weight reads, so total throughput grows almost linearly with batch size until the KV-cache reads or the compute limit dominate; that crossover is the subject of the short questions above.

**Q2 (math). "Use Little's law to size a serving deployment."** In steady state, the average number of requests being served equals the arrival rate times the average time each spends in the system. If requests arrive at 20 per second and each takes on average 10 seconds (prefill plus generating 500 tokens at 20 ms per token), about 200 requests are in flight at any time. Each in-flight request holds its KV cache: with 320 KiB per token and 2,500 tokens of prompt plus output, about 0.8 GB per request, so 200 concurrent requests need about 160 GB of KV-cache memory, in addition to the weights. If one 8-GPU node with 640 GB of memory holds 140 GB of weights and leaves, say, 400 GB for the cache, it can hold about 500 such requests, so memory allows it; whether the latency target is met depends on the batch-size-dependent time per token, which rises as the batch grows. Little's law turns a traffic forecast into concurrency, and concurrency into memory, before any benchmarking.

**Q3 (depth). "Why is continuous batching so much better than static batching for LLM serving?"** With static batching, a batch of requests is formed and run until every request in it has finished; requests that finish early leave their slots idle, and new requests wait for the whole batch, so utilization falls and latency rises when output lengths vary, which they do by orders of magnitude (in the laboratory's simulation with log-normal output lengths and batches of 32, static batching keeps only 19% of the batch slots busy). Continuous (iteration-level) batching, introduced in Orca (Yu et al., 2022), reschedules at every decoding step: finished sequences leave the batch immediately and waiting requests join, so the batch stays full. Combined with paged KV-cache memory (PagedAttention, the short questions above), which removes fragmentation from variable-length caches, this raised throughput several-fold over earlier systems in reported benchmarks. The remaining scheduling problem is mixing prefill, which is compute-heavy, with decode steps of other requests, which chunked prefill and prefill–decode disaggregation (Q5) address.

**Q4 (depth). "What is prefix caching, and when does it pay off?"** Many requests share long prefixes: a system prompt, few-shot examples, a document being discussed in several turns, or earlier turns of a conversation. The KV cache for a shared prefix depends only on those tokens (with standard positional encodings starting at position zero), so it can be computed once and reused, skipping prefill for the shared part and saving memory by sharing physical cache blocks. SGLang's RadixAttention stores cached prefixes in a radix tree and matches each new request's longest cached prefix, with least-recently-used eviction. It pays off when prefixes are long and shared: for a 2,000-token system prompt shared by all requests, prefill work per request falls by most of its cost and time to first token improves correspondingly. It pays off little for unique prompts, and cache hits require exact token-level matches, so templating that inserts timestamps or user names at the start of the prompt destroys reuse; such variable content should be placed after the shared part.

**Q5 (depth). "Why do some systems run prefill and decode on different GPUs?"** Prefill is compute-bound and benefits from large batches of tokens; decode is memory-bound and benefits from many concurrent sequences, low latency per step, and plenty of memory for KV caches. On the same GPUs, a long prefill inserted into a decoding batch stalls all the decoding sequences for that iteration, hurting time per output token, while prioritizing decode delays prefill and hurts time to first token. Chunked prefill splits long prompts into pieces mixed into decode iterations, which smooths the interference. Disaggregation (DistServe, Splitwise, Mooncake) goes further: prefill and decode run on separate pools of GPUs, each with its own parallelism configuration and batch size, and the KV cache of each request is transferred from the prefill pool to the decode pool over a fast network. The costs are the transfer of the KV cache, which for long prompts is gigabytes, and more complex scheduling; the benefit is meeting both latency targets at higher throughput ("goodput").

**Q6 (math). "Estimate the cost per million output tokens."** If a node of 8 GPUs costs $c$ per hour and sustains a total throughput of $R$ output tokens per second at the latency target, the cost per million output tokens is $10^6c/(3600R)$. With a node price of 16 USD per hour (2 USD per GPU-hour) and $R=4{,}000$ tokens per second, that is about 1.11 USD per million output tokens; doubling throughput through larger batches or quantization halves it. Input tokens are cheaper per token, because prefill processes them in parallel at high utilization, which is why providers price input and output tokens differently. The estimate is sensitive to utilization: if traffic averages 40% of the provisioned peak, the effective cost is 2.5 times higher, so autoscaling and batching across many users matter as much as kernel efficiency.

**Q7 (stats). "How do you load-test an LLM service?"** Generate traffic with realistic distributions of prompt and output lengths (heavy-tailed, from logs if possible), realistic arrival processes (Poisson at least, with bursts), and realistic prefix sharing, since synthetic uniform prompts give misleading cache-hit rates and batch shapes. Measure time to first token and time per output token (or inter-token latency) at the median and at high percentiles, end-to-end latency, throughput, and error and timeout rates, as functions of the offered load, up to and beyond the target. Report goodput, the throughput of requests that meet the latency targets, since throughput alone rewards systems that queue requests indefinitely. Warm the system up first, run long enough to reach steady state, and repeat runs to estimate variability. Check output quality on a sample at each configuration, because quantization, speculative decoding acceptance settings, and batching bugs can change outputs.


**Q8 (math). "Requests arrive at 80 per second and one replica serves one request per second on average. How many replicas do you need so that at most 1% of requests wait more than a quarter of a service time?"** Treat each replica as a server with exponential request times and pool the replicas behind one queue, an M/M/$c$ system with offered load $a=80$ Erlangs. The probability of waiting longer than $t$ is $C(c,a)e^{-(c-a)\mu t}$ with Erlang C's $C(c,a)$, evaluated stably by the Erlang B recursion. The smallest $c$ meeting the objective is 92, a utilization of 0.870. At 8 Erlangs the same objective needs 14 replicas (utilization 0.571) and at 800 Erlangs 816 (0.980), because the required headroom grows like $\sqrt a$. Pooling is therefore much cheaper than isolated small pools. The answer is a lower bound for an LLM service: continuous batching makes a replica's service rate depend on its load, so the model gives the number of replicas, and the batched-server model of the chapter gives each replica's capacity and TPOT at the chosen load.

**Q9 (depth). "Your server is memory-bound at a small batch. Should it admit the shortest requests first?"** Ordering by shortest processing time minimizes the mean completion time by an exchange argument, and shortest-remaining-processing-time is optimal for mean response with arrivals. Output lengths are unknown, so the scheduler orders by a predicted length. In the laboratory with a batch cap of 8 at load 0.9, prediction-ordered admission halved the mean response time (12.2 s to 6.9 s with exact predictions, 7.9 s with log-normal prediction noise of 1.5) while raising the 99th percentile from 50.8 s to between 62.8 and 73.9 s. If the objective is a tail percentile or per-client fairness, the answer changes: add aging so long requests cannot starve, cap the advantage a short prediction can buy, or use a fair-share counter. State the objective before choosing the policy.

**Q10 (math). "Why does speculative decoding stop helping at large batch sizes, and where is the crossover?"** Verification of $\gamma+1$ tokens per sequence costs one step only while the forward pass is memory-bound, that is while $B(\gamma+1)$ is below the ridge $WF/(2P\thinspace\mathrm{BW})$ tokens per step. Beyond it the verification cost grows linearly with $B(\gamma+1)$ while the baseline step still costs a weight read, so the speedup becomes about $\mathbb E[N]m^\star/(B(\gamma+1))$ and reaches one near $B=\mathbb E[N]m^\star/(\gamma+1)$. For the 70B example on eight GPUs at 60% of peak, the ridge is 177 tokens; with $\gamma=4$ and $\alpha=0.8$, $\mathbb E[N]=3.36$, so the crossover is near 119, and the laboratory's full cost model with a draft costing 5% of a target step puts it at 112. Engines shorten or disable speculation as the batch grows, or use drafts with higher acceptance so that $\mathbb E[N]$ compensates.

```python
# Checks for the interview answers of this section.
# Q1: memory-bound lower bound on time per output token.
w_bytes = 70e9 * 2; per_gpu = w_bytes / 8; bw = 3.35e12
print(f"Q1 weight read per GPU {per_gpu / 1e9:.1f} GB -> {per_gpu / bw * 1e3:.2f} ms; KV cache at 4K context {320 * 1024 * 4096 / 1e9:.2f} GB; all-reduce payload {8192 * 2 / 1e3:.0f} KB")

# Q2: Little's law and KV memory.
lam, W = 20, 10; concurrent = lam * W; kv_per_req = 320 * 1024 * 2500
print(f"Q2 in flight {concurrent}, KV per request {kv_per_req / 1e9:.2f} GB, total {concurrent * kv_per_req / 1e9:.0f} GB, capacity of 400 GB: {400e9 / kv_per_req:.0f} requests")

# Q6: cost per million output tokens.
for R in (4000, 8000):
    print(f"Q6 throughput {R} tok/s at 16 USD/h: {16 / (3600 * R) * 1e6:.2f} USD per million tokens")

# Q3: static vs continuous batching utilization with heavy-tailed output lengths (simulation in decode steps).
import numpy as np
rng = np.random.default_rng(0); lengths = np.minimum(rng.lognormal(5, 1, 4000).astype(int) + 1, 4000); B = 32
static_steps = sum(lengths[i:i + B].max() for i in range(0, len(lengths), B)); useful = lengths.sum()
print(f"Q3 static batching slot utilization {useful / (static_steps * B):.2f}; continuous batching keeps slots full except at the tail (utilization near 1)")
```

## Exercises

**Exercise 44.1.** A 13B model in BF16 on one A100 (2.0 TB/s): estimate the minimum TPOT at batch 1, and the maximum tokens per second at batch 64, ignoring KV reads.

*Solution.* Weights are 26 GB, so TPOT is at least $26/2000=13$ ms. At batch 64, still below the A100's balance of $312/2\approx156$, the step time is about the same, so throughput is about $64/0.013\approx4{,}900$ tokens per second.

**Exercise 44.2.** For the 70B GQA model with 320 KiB per token, how many 8k-token sequences fit in 40 GB of KV pool?

*Solution.* Each sequence needs $8192\cdot320$ KiB $=2.5$ GiB, so $40\ \text{GB}=37.25\ \text{GiB}$ holds 14 sequences.

**Exercise 44.3.** Show that the rejection probability in speculative sampling equals the total variation distance between $p$ and $q$.

*Solution.* $\beta=\sum\max(0,p-q)$. Because $\sum(p-q)=0$, the positive and negative parts have equal mass, so $\sum\max(0,p-q)=\frac12\sum|p-q|=\mathrm{TV}(p,q)$.

**Exercise 44.4.** A service receives 20 requests/s with average end-to-end time 6 s. How many concurrent sequences must it support?

*Solution.* By Little's law, $N=\lambda W=120$.


**Exercise 44.5.** Derive the mean waiting time of an M/D/1 queue (deterministic service of length $d$) and compare it with M/M/1 at the same utilization.

*Solution.* With $\mathbb E[X^2]=d^2$, Pollaczek–Khinchine gives $\lambda d^2/(2(1-\rho))=\rho d/(2(1-\rho))$. For M/M/1, $\mathbb E[X^2]=2d^2$ and the wait is $\rho d/(1-\rho)$, twice as long.

**Exercise 44.6.** A batched server has iteration time $a+bn$, a cap $B_{\max}$ and mean output length $\bar L$. What is its maximum request throughput, and what is TPOT at that throughput?

*Solution.* $B_{\max}/(\bar L(a+bB_{\max}))$ requests per second, with TPOT $a+bB_{\max}$. Near this rate the queue of waiting requests grows without bound while TPOT stays bounded, so TTFT, not TPOT, is the first objective violated.

**Exercise 44.7.** With two drafts and recursive rejection, the first draft is rejected with probability $\beta_1$ and the second with $\beta_2$. What is the probability that the target must sample from its final residual?

*Solution.* $\beta_1\beta_2$. Each round's rejection probability is the total variation between the current residual and the draft distribution, so acceptance is $1-\beta_1\beta_2$; for the laboratory's distributions the measured acceptance rose from 0.701 with one draft to 0.745 with two.

## Fundamentals and follow-up

### Serving and cache growth

**Fundamentals.** A request has 10 cached tokens using 4 KiB per token. How much KV cache does it consume before allocation overhead?

**Follow-up.** Two requests start with 50 and 100 stored tokens. Both generate 20 new tokens. With 4 KiB per token and page allocation in blocks of 16 tokens, compute the final allocated cache.

### Worked solutions

**Fundamentals.** It requires $10\cdot4=40$ KiB. KV means the key and value tensors retained for later attention steps.

**Follow-up.** Their final token counts are 70 and 120. Rounding each up to a multiple of 16 gives 80 and 128 slots. The total allocation is $(80+128)\cdot4=832$ KiB. Logical usage is $190\cdot4=760$ KiB. The difference is unused space in the last page of each request.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Kwon et al., "Efficient memory management for LLM serving with PagedAttention" (SOSP 2023). Yu et al., "Orca" (OSDI 2022), for iteration-level scheduling. Leviathan, Kalman, and Matias, "Fast inference from Transformers via speculative decoding" (ICML 2023), and Chen et al., "Accelerating LLM decoding with speculative sampling" (2023). Cai et al., "Medusa" (2024), and Li et al., "EAGLE" (2024). Agrawal et al., "Sarathi-Serve" (OSDI 2024), for chunked prefill. Zhong et al., "DistServe" (OSDI 2024), and Patel et al., "Splitwise" (ISCA 2024), for disaggregation. Zheng et al., "SGLang" (2024), for RadixAttention. Pope et al., "Efficiently scaling Transformer inference" (MLSys 2023), for the partitioning analysis. Dao et al., "Flash-Decoding" (2023). Chapters 18 (KV-efficient attention), 39 (kernels), and 45 (quantization) give the components.

For the theory sections: Harchol-Balter, *Performance Modeling and Design of Computer Systems* (2013), for Pollaczek–Khinchine, Erlang C and SRPT; Dai et al., "Throughput-optimal scheduling algorithms for LLM inference and AI agents" ([arXiv:2504.07347](https://arxiv.org/abs/2504.07347)); Jaillet et al. ([2502.07115](https://arxiv.org/abs/2502.07115)); Ao et al. ([2504.11320](https://arxiv.org/abs/2504.11320)); Li et al. ([2611.04807](https://arxiv.org/abs/2611.04807)); Sheng et al., "Fairness in serving large language models" ([2401.00588](https://arxiv.org/abs/2401.00588)); Che, Tung and Wang (*IEEE JSAC*, 2002) for the LRU approximation; Srivatsa et al., "Preble" ([2407.00023](https://arxiv.org/abs/2407.00023)); Qin et al., "Mooncake" ([2407.00079](https://arxiv.org/abs/2407.00079)); Agrawal et al., "Sarathi-Serve" ([2403.02310](https://arxiv.org/abs/2403.02310)); DeepSeek-AI, "DeepSeek-V3" ([2412.19437](https://arxiv.org/abs/2412.19437)), Section 3.4; Miao et al., "SpecInfer" ([2305.09781](https://arxiv.org/abs/2305.09781)); Sun et al., "SpecTr" ([2310.15141](https://arxiv.org/abs/2310.15141)) and "Block verification" ([2403.10444](https://arxiv.org/abs/2403.10444)); Hu et al. ([2502.18779](https://arxiv.org/abs/2502.18779)); Li et al., EAGLE-2 and EAGLE-3 ([2406.16858](https://arxiv.org/abs/2406.16858), [2503.01840](https://arxiv.org/abs/2503.01840)); Sharma ([2606.30265](https://arxiv.org/abs/2606.30265)); Liu et al., "KIVI" ([2402.02750](https://arxiv.org/abs/2402.02750)); Hooper et al., "KVQuant" ([2401.18079](https://arxiv.org/abs/2401.18079)); Xiao et al., attention sinks ([2309.17453](https://arxiv.org/abs/2309.17453)); Zhang et al., "H2O" ([2306.14048](https://arxiv.org/abs/2306.14048)); Ye et al., "FlashInfer" ([2501.01005](https://arxiv.org/abs/2501.01005)); Zhu et al., "NanoFlow" ([2408.12757](https://arxiv.org/abs/2408.12757)); Sun et al., "Llumnix" ([2406.03243](https://arxiv.org/abs/2406.03243)); Prabhu et al., "vAttention" ([2405.04437](https://arxiv.org/abs/2405.04437)).

The mechanisms and exact sampling argument are documented in [PagedAttention](https://arxiv.org/abs/2309.06180), [DistServe](https://arxiv.org/abs/2401.09670), and [speculative decoding](https://arxiv.org/abs/2211.17192). For the M/G/1 second-moment argument see [MIT Urban Operations Research, Section 4.7](https://web.mit.edu/urban_or_book/www/book/chapter4/4.7.html).
