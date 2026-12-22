# Inference and serving of large models

A user sends a prompt and waits for the first output token. After that, they notice how long each next token takes. Many requests share the same GPUs, and each occupies memory for as long as it is generating. That means serving has two jobs at once: keeping each request responsive and using the hardware efficiently enough to handle the incoming traffic. We will account for those two goals separately before choosing a batching or caching strategy.

## Requirements and metrics

Imagine a client receives its first token 420 ms after it sends the request. The next three tokens arrive after gaps of 25, 30 and 65 ms. Time to first token (TTFT) is 420 ms and time to the last token is $420+25+30+65=540$ ms. The average time per output token (TPOT), using only the gaps after the first token, is $(25+30+65)/3=40$ ms. The 65 ms gap is still visible to the client. A percentile of individual gaps and a percentile of the per-request mean describe different behavior. A response with one token contributes to TTFT and completion latency and has no subsequent gap.

For a response with $n$ tokens and receive times $t_1,\ldots,t_n$, the sum of inter-token times is $t_n-t_1$. For $n>1$, divide by $n-1$ to get the per-request mean. TTFT includes admission, queueing, tokenization, processing the prompt and delivering the first token. Capture the start and end at the same measurement boundary, such as the client or the gateway, before comparing runs.

**Throughput** counts output tokens or completed requests per second. **Goodput** counts completions per second that also meet the stated limits. If 1,000 requests arrive in a 10-second measurement window, 950 complete and 900 satisfy both latency limits, the service delivers 90 successful on-time requests per second for that cohort. Account for rejections, cancellations and any completions after the window explicitly. Otherwise a scheduler can appear to improve latency by dropping its hardest requests. An interactive service usually reports both first-token and gap targets. A batch workload may instead care mostly about total time to finish, and an application that makes several sequential calls needs their combined elapsed time. [DistServe, §2–3](https://arxiv.org/abs/2401.09670).

**Little's law.** Let $\lambda$ be the admitted rate and $W$ the mean time spent inside a specified boundary. In steady state the mean occupancy is $N=\lambda W$. To see why, add the amount of time each request is present during a long observation interval. This is the area under the occupancy curve. Dividing by the length of the interval gives the number of admitted requests per second times their average residence, apart from requests crossing the measurement boundary. For example, 64 active decode sequences on average with ten seconds of active decode per sequence correspond to 6.4 requests per second through the decode stage. If you include queueing in $W$, you must also include requests waiting in $N$. The identity neither determines the sustainable arrival rate nor gives a percentile.

## The performance model

### Prefill and decode

During **prefill**, the model takes all $S$ prompt tokens. The projection layers can work on their token rows together. An attention mask lets each row use only its allowed earlier context. The final prompt position gives the distribution from which the server can sample the first output token. Prefill also stores the keys and values of the prompt. During **decode**, the newly sampled token joins the input. The model projects it, appends that token's keys and values, and predicts the next token. A batch with $B$ active sequences advances each eligible sequence by one token in that ordinary decode step.

**Why batch size changes the arithmetic intensity.** Let $P$ be the number of dense weights. Each use of a weight in a matrix product contributes approximately two floating-point operations, one multiply and one addition. A batch of $B$ tokens therefore takes about $2PB$ projection FLOPs. If those BF16 weights are streamed from memory once for the whole batch, the weight read is $2P$ bytes and the ratio is $B$ FLOPs per byte. A device with peak arithmetic rate $F$ FLOP/s and bandwidth $H$ bytes/s needs at least $2PB/F$ seconds of arithmetic and at least $2P/H$ seconds to read the weights. The weight read has the larger lower bound while $B< F/H$. Nominal values give $F/H\approx295$ FLOPs per byte on an H100 SXM ($989$ TFLOP/s and $3.35$ TB/s) and about 76 under the stated 71 TFLOP/s and 0.936 TB/s example for an RTX 3090. The comparison assumes the stated precision and omits the cache, runtime and communication.

A 70B model in BF16 has 140 GB of weights. At 3.35 TB/s a single device would spend at least $140/3350\approx0.0418$ seconds on that weight read alone. Those weights would not fit in an 80 GB device. Sharding changes both the per-device bytes and the communication. The weight-only bound explains why batching helps, and the next calculation shows when the cache takes over.

**What one cached token takes.** At each layer, cache one key and one value for every key-value head. If there are $L$ layers, $h_{\mathrm{kv}}$ key-value heads per layer, $d$ features per head and $b$ bytes per feature, the token uses $c=2Lh_{\mathrm{kv}}db$ bytes. For $L=80$, $h_{\mathrm{kv}}=8$, $d=128$ and BF16 storage, that is $327{,}680$ bytes or 320 KiB. A 4,096-token context uses $4096c=1{,}342{,}177{,}280$ bytes, exactly 1.25 GiB. If there were 64 key-value heads, the same context would use eight times that memory. Grouped-query attention shares a key-value head among several query heads. A long decode step reads a growing cache even when the weights are already amortized across a batch. For $B$ equally long contexts, cache reads and weight reads are equal when $BSc=W$, with $W$ the weight bytes. At batch 32 in the 140 GB example, that is about $140\times10^9/(32\cdot327{,}680)\approx13{,}351$ tokens per sequence. Shorter local attention windows, fewer stored heads and cache compression change this balance.

**What prefill adds.** The projections in a prompt cost about $2PS$ operations. Across query heads of combined width $h$, scoring one allowed query-key pair uses about $2h$ operations, and applying its attention weight to the value uses another $2h$. A full causal prompt has $1+2+\cdots+S=S(S+1)/2$ allowed pairs. Across $L$ layers, these two attention products therefore cost about $4Lh\thinspace S(S+1)/2$ FLOPs if the implementation skips the forbidden region. Softmax, memory movement and other operations add cost. For a 4,000-token prompt on the 70B model, projections alone are $5.6\times10^{14}$ operations. At 50% of 989 TFLOP/s, their arithmetic would take about 1.13 s on one accelerator, or 0.14 s if eight delivered the same rate independently and work divided evenly. This is an execution estimate. Queueing, attention, collective communication and delivery still count toward TTFT.

### Tensor parallelism for latency

Tensor parallelism partitions a layer's weights across devices. If the weight and cache partitions are both even, each rank reads approximately $1/t$ of their bytes at degree $t$. The ranks must still sum partial results at the relevant projections. In a common transformer layout that means two reductions per layer. With 80 layers, even an illustrative 10–30 microseconds of exposed startup per reduction would add 1.6–4.8 ms. Measure the collective on the intended links at the actual message sizes. At high degree, collective latency and smaller local matrix products can offset the smaller weight read.

The cache division needs its own check. If eight key-value heads are split over eight tensor ranks, each rank holds one head. At degree 16, an implementation that replicates heads to serve disjoint query groups can still hold one key-value head per rank. Each device has fewer weights but the full replica now stores twice as many key-value head copies. Two degree-eight replicas and one degree-sixteen replica use the same number of accelerators. Compare per-rank memory, aggregate speed under the workload, and the latency of one request before choosing. Pipeline parallelism spreads layers across stages. An individual token must cross the stages in order, while many independent sequences can keep the stages busy. Expert parallelism places different routed feed-forward experts on different devices. Its traffic and tail latency depend on which experts the batch activates together. [Pope et al., *Efficiently Scaling Transformer Inference*, §3](https://arxiv.org/abs/2211.05102).

## Serving-engine mechanisms

### KV caching

The representation of a prior token in a causal decoder does not change just because you append a later token. Reuse its keys and values at every layer. Without reuse, generating repeatedly from prefixes of lengths $S,S+1,\ldots,S+G-1$ runs the projections on $GS+G(G-1)/2$ input positions to produce $G$ outputs. With a cache, prefill projects $S$ positions and each subsequent decode projects one new position, for $S+G-1$ positions in all. Attention still reads prior keys and values. With a fixed prompt length and increasing output length, full recomputation has cubic total attention cost, because each step attends within a prefix of growing length. The cached decoder has quadratic total attention cost, because each decode step adds only one query over that growing prefix.

A decode query may attend to the keys of earlier tokens and its own key. It has no valid future token in its cache. A batched kernel must still exclude padding, unrelated sequences and blocks outside the current request's valid length. For fixed rotary position conventions, rotate each new query and key at its position before caching the key. Its physical address in a page pool plays no part in that rotation. The laboratory compares cached steps and chunked prefill to full causal recomputation.

### Continuous batching

Static batching waits for a batch of requests, runs them together until the longest finishes, and only then admits new ones. Short requests idle, and slots are wasted. **Continuous (iteration-level) batching** (Orca, Yu et al., 2022) makes scheduling decisions at every decode step: finished sequences leave the batch immediately and waiting requests join. The batch then stays full, which raises throughput several-fold when output lengths vary. The forward pass for such a batch operates on ragged inputs: each sequence contributes one decode token or several prefill tokens, flattened into a single token dimension with per-sequence offsets, and attention kernels take per-sequence lengths and cache locations.

**Four requests on two slots.** The server can decode two sequences at a time. Four requests are waiting and need 2, 6, 3 and 3 output tokens. Static batching runs the first two together for 6 steps, because the longer one needs 6, and then the last two for 3 steps. That is 9 steps. The two slots offered $2\times9=18$ token positions and 14 were useful, or 78%.

With continuous batching, the third request takes the first slot as soon as the 2-token request leaves. It runs in steps 3 to 5, and the fourth request follows in steps 6 to 8. Everything is done in 8 steps. The third request finishes at step 5 instead of step 9. The gain grows when lengths vary more: one 1,000-token answer in a static batch of 32 can hold 31 empty slots for hundreds of steps.

### Paged KV memory

Reserving a contiguous cache region of the maximum length per request wastes most of it, because most requests are shorter than the maximum and their final length is unknown. vLLM's **PagedAttention** (Kwon et al., 2023) stores the cache in fixed-size blocks (for example 16 tokens) drawn from a global pool, with a per-sequence block table mapping logical token positions to physical blocks, like virtual memory pages. Blocks are allocated on demand as sequences grow.

**What this saves for one request.** Suppose the maximum length is 4,096 tokens, a request ends with 300, and a cached token takes 320 KiB as above. Reserving the maximum holds 1.25 GiB. Blocks of 16 tokens need $\lceil300/16\rceil=19$ blocks, or 304 slots, which is 95 MiB. Four slots are wasted instead of 3,796.

Waste is limited to the unfilled part of each sequence's last block (internal fragmentation of at most one block per sequence), and there is no external fragmentation. Attention kernels gather keys and values through the block table. Small blocks reduce waste but make gathers less efficient and enlarge the tables. When the pool is exhausted, the scheduler preempts sequences, either swapping their blocks to CPU memory or discarding them and recomputing later. Admission control must therefore account for the KV memory a request will need, not just the number of requests.

**Prefix caching.** Requests that share a prefix (a system prompt, few-shot examples, a long document, or earlier turns of a conversation) can share its KV blocks. Blocks are hashed by their token contents and the content of all previous blocks, or organized in a radix tree of token sequences (SGLang's RadixAttention). They are reference-counted and evicted with a least-recently-used policy when no request uses them. A cache hit skips that part of prefill, cutting TTFT and compute. Copy-on-write handles the first divergent token. Prefix sharing across tenants can leak information through timing (a cache hit is faster), so multi-tenant services scope prefix caches per tenant or per trust domain.

**How a hash finds a prefix.** Use blocks of four tokens and a prompt of ten tokens. The first block's hash is computed from its four tokens. The second block's hash is computed from the first hash together with tokens 5 to 8. Tokens 9 and 10 do not fill a block. In an engine that caches only full blocks, such as the design vLLM documents, they are not stored for reuse. A new request that shares the first six tokens matches the first block and reuses four tokens. Its second block differs, so the search stops there.

The previous hash must be included because the same four tokens after a different beginning have different keys and values: every layer above the first has already mixed in the earlier tokens. This also explains why one changed token at the start of a prompt, such as a date, loses the whole cache. Other inputs that change the cached values, such as an image or an adapter, go into the hash too. A per-tenant secret in the first block's hash separates the tenants, since every later hash depends on it. [vLLM, prefix caching design](https://docs.vllm.ai/en/latest/design/prefix_caching/).

Two details are often asked. When unused blocks are evicted, the later blocks of a prefix should go before the earlier ones, because a later block cannot be reached once an earlier one is missing. And when a whole prompt is already cached, the model must still process at least its last token. The cache holds keys and values, and the server needs the output distribution at the last position to choose the first new token.

### Trace a shared cache through divergence

Use four-token pages and two requests that share a six-token prefix. Both block tables initially point to a full page of four tokens and a partial page of two. This needs two physical pages. When request A appends token 7 and request B would append a different token, A allocates a new page, copies the two valid old entries, and puts its new token after them. Only A's table changes. B's table still points to the original partial page, which B can extend privately if no other reference remains. There are now three physical pages for two seven-token contexts. Independent allocations would have used four pages.

If A is then cancelled, release the private page when its outstanding kernels are finished and decrement the reference count on the full shared page. B can still read its entire prefix. To see the lifetime rule, compare the token-visible contents of B before and after the append and after cancellation. A test that checks only the number of free blocks would miss a write into B's last page. [PagedAttention, §4.4](https://arxiv.org/abs/2309.06180).

**Apply admission to the same block table.** With five physical pages, the two seven-token contexts above use three pages and leave two free. An unrelated request with a five-token prompt fits in two pages on its own. If the service promises to reserve room for five extra output tokens, it must budget $\lceil(5+5)/4\rceil=3$ pages. It cannot admit this request under that reservation policy until another page is free. The two original contexts together use 14 logical token positions, but physically store only eight distinct tokens across 12 slots. The copied partial pages each contain the same two old entries, so the valid entries in those 12 slots total ten. Budget occupancy using physical pages. Test reuse by comparing the token-visible contents and lifetimes of the two requests.

### Chunked prefill and disaggregation

A decoder that shares an iteration with a long prompt has to wait for the full iteration before it can return its next token. Chunked prefill splits that prompt into smaller pieces and lets the scheduler interleave them with ongoing decodes. Each chunk still attends to the allowed tokens in earlier chunks. The scheduler can budget the newly added prompt tokens, then check elapsed iteration time under a realistic mix of decode lengths. A small chunk can improve streaming gaps while making the long prompt's first token take longer. [Sarathi-Serve, §3](https://www.usenix.org/conference/osdi24/presentation/agrawal).

**Choosing a chunk size.** Suppose an iteration with 32 decoding sequences takes 36 ms, each added prompt token costs 0.05 ms, and the gap between tokens must stay below 50 ms. There are 14 ms to spare, so a chunk can have at most $14/0.05=280$ tokens. A prompt of 2,800 tokens then needs ten iterations of 50 ms, and its first token arrives after about 500 ms. Processing the prompt alone would take 140 ms, but every decoding user would see a pause of at least that length. The chunk size decides who waits. These times are invented for the calculation. On a real server, measure the iteration time for several chunk sizes and batch sizes.

Disaggregation gives prefill and decode their own replica pools. The prefill pool can choose a layout for arithmetic efficiency and the decode pool can choose one for cache and token latency. The two pools need a handoff for each request. The prefill worker publishes a description of its completed cache, the decode worker reserves memory, receives the matching tensors and validates the model and position layout, and only then takes ownership. The prefill worker releases its copy after the handoff is committed or the request is cancelled. If the parties retry, use the same request and cache version so that a late acknowledgement cannot attach an old cache to a new request. For a prompt with $S$ tokens, one complete transfer moves $Sc$ bytes before compression, prefix sharing or replication across destinations. A saturated transfer link or a full decode pool can make the split slower than running both phases together. [DistServe, §3–4](https://arxiv.org/abs/2401.09670).

### CUDA graphs and the host

A decode step runs hundreds of small GPU programs, called kernels, and the CPU has to launch each one. Suppose a step has 800 kernels and each launch costs 5 microseconds of CPU time. Launching takes 4 ms. If the GPU needs only 3 ms to run them, it spends part of the step waiting for the CPU, and a faster GPU would not help.

A CUDA graph (Chapter 38) records the sequence of launches once and then replays all of it with a single call. The recording fixes the memory addresses and the tensor shapes, which has three consequences. Inputs are copied into the same buffers at every step. Engines record one graph for each of several batch sizes, and a batch of 13 is padded to the graph for 16. Values that differ between requests, such as the temperature, are passed as tensors.

Choosing the next token also belongs on the GPU. Temperature, top-$`k`$, top-$`p`$, repetition penalties and grammar constraints (Chapter 33) all act on the logits. Doing this work on the CPU would mean copying one number per vocabulary entry for every sequence at every step.

## Speculative decoding

When generating one token at a time, a large model may read much of its weight data again on each step. A smaller draft model can propose a short continuation, which the large target model scores in one forward pass using the proposed tokens as context. Each score describes what the target would have predicted at that point *if* every earlier candidate had been accepted. The validation must therefore proceed left to right and discard the draft suffix after the first rejection. This can save time when checking several tokens together adds little cost compared with the repeated target steps it replaces. [Leviathan et al., ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html)

**One-token correction.** Fix the accepted prefix and let $q(v)$ and $p(v)$ be the draft and target probabilities of vocabulary token $v$ given that prefix. Use the actual sampling distributions after any temperature, truncation, or other policy transformations. Sample $X$ from $q$. Conditional on $X=v$, accept it with probability $a(v)=\min(1,p(v)/q(v))$. This ratio is evaluated only for a token drawn from $q$, so $q(v)>0$ on that path. The chance of outputting $v$ by direct acceptance is $q(v)a(v)=\min(q(v),p(v))$. This equality also holds for a token with $q(v)=0$ if we assign its direct-acceptance probability zero.

The target needs overall probability $p(v)$. After direct acceptance, the remaining mass for token $v$ is

```math
d(v)=p(v)-\min(p(v),q(v))=\max(0,p(v)-q(v)).
```

The probability of rejection is $\rho=1-\sum_v\min(p(v),q(v))=\sum_v d(v)$. If $\rho>0$, draw the replacement on rejection from $r(v)=d(v)/\rho$. Its unconditional contribution to output probability is $\rho r(v)=d(v)$. Adding direct acceptance to replacement returns $\min(p(v),q(v))+d(v)=p(v)$ exactly. If $\rho=0$, direct acceptance already gives every target probability, so no replacement distribution is needed.

**Worked example.** For tokens A, B and C, the draft probabilities are $(0.6,0.4,0)$ and the target probabilities are $(0.3,0.4,0.3)$. A draft A is accepted with probability $1/2$, and a draft B is always accepted. That outputs A with probability $0.3$ and B with probability $0.4$. The remaining probability of a rejection is $0.3$, and all the residual mass belongs to C. A rejection therefore emits C. The algorithm can produce a token the draft would never propose.

**Several tokens.** Draft up to $\gamma$ tokens and score the candidate positions with the target. For every position reached, the accepted prefix is identical to the draft prefix at that position, and the next proposal has law $q$ given that prefix. Fresh acceptance draws and the one-token calculation give exactly the correct next-token probability. After a rejection, sample the replacement and begin a new round from the corrected prefix. If every draft token is accepted, sample one token from the target's next distribution, unless an end token or the generation limit already stopped the request. Repeating the conditional argument gives the target's joint distribution over the generated sequence.

**Tokens per round.** Ignore stopping at end tokens or length limits in this performance model. Let $A$ be the number of draft tokens accepted before the first rejection, capped at $\gamma$. The round emits $1+A$ tokens, counting either the replacement or the bonus token. Since $A=\sum_{k=1}^\gamma\mathbf1[A\ge k]$,

```math
\mathbb E[1+A]=1+\sum_{k=1}^\gamma P(A\ge k).
```

If the probability of accepting the next draft is always $\alpha$ conditional on having reached it, then $P(A\ge k)=\alpha^k$. For $\gamma=4$ and $\alpha=0.8$, the mean is $1+0.8+0.64+0.512+0.4096=3.3616$ tokens per target verification pass. If $\alpha=1$, the mean is $\gamma+1$. Real acceptance can vary by context and position. Estimate prefix survival from the deployment workload if it varies materially, and account for the draft runtime as well as the larger target verification pass before predicting end-to-end speedup.

## Quantization and other accelerations

Quantization stores numbers with fewer bits (Chapter 45). What it speeds up depends on which numbers are made smaller.

**Weights.** Going from 16 to 4 bits makes the weights about four times smaller, apart from the scale factors. At batch one, a decode step mostly waits for the weights to be read, so it can become almost four times faster. With many long sequences the step also reads the cache, and the gain is smaller. The roofline section below puts numbers on this.

**The KV cache.** Storing keys and values in 8 bits instead of 16 halves the cache traffic and lets twice as many tokens fit in the same memory. Test it on long prompts in particular, since a small error in the keys can move attention away from the one passage that holds the answer.

**Activations.** When both weights and activations have 8 bits, the matrix products can use faster 8-bit arithmetic. This helps when arithmetic is the limit, which is the case in prefill and in decoding with large batches.

In every case, measure quality on the tasks the service is used for. A good average score can hide a loss on long documents or on code.

**Doing less work per token.** Early exit stops at an intermediate layer when the prediction already looks certain. The skipped layers then have no keys and values for that token, and a later token that uses all layers will need them, so the engine must compute them afterwards or do without. Images often contain many similar patches, and merging or dropping some of them shortens the prompt. Local or sparse attention limits how many earlier tokens each new token reads.

## Serving many adapters on one base model

A company fine-tunes the same base model for 1,000 customers. Giving each customer a full copy of the model would need 1,000 sets of weights, most of them idle most of the time. If each fine-tuned version is a LoRA adapter (Chapter 35), one copy of the base model can serve all of them.

### One batch, different adapters

LoRA leaves the base weight $W$ unchanged and adds a product of two thin matrices. For an input $x$ and adapter $i$, the layer computes

```math
y=Wx+s_iB_i(A_ix),
```

where $A_i$ has $r$ rows, $B_i$ has $r$ columns, and $s_i=\alpha_i/r$ is the adapter's scale. The rank $r$ is small, for example 16. The first term is the same operation for every request, so the whole batch can share it. Only the second term depends on the customer.

**By hand.** Let $W$ have rows $(1,2)$ and $(0,1)$, and use scale 1. Two requests in the same batch have the same input $x=(1,2)$ and different adapters of rank 1. The shared product is $Wx=(5,2)$ for both. The first adapter has $A_1=(1,0)$ and $B_1$ equal to the column $(0,1)$. It gives $A_1x=1$, adds $(0,1)$, and the output is $(5,3)$. The second has $A_2=(0,1)$ and $B_2$ equal to the column $(2,0)$. It gives $A_2x=2$, adds $(4,0)$, and the output is $(9,2)$. The order matters for the cost: computing $A_ix$ first and then multiplying by $B_i$ never builds the full matrix $B_iA_i$.

In a real batch, the engine keeps the $A$ matrices of the loaded adapters in one array and the $B$ matrices in another. Each request carries an index, and the kernel uses it to pick the right pair for each row. Without such a kernel, the engine would have to run one adapter at a time. With 32 requests spread over 8 adapters, it would make eight small passes over the base weights instead of one, and lose most of the benefit of batching.

### Merged or separate

An adapter can also be **merged**: compute $W+s_iB_iA_i$ once and store the result. The merged model has no extra work per token. It serves only one adapter, though, and needs its own full copy of the weights. Adding and subtracting adapters in place avoids the copies, but then all requests in a batch must use the same adapter, and repeated rounding can slowly change the base weights.

Take a 7B model in BF16, which has 14 GB of weights, 32 layers and width 4,096. Each adapter has rank 16 and changes four $4096\times4096$ matrices per layer. One matrix needs $2\times4096\times16=131{,}072$ adapter parameters. The adapter has $131{,}072\times4\times32=16{,}777{,}216$ parameters and takes 33.6 MB. For 1,000 customers, merged copies need 14 TB. One base model plus all the adapters needs $14+33.6=47.6$ GB, and the adapters that are not in use can stay in CPU memory.

The extra cost per token has two parts. In arithmetic, the adapter adds $2r/d=32/4096=0.008$, or 0.8%, to each adapted matrix. In memory traffic it can cost more. The base weights are read once for the whole batch, while an adapter used by one request is read for that request alone. If 32 requests use 32 different adapters, the step reads $32\times33.6$ MB, or 1.07 GB, on top of 14 GB. That is 7.7%. Counting only the arithmetic would miss this, so benchmark with as many different adapters per batch as the real traffic has.

Merge when one adapter receives enough traffic to fill its own replicas. Keep adapters separate when there are many of them with little traffic each.

### Memory, loading and waiting

Adapters and the KV cache compete for the same GPU memory. In the example model, with 32 key-value heads of size 128, one cached token takes $2\times32\times32\times128\times2=524{,}288$ bytes. One adapter takes as much memory as 64 cached tokens. That is little for one adapter and a lot for a thousand. The usual arrangement keeps all adapters in CPU memory or on disk and only the needed ones on the GPU. Over a 25 GB/s link, loading one takes about 1.3 ms.

The rules for the GPU copies resemble those for cache blocks. An adapter used by a running request must not be removed. Among the unused ones, the least recently used is a natural choice to evict. While the current step runs, the scheduler can look at the waiting requests and start loading the adapters they need.

Engines limit how many different adapters can be in one batch, and this creates a new way to wait. If the limit is 8 and the eight adapters are busy with long answers, a request for a ninth waits even when there is free cache memory. A scheduler that skips it and admits later requests keeps the GPU full, but it can leave the ninth customer waiting forever. Add a maximum waiting time after which that request gets the next free place.

### What else the adapter changes

**The prefix cache.** Adapters change the hidden states, and so the keys and values. A prefix computed with one adapter is wrong for another, even when the tokens are identical. The cache key must include the adapter and its version. This has a price. If 100 adapters use the same 2,000-token system prompt, the server may hold 100 versions of it. At 524,288 bytes per token that is 105 GB, compared with 1.05 GB for a single model.

**The base model.** An adapter was trained as a correction to one specific set of weights. If the base model is updated, the shapes still match and nothing crashes, but the outputs can get worse. Store the base version with each adapter and refuse a mismatch. After an upgrade, retrain and test the adapters again.

**Speculative decoding.** The output is still exact if the target's probabilities include the adapter. The draft model does not know about the customer's fine-tuning, so its proposals may be accepted less often. Measure acceptance per adapter.

**Safety.** An adapter can change any behaviour of the model, including its refusals. Treat a customer's upload like a model release: check its shapes and rank, limit its size and run the safety tests. The vLLM documentation warns against allowing adapters to be loaded at run time outside a trusted environment.

Two systems are the standard references. Punica batches requests for different adapters with a special kernel, and reports 12 times the throughput of the serving systems it compared with, while adding 2 ms per token. S-LoRA keeps all adapters in main memory, places the active ones in the same paged pool as the KV cache, and serves 2,000 adapters on one GPU in its experiments. It reports up to 4 times the throughput of vLLM with the simple LoRA support available then. These are the authors' own measurements against 2023 systems. [Punica](https://arxiv.org/abs/2310.18547); [S-LoRA, §4–7](https://arxiv.org/abs/2311.03285); [vLLM, LoRA adapters](https://docs.vllm.ai/en/latest/features/lora/).

## Capacity planning and system design

Capacity planning answers one question: how many replicas are needed to serve the expected traffic within the latency targets? A replica runs out of one of three things first: cache memory, time for the next token, or prefill capacity. Work through them in that order.

**Start with the traffic and the targets.** Suppose the peak is 60 requests per second, the average prompt has 2,000 tokens and the average answer 500. No answer may exceed 1,000 tokens. The mean gap between tokens must be at most 30 ms. The model is the 70B example on a replica of eight 80 GB GPUs.

**How many sequences fit?** The GPUs have 640 GB in total. Subtract 140 GB of weights and, say, 64 GB of working memory. The remaining 436 GB is the cache pool. If every request reserves space for 3,000 tokens, it needs $3000\times327{,}680$ bytes, or 0.983 GB, and 443 sequences fit.

**How many can run within the gap target?** This needs a measurement. Suppose a decode step with $n$ sequences takes $12+0.15n$ ms. If the replica did nothing but decode, the limit would be $12+0.15n=30$, which gives $n=120$. This is far below 443, so time is the limit here and not memory.

**What does prefill take away?** Suppose the replica can process 40,000 prompt tokens per second when it does only prefill. Each request then needs $2000/40000=0.05$ s of prefill. If $\lambda$ requests arrive per second, prefill uses a fraction $0.05\lambda$ of the time, and decoding slows down by the remaining fraction $1-0.05\lambda$. A request stays in decode for $500\times0.03=15$ s, so Little's law gives $n=15\lambda$. Put both facts into the gap target:

```math
\frac{12+0.15n}{1-0.05\lambda}=30,\qquad n=15\lambda.
```

The solution is $n=72$ and $\lambda=4.8$ requests per second. To check it, a decode step takes $12+10.8=22.8$ ms, prefill uses 24% of the time, and $22.8/0.76=30$ ms. Forgetting prefill would have given $120/15=8$ requests per second, 67% too many.

**How many replicas?** At full load, $60/4.8=12.5$. A server at full load has no room for random bursts, so plan for 80% of that rate, or 3.84 requests per second. That gives $\lceil60/3.84\rceil=16$ replicas, or 128 GPUs.

**Why leave 20% free?** Queues grow quickly near full load. In the simplest queueing model (one server, random arrivals and random service times, called M/M/1), the mean wait is $\rho/(1-\rho)$ service times at utilization $\rho$. That is 1 service time at 50%, 4 at 80%, 9 at 90% and 19 at 95%.

This calculation uses averages and gives a first estimate. Then replay real traffic, with its long prompts and bursts, and look at the slowest 1% of requests. Test with one replica switched off as well.

**Protect the service from a few large requests.** A limit on the number of requests is not enough. One hundred chats of 1,000 tokens need 33 GB of cache in this example, and one hundred documents of 100,000 tokens need 3.3 TB. Admit requests by tokens, counting the prompt plus the maximum output. Limit the length of a single request, stop work for users who have disconnected, and set timeouts.

**Route by cache and by load.** A conversation should return to the replica that already holds its cache, unless that replica is overloaded. This is called session affinity.

**Separate customers.** A bank may ask for its own GPUs. That gives physical separation, and it costs efficiency because its quiet hours cannot be used by others. When customers share GPUs, keep their prefix caches and logs apart. Do not write private prompts to logs in plain text. Check where model files come from and that they have not been changed. A draft model for speculative decoding sees every prompt, so it needs the same protection as the main model.

## Deriving a service that meets its latency budget

Suppose a replica has space for 80 sequences but can keep only 40 within the token-gap objective. Its memory limit tells you what fits. Its timing limit tells you what you can admit for that objective. The following calculations use both limits and count queueing separately from accelerator time.

### A decode roofline that includes the cache

Let $W$ be weight bytes, $c$ cache bytes per stored token, $S$ the current context length, and $B$ the number of active sequences. An ideal decode iteration reads about $W+BSc$ bytes and performs approximately $2PB$ projection FLOPs. With achieved aggregate bandwidth $\mathrm{BW}$ and compute throughput $F$, a first lower bound is

```math
T_{\mathrm{step}}\ge
\max\left(\frac{W+BSc}{\mathrm{BW}},\frac{2PB}{F}\right).
```

This omits cache writes, attention score/value FLOPs, routing, collective latency, sampling, and host overhead. It assumes weights and cache are evenly partitioned and that each required byte is read once. The bound is useful precisely because any measured time below it signals incompatible units, a different precision, a different scope, or an incorrect count.

For the 70B BF16 example with $c=327{,}680$ bytes, eight devices each sustaining 3.35 TB/s give an ideal aggregate 26.8 TB/s. At $B=64$ and $S=8192$, weights contribute 140 GB and cache reads 171.8 GB, for a bandwidth bound of 11.63 ms per iteration. Ignoring the cache would predict 5.22 ms, more than twice as optimistic. These are decimal bandwidth units; the same 327,680 bytes is 320 KiB, not 320 kB. A tensor-parallel group that replicates KV heads or crosses a slow link will not achieve the assumed ideal partition or aggregate bandwidth.

The projection arithmetic intensity is now $2PB/(W+BSc)$, not simply $B$. For BF16 $W=2P$, it tends to $2P/(Sc)$ as $B$ grows. At $S=8192$ this limit is only 52.2 FLOPs per byte for the example. If the machine balance is higher, increasing $B$ alone cannot make the projection-plus-cache model compute-bound. The attention FLOPs omitted here also grow with context, so use the complete kernel mix when applying a roofline to very long sequences. Weight quantization reduces $W$ but leaves cache traffic unchanged unless the cache is quantized too; the latency gain can therefore be much smaller than the reduction in weight size.

**The same example with 4-bit weights.** Stored in 4 bits, the weights take about 35 GB. At batch one with a short context, the bandwidth bound falls from 5.22 to 1.31 ms, four times lower. At $B=64$ and $S=8192$ it falls from 11.63 to $(35+171.8)/26{,}800=7.72$ ms, only 1.5 times lower, because the cache is now the larger part. Storing the cache in 8 bits and leaving the weights alone would give $(140+85.9)/26{,}800=8.43$ ms.

### Memory capacity, prefix sharing, and admission

If the total physical cache pool has $M_{\mathrm{KV}}$ bytes, its token capacity is $\lfloor M_{\mathrm{KV}}/c\rfloor$ before block rounding and replication overhead. For a 40 GiB pool with the preceding cache format, that is 131,072 tokens: sixteen sequences of length 8,192, or thirty-two of length 4,096, assuming no shared prefixes and no reserved growth. A request's prompt fits at admission but its output may exhaust the pool later. A scheduler must either reserve a response budget, allow overcommit with an explicit preemption policy, or enforce output limits. Paged allocation makes allocation efficient; it does not predict future output lengths.

With block size $b$, a sequence of length $s_i$ consumes $b\lceil s_i/b\rceil$ logical token slots. For nonempty sequences, waste is less than $b$ tokens each, and it is approximately $(b-1)/2$ only when length residues are uniform. Metadata, allocator buffers, and cache scales take additional bytes. Prefix sharing changes the count to physical blocks with positive reference counts, not the sum of logical sequence lengths. A block needed by an active request cannot be evicted just because a different request released it.

Cache identity must include all inputs that affect the cached state: token prefix, model weights/version, adapter, position conventions, and any relevant multimodal state. A token-only hash reused across two model versions produces incorrect logits. Trust-domain separation and private cache namespaces also matter when timing reveals whether a prefix was used before. Exact prefix reuse and approximate cache compression are different operations and require different correctness checks.

### Chunked prefill requires an offset causal mask

Suppose a request has $P$ cached prefix tokens and a new chunk of $C$ tokens. Query row $i$ in that chunk has absolute position $P+i$ and may attend to keys $j\le P+i$. The correct mask has shape $C\times(P+C)$ and condition

```math
\mathrm{allowed}(i,j)\iff j\le P+i.
```

An ordinary upper-left triangular mask would instead allow $j\le i$, masking most of the old prefix. This bug can survive a cache test that prefills the whole prompt once and then decodes one token at a time, because those cases do not exercise a multi-token chunk with nonempty history. The laboratory now compares one-shot prefill with several cached chunks and then compares their logits and cache content.

In ragged batches, each request needs its own prefix length, chunk offsets, and block table. Padding rows must not become cache entries. Position ids refer to semantic positions, not physical block addresses, and cached RoPE keys must not be rotated a second time. Tests should include a partial last block, a prompt spanning several blocks, two requests sharing a prefix then diverging, and cancellation that releases only the cancelled request's references.

Chunking bounds newly admitted prefill work per iteration, but does not by itself impose a TPOT bound: attention cost still depends on the accumulated prefix and the active decodes. A practical scheduler budgets tokens and predicted time, measures actual iteration time, and adjusts the prefill allowance. A small chunk can lower decode interference while raising the long request's TTFT through more launches and scheduling waits.

![A cached four-token prefix and three-token chunk need an offset causal mask. The ordinary upper-left triangle hides valid prefix keys from the new queries.](../diagrams/cached-chunk-mask.pdf)

### When disaggregation repays the transfer

Moving a prefilled cache to a decode worker transfers $Sc$ bytes per request in the absence of shared state or compression. At $S=8192$ and the example cache format, that is 2.684 GB, taking at least 53.7 ms over an effective 50 GB/s path. This excludes serialization, synchronization, conversion between layouts, and queueing at the receiver. If a prefill/decode split saves less than that on the relevant critical path, it cannot improve that request's latency unless the transfer overlaps with other necessary work.

For arrival rate $\lambda$, a stable handoff link needs average payload demand $\lambda\mathbb E[S]c$ below its usable bandwidth. Tail prompts can still create head-of-line blocking, and a server needs capacity in both pools: fast prefill with an overloaded decode queue merely moves the wait. The purpose of disaggregation is independent placement, scaling, and interference control; it is not a universal latency improvement. Shared prompt caches and differing parallel degrees make the ownership and transport protocol part of the design.

### A capacity estimate to take into a load test

A four-GPU replica reaches 600 output tokens per second within its latency budget at a candidate workload. At a peak of 6,000 output tokens per second, the throughput ratio gives ten replicas. If you provision 25% more capacity than the forecast demand, that becomes $\lceil1.25\cdot10\rceil=13$. If the requirement instead says demand should use no more than 75% of total capacity, you need $\lceil10/0.75\rceil=14$. State which meaning of headroom you are using.

The prompt workload is 1.5 million input tokens per second. An isolated prefill benchmark gives 100,000 input tokens per second on each replica, so it takes 15 replicas to meet the prefill rate even with no decode work. Neither 13 nor 15 predicts the fleet size with both phases on the same replicas. Replay the prompt and decode work together at the expected mix. With 25% headroom above forecast, the combined test must sustain at least 1.875 million input tokens and 7,500 output tokens per second fleet-wide under the latency targets. For example, if in the realistic mix one replica sustains 90,000 input and 360 output tokens per second, both ratios call for $\lceil20.83\rceil=21$ replicas, or 84 GPUs. Test that point with representative bursts, active context growth and a replica out of service before deciding how much failover capacity to reserve.

### Tail latency depends on the second moment

Little's law relates averages and requires a stable system; it does not supply a tail-latency guarantee or prove that an admitted concurrency is sustainable. A useful counterexample comes from an M/G/1 queue with Poisson arrivals, independent service times $X$, a single server, and first-come-first-served service. Its mean queue wait is

```math
\mathbb E[W_q]=\frac{\lambda\mathbb E[X^2]}{2(1-\rho)},\qquad
\rho=\lambda\mathbb E[X]<1.
```

One way to see the second moment is that an arrival during a service interval sees length-biased intervals and must wait for their residual duration, whose mean is $\mathbb E[X^2]/(2\mathbb E[X])$. The remaining queued work produces the factor $1/(1-\rho)$. At utilization 0.8 and mean service time one unit, deterministic service gives mean wait 2 units. A mixture with 90% of requests taking 0.5 and 10% taking 5.5 has the same mean, but second moment 3.25 and mean wait 6.5. Mean request length alone misses that difference.

A continuously batched GPU server is not literally an M/G/1 server: service rates depend on batch size and prefill/decode interference. The example explains why a length histogram and burst model are necessary; its formula is not a forecast for vLLM. Benchmark open-loop arrivals independently of completions to expose overload. A client that sends its next request only after the last finishes suppresses offered load during stalls and can hide the queueing tail. Report achieved goodput together with offered rate, rejection rate, prompt/output distributions, and latency percentiles.

### Exact speculation and the economic block length

For a fixed prefix, the one-token speculative acceptance probability is

```math
\alpha=\sum_x\min(p(x),q(x))
=1-\tfrac12\sum_x\vert p(x)-q(x)\vert.
```

It is one minus total variation distance, not the probability that two independently sampled tokens happen to match. Target and proposal distributions here include the actual temperature, truncation, grammar mask, and other sampling transforms. A proposal need not cover all target tokens: the positive residual can produce a token absent from $q$. If $p=q$, rejection has probability zero and the residual branch must never divide by its zero normalizer.

For a proposal block of length $\gamma$, let $A_i$ denote acceptance of proposal $i$. Before EOS and output-limit effects, the expected committed-token count is exactly

```math
\mathbb E[N_{\mathrm{commit}}]=1+\sum_{i=1}^{\gamma}\Pr(A_1\cap\cdots\cap A_i).
```

Define $a_i=\Pr(A_i\mid A_1\cap\cdots\cap A_{i-1})$ for each reached position. By the chain rule, the $i$-th term is $a_1\cdots a_i$. When every reached position has the same conditional acceptance probability $\alpha$, the sum becomes $1+\alpha+\cdots+\alpha^\gamma$. The calculation does not require independent unconditional acceptance events. If one ordinary target step costs $t_p$, one draft step $t_q$, and block verification $t_v(\gamma)$, approximate speedup is

```math
\frac{t_p(1+\alpha+\cdots+\alpha^\gamma)}
{\gamma t_q+t_v(\gamma)}.
```

For $0\le\alpha<1$, the numerator approaches $t_p/(1-\alpha)$ as $\gamma$ grows, while draft cost keeps rising. If $\alpha=1$, the numerator is $t_p(\gamma+1)$ and the verification and drafting costs determine whether longer blocks help. Verification cost also rises when the target becomes compute-bound. The laboratory evaluates this trade-off under a stated synthetic cost model rather than claiming a measured engine speedup.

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

# A four-token page is represented by a list of token IDs as stand-ins for K/V.
# Both requests share the same full page and partial tail at the start.
pages = {0: [10, 11, 12, 13], 1: [14, 15]}
references = {0: 2, 1: 2}
blocks_a, blocks_b = [0, 1], [0, 1]

def append_to_shared_tail(blocks, token, free_page):
    tail = blocks[-1]
    assert len(pages[tail]) < 4 and references[tail] > 1
    assert free_page not in pages
    pages[free_page] = [*pages[tail], token]
    references[free_page] = 1
    blocks[-1] = free_page
    references[tail] -= 1

def read_blocks(blocks):
    return [token for block in blocks for token in pages[block]]

def release_blocks(blocks):
    for block in blocks:
        references[block] -= 1
        if references[block] == 0:
            del pages[block], references[block]

append_to_shared_tail(blocks_a, 16, free_page=2)
assert read_blocks(blocks_a) == [10, 11, 12, 13, 14, 15, 16]
assert read_blocks(blocks_b) == [10, 11, 12, 13, 14, 15]
assert references[blocks_b[-1]] == 1
pages[blocks_b[-1]].append(26)
assert len(pages) == 3
release_blocks(blocks_a)
assert len(pages) == 2 and references == {0: 1, 1: 1}
assert read_blocks(blocks_b) == [10, 11, 12, 13, 14, 15, 26]
release_blocks(blocks_b)
assert not pages and not references
print("Shared prefix remains intact after divergence and cancellation.")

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

If first-token latency rises at peak traffic while an isolated prefill benchmark is unchanged, the missing time may be in the queue. Begin with a service that processes requests one at a time. Then give several requests a shared batch and track which quantities depend on the batch size, cache state and admission policy.

### Queueing models for a serving system

**Pollaczek–Khinchine.** Consider a single server with Poisson arrivals at rate $\lambda$, independent service times $X$ with mean $\mathbb E[X]$ and second moment $\mathbb E[X^2]$, first-come-first-served order and utilization $\rho=\lambda\mathbb E[X]<1$. A newly arriving request waits for the remaining service of the request in service, if any, plus the full service of everyone already queued. Poisson arrivals see time averages (the PASTA property), so the expected number queued is the time-average $\mathbb E[N_q]=\lambda\mathbb E[W_q]$ by Little's law, and the server is busy with probability $\rho$. During a service interval of length $x$, the remaining time falls linearly from $x$ to zero. The area under that line is $x^2/2$. Over many jobs the mean area per busy second is the expected area per job, $\mathbb E[X^2]/2$, divided by the expected busy time per job, $\mathbb E[X]$. This is the average remaining service conditional on finding the server busy. The queued jobs contribute their complete service times, each with mean $\mathbb E[X]$, since their own service durations have not yet affected whether they are waiting. Adding the two contributions gives

```math
\mathbb E[W_q]=\lambda\mathbb E[W_q]\thinspace\mathbb E[X]+\rho\frac{\mathbb E[X^2]}{2\mathbb E[X]}
\quad\Longrightarrow\quad
\mathbb E[W_q]=\frac{\lambda\mathbb E[X^2]}{2(1-\rho)}.
```

The waiting time depends on the second moment of the service time, and it diverges as $1/(1-\rho)$. Deterministic service has $\mathbb E[X^2]=\mathbb E[X]^2$ and exponential service $2\mathbb E[X]^2$, so at equal mean an exponential server queues twice as long, and a heavy-tailed mixture longer still.

**Why a few long jobs hurt.** Compare two servers whose jobs take one unit of time on average. On the first, every job takes exactly 1. Someone who arrives while it is busy finds half a unit left on average. On the second, 90% of the jobs take 0.5 and 10% take 5.5. The mean square is $0.9\times0.25+0.1\times30.25=3.25$, so the average remaining time is $3.25/2=1.625$. This is more than a whole average job. The reason is that a long job occupies the server for longer, so a new arrival is more likely to find a long job running than a short one.

**Tails.** For exponential service (M/M/1), the response time $T=W_q+X$ is exactly exponential with rate $\mu-\lambda$, where $\mu=1/\mathbb E[X]$. Its $q$-quantile is $-\ln(1-q)/(\mu-\lambda)$, so the 99th percentile is $\ln100/(\mu-\lambda)\approx4.6/(\mu(1-\rho))$: 23 service times at $\rho=0.8$ and 46 at $\rho=0.9$. A service-level objective on a high percentile therefore forces utilization well below one even when the mean looks comfortable. For general service times, the tail of the waiting time is governed by the tail of $X$; with heavy-tailed service the waiting-time tail is heavier still, which is the queueing reason to bound output lengths and to separate long requests.

**Bursty arrivals.** When arrivals are not Poisson, Kingman's approximation for a G/G/1 queue is

```math
\mathbb E[W_q]\approx\frac{\rho}{1-\rho}\cdot\frac{c_a^2+c_s^2}{2}\cdot\mathbb E[X],
```

with $c_a^2$ and $c_s^2$ the squared coefficients of variation of inter-arrival and service times. It is exact for M/M/1 ($c_a^2=c_s^2=1$) and becomes accurate in heavy traffic. At $\rho=0.8$ with exponential service, Poisson arrivals wait 4 service times on average. With burstier arrivals, $c_a^2=4$, the approximation gives $4\times(4+1)/2=10$. Bursts ($c_a^2>1$) multiply waiting in the same way as variable service, which is why load tests must use realistic arrival processes rather than Poisson streams or closed loops.

### Why pooling changes the wait

Suppose $c$ identical replicas draw requests from a single first-come, first-served queue. Arrivals are Poisson with rate $\lambda$ and service times are independent and exponential at rate $\mu$ per replica. The offered load $a=\lambda/\mu$ is the mean number of servers' worth of work arriving per unit time. We need $a< c$. Define $\rho=a/c$ and let $p_n$ be the fraction of time there are $n$ requests in the system, including those being served.

When there are $n< c$ requests, there are $n$ active replicas, so their total departure rate is $n\mu$. Balance the probability flow between each pair of neighboring states. From $n-1$ to $n$ the flow is $p_{n-1}\lambda$, and from $n$ to $n-1$ it is $p_n n\mu$ for $1\le n\le c$. Repeated division gives $p_n=p_0 a^n/n!$ up to $c$. With all replicas busy, the total departure rate stays at $c\mu$, so states $c+j$ have probabilities $p_c\rho^j$ for $j\ge0$. This is a geometric tail with sum $p_c/(1-\rho)$. Normalize the probabilities to sum to one. The probability that an arrival sees all replicas busy, called Erlang C, is then

```math
C(c,a)=\frac{\dfrac{a^c}{c!}\dfrac{1}{1-\rho}}
              {\displaystyle\sum_{k=0}^{c-1}\frac{a^k}{k!}
                 +\dfrac{a^c}{c!}\dfrac{1}{1-\rho}}.
```

A Poisson arrival samples the time-stationary occupancy. Conditional on waiting, the chance that there are $j$ people already queued is $(1-\rho)\rho^j$. The newcomer then needs $j+1$ completions before service starts. During that wait all replicas stay busy, and their memoryless times to completion give a completion rate $c\mu$. In time $t$ the number of such potential completions has a Poisson law with mean $c\mu t$. If there are $k$ potential completions by $t$, the arrival still waits exactly when $j\ge k$, which has conditional probability $\rho^k$. Summing over $k$ gives

```math
P(W_q>t\mid W_q>0)
=e^{-c\mu t}\sum_{k=0}^{\infty}\frac{(c\mu t\rho)^k}{k!}
=e^{-(c\mu-\lambda)t}.
```

Multiply by $C(c,a)$ to get the unconditional probability of waiting beyond $t$. As a check, set $c=2$, $\lambda=\mu=1$ in units of requests per second. Then $a=1$, $\rho=1/2$, and the numerator of $C$ is $(1/2)(2)=1$. The sum in the denominator is $1+1+1=3$, so one arrival in three waits. The fraction waiting longer than one second is $e^{-1}/3\approx0.123$.

For larger $c$, the lab bypasses factorials by using the Erlang B recursion $B_0=1$, $B_k=aB_{k-1}/(k+aB_{k-1})$. Erlang B here normalizes only the states through $c$, as if arrivals found the system full and left. To get Erlang C from it, scale the full-state weight by $1/(1-\rho)$, then normalize again. The result is $C=B_c/(1-\rho+\rho B_c)$.

With a large pool and an objective on the *probability of any wait*, square-root staffing uses spare capacity proportional to $\sqrt a$. The wait-duration objective below also depends on the exponential factor $e^{-(c\mu-\lambda)t}$. Its minimum replica count should come from the full tail formula; the two objectives can require different spare capacity. A continuously batched accelerator is not a fixed-rate replica. Use the model to reason about pooling and compare its predictions with the measured service curve before using it for capacity. [Halfin and Whitt, 1981](https://www.columbia.edu/~ww2040/Halfin81.pdf).

### A continuously batched server as a birth–death chain

Suppose a replica can decode one token for each of $n$ active sequences in $T(n)=a+bn$ seconds. The parameter $a$ stands for work shared across the batch, such as a weight read, and $b$ for work that grows with batch size. At most $B_{\max}$ sequences can be active. Suppose each sequence completes after a token with probability $1/\bar L$. One iteration can finish several requests at once. A continuous-time birth–death approximation replaces these batched completions with individual departures at the same mean rate. If $j$ requests are in the system including the queue, set $m(j)=\min(j,B_{\max})$ for the active count and use

```math
\mu(j)=\frac{m(j)}{\bar L\,[a+b m(j)]}
```

departures per second when $j>0$. This divides the expected number $m(j)/\bar L$ of completions in one iteration by the iteration time. Added to a Poisson arrival rate $\lambda$, it gives the birth–death approximation.

Its stationary probabilities satisfy $\pi(j)\mu(j)=\pi(j-1)\lambda$, so successive ratios after reaching the cap are constant. They must be less than one for the distribution to have a finite total:

```math
\lambda< \lambda_{\max}=\frac{B_{\max}}{\bar L(a+b B_{\max})}.
```

With $a=20$ ms, $b=0.5$ ms and $B_{\max}=64$, a full iteration takes 52 ms and produces 64 tokens. For $\bar L=200$, that is capacity for about $6.15$ requests per second. With just one active sequence the same estimate is $1/(200\cdot0.0205)\approx0.244$ requests per second, although that one sequence gets a token every 20.5 ms. Batching increases aggregate capacity by sharing the fixed cost while increasing the interval seen by a sequence in a full batch. At variable load, request-average, token-average and percentile inter-token latency depend on the distribution of batch sizes encountered by requests. Little’s law can estimate mean response time from $\sum_j j\thinspace\pi(j)$ and $\lambda$, including queueing.

Real output lengths are not geometric, and arrivals join only at iteration boundaries, so the chain is an approximation; the laboratory measures its accuracy. The structural conclusion holds more generally. Dai et al. (2025, abstract) prove, in a fluid-limit framework for batched processing networks, that a broad class of *work-conserving* schedulers, those that never leave a batch slot idle while requests wait and memory allows, achieve the maximum throughput for single requests and for agent workloads with fork–join structure; they find that Orca and Sarathi-Serve are throughput-optimal in this sense while static batching and a version of vLLM's default scheduler are not maximally stable. Static batching wastes the capacity that finished sequences leave idle until the longest sequence in the batch ends, so its stability region is strictly smaller.

### Scheduling: what to admit and what to preempt

When memory caps the batch, the scheduler decides which waiting request to admit next. For a single server and a set of jobs available together, ordering by shortest processing time minimizes the mean completion time: if a longer job $i$ immediately precedes a shorter job $j$, exchanging them shortens $j$'s completion by $x_i$ and lengthens $i$'s by $x_j< x_i$, so the sum falls. For example, a job of 6 followed by a job of 1 finish at times 6 and 7, with mean 6.5. In the other order they finish at 1 and 7, with mean 4. With arrivals, known job lengths, and preemption without overhead on one server, shortest remaining processing time minimizes mean response time. [Schrage, 1968](https://doi.org/10.1287/opre.16.3.687). An LLM server does not know output lengths in advance, so it can only order by a *predicted* length, from a classifier on the prompt or the request's declared limit. Ordering by prediction reduces the mean and median latency, degrades gracefully with prediction noise, and penalizes long requests, whose tail latency grows and which can starve under sustained load without an aging rule. A fairness policy such as the virtual-token counter of Sheng et al. (2023, abstract) instead equalizes service across clients rather than minimizing the mean. The objective (mean, tail, per-client fairness) decides the policy; none is best for all three.

**Preemption: swap or recompute.** When the cache pool is exhausted, a running sequence of $S$ tokens can be preempted by copying its cache to host memory and back, which costs about $`2Sc/\mathrm{BW}_{\mathrm{host}}`$, or by discarding the cache and recomputing it by prefill later, which costs about $2PS/F_{\mathrm{eff}}$ plus attention. The ratio

```math
\frac{t_{\mathrm{recompute}}}{t_{\mathrm{swap}}}\approx\frac{P\thinspace\mathrm{BW}_{\mathrm{host}}}{F_{\mathrm{eff}}\thinspace c}
```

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

**Measured results.** At utilization 0.8 with mean service time one, the simulated mean waits were 2.006, 3.996 and 6.390 for deterministic, exponential and two-point mixture service, against Pollaczek–Khinchine values of 2.000, 3.994 and 6.475; the mixture converges slowly because rare long services dominate. The M/M/1 99th-percentile response was 22.47 service times against $\ln100/0.2=23.03$, with mean 5.00 against 5.00. With hyperexponential arrivals of squared coefficient of variation 3.91, the mean wait was 10.07 against Kingman's 9.81 and 4.00 for Poisson arrivals at the same load. For ten servers at eight Erlangs, the probability of waiting was 0.416 against Erlang C's 0.409, and the mean wait 0.212 against 0.205. Meeting $`P(W_q>0.25)\le1\%`$ needed 14 servers at 8 Erlangs (utilization 0.571), 92 at 80 (0.870) and 816 at 800 (0.980): the excess capacity grew from 6 to 12 to 16 servers, far slower than the load. The batched server's capacity was 6.154 requests per second against 0.244 unbatched. At loads of 0.5, 0.8 and 0.9 of capacity, the birth–death chain predicted mean response times of 5.92, 8.08 and 9.41 s; the iteration-level simulation gave 5.80, 7.98 and 9.26 s with geometric lengths and 5.93, 8.09 and 10.20 s with log-normal lengths of the same mean, so the chain is accurate for this model below 0.8 and optimistic for heavy-tailed lengths near saturation. With a batch cap of 8 at load 0.9 and log-normal lengths, FCFS admission gave mean, median and 99th-percentile response times of 12.2, 8.4 and 50.8 s; shortest-predicted-first with exact predictions gave 6.9, 3.1 and 62.8 s, and with log-normal prediction noise of 0.5 and 1.5, 7.1, 3.2, 64.9 s and 7.9, 3.4, 73.9 s. Ordering by prediction halved the mean even with noisy predictions and raised the 99th percentile by 24% to 45%, the trade-off the theory predicts. The preemption arithmetic gave 35.4 µs to recompute and 3.28 µs to swap a token (ratio 10.8), and a ratio of 1.3 without GQA.

### Prefix-cache hit rates and cache-aware routing

The value of a prefix cache is its hit rate, which depends on the popularity distribution of prefixes and on capacity. Under the independent reference model, prefix $i$ is requested with probability $q_i$ per request, independently. [Che, Tung and Wang's approximation (2002, §III)](https://doi.org/10.1109/JSAC.2002.801752) for an LRU cache holding $K$ items introduces a characteristic time $T_C$, the time an item survives in the cache after its last request, defined by $\sum_i(1-e^{-q_iT_C})=K$; item $i$ is in the cache at a request with probability $1-e^{-q_iT_C}$, so the hit rate is

```math
h(K)=\sum_iq_i\big(1-e^{-q_iT_C}\big).
```

The approximation is accurate for large catalogues and is easy to evaluate for any popularity law. For Zipf-like popularity, $h$ grows sublinearly in $K$: doubling the cache gives less than double the hits, and the marginal value of capacity falls as the tail of rarely used prefixes is reached. Prefix caches hold blocks of different sizes, so in practice $K$ is a byte budget and items are weighted by their size; the same characteristic-time reasoning applies with bytes.

**A small case that can be checked.** Three prefixes are requested with probabilities 0.7, 0.2 and 0.1, and the cache holds one. With LRU it always holds the last prefix requested, so a hit happens when two requests in a row are the same. The exact hit rate is $0.49+0.04+0.01=0.54$. The approximation solves $\sum_i(1-e^{-q_iT_C})=1$, which gives $T_C=1.40$, and predicts 0.50. With only three prefixes the error is visible. The laboratory below uses 10,000 prefixes, where the prediction is much closer.

Routing changes the effective capacity. With $R$ replicas each holding $K$ items, random routing sends every prefix to every replica, so each cache sees the full popularity distribution and the hit rate is $h(K)$. Routing by a hash of the prefix sends each prefix to one replica, so the replicas partition the catalogue and the system behaves like one cache of $RK$ items, with hit rate close to $h(RK)$. The price is load imbalance: the replica that owns the most popular prefixes receives more than its share of the traffic, and a single prefix with probability $q_1>1/R$ cannot be balanced at all. Practical routers ([SGLang's cache-aware dispatcher](https://arxiv.org/abs/2312.07104), [Preble's prompt scheduler](https://arxiv.org/abs/2407.00023) and [Mooncake's cache-aware architecture](https://arxiv.org/abs/2407.00079)) combine the two, routing by prefix while the target replica's load is within a bound and falling back to the least-loaded replica otherwise, and replicate very popular prefixes. Exact prefix matching also requires every input that affects the cache (model version, adapter, position convention, multimodal content) to be part of the key, as derived earlier.

### When disaggregation raises goodput

Colocating prefill and decode on the same accelerators couples their latencies: a prefill chunk added to an iteration lengthens that iteration for every decoding sequence, and decode iterations delay the next prefill chunk. Disaggregation removes the coupling at the cost of a cache transfer and a split of the hardware. A first model makes the trade-off explicit. With $G_p$ prefill workers, Poisson arrivals and service time $\kappa S$ for prompt length $S$, the prefill pool is an M/G/$`G_p`$ queue. Pollaczek–Khinchine gives the mean queue wait for $G_p=1$. Erlang C gives the exact waiting distribution for multiple workers with exponential service times of equal rate. For general prompt lengths and several workers, simulate or measure the queue. If prefill emits the first token, TTFT is prefill queue wait plus prefill service. The handoff can then delay the second token and counts in first-to-last-token time. If the decode worker emits the first token, handoff and any decode startup also enter TTFT. Label the convention to compare the two systems fairly. In a colocated model, a decode iteration with $n$ active sequences and $m$ prefill tokens lasts $a+bn+\kappa m$, so the prompt chunk changes the next-token gap for every sequence in that iteration.

The consequence is that the benefit depends on the service-level objective. When the TPOT objective is tight relative to $a$, any prefill added to decode iterations violates it, and a separate decode pool can run at high concurrency while still meeting it. When TPOT is loose and TTFT tight, colocation lets every accelerator take part in prefill, while a disaggregated system with a fixed split has fewer prefill servers. DistServe (Zhong et al., 2024, abstract) chooses the number of prefill and decode instances and the parallelism of each to maximize goodput, the request rate at which a target fraction of requests meets both objectives, and reports large gains on its workloads; Splitwise and Mooncake make the same split for cost and for KV-cache-centric scheduling. DeepSeek-V3 deploys its MoE model with separate prefill units of 32 GPUs (expert parallelism 32) and decode units of 320 GPUs (expert parallelism 320, one expert per GPU, with 64 GPUs hosting redundant and shared experts), and duplicates high-load experts based on load statistics refreshed about every ten minutes (Section 3.4, checked in the HTML version). The disaggregation there also lets each stage use the expert-parallel degree its batch size needs.

### Speculation with several drafts, and under batching

**Several drafts.** A single draft is accepted with probability $1-\mathrm{TV}(p,q)$. Proposing $k$ independent drafts from $q$ and verifying them in turn with *recursive* rejection keeps exactness and raises acceptance. Let $r_1=p$. At round $j$, draw $x\sim q$ and accept it with probability $\min(1,r_j(x)/q(x))$; on rejection set $r_{j+1}=\max(r_j-q,0)/\beta_j$, where $\beta_j=\sum_x\max(r_j(x)-q(x),0)$ is the rejection probability; after $k$ rejections, sample from $r_{k+1}$. Each round is an ordinary speculative step whose target is $r_j$, so by the single-draft identity it outputs $x$ with probability $\min(q,r_j)(x)$ and otherwise passes to round $j+1$ with total mass $\beta_jr_{j+1}(x)=\max(r_j(x)-q(x),0)$. Since $\min(q,r_j)+\max(r_j-q,0)=r_j$, induction from the last round shows the output distribution is $r_1=p$. The acceptance probability after $k$ rounds is $1-\prod_j\beta_j$. More drafts do not always help. Return to the example with $p=(0.3,0.4,0.3)$ and $q=(0.6,0.4,0)$. The first draft is rejected with probability 0.3, and the residual then puts all its mass on C. The draft model never proposes C, so $\beta_2=1$ and a second draft from the same model is always rejected. [SpecInfer, §4.3](https://arxiv.org/html/2305.09781v4) describes a multi-step sampling rule for draft trees. [SpecTr](https://arxiv.org/abs/2310.15141) frames verification as an optimal transport problem. Hu et al. (2025, abstract) study the optimal acceptance rate for multiple drafts. Block verification (Sun et al., 2024, abstract) instead verifies a single block of $\gamma$ drafts jointly and proves that its expected number of accepted tokens is optimal among valid verification rules and never worse than token-by-token verification, with reported wall-clock gains of 5% to 8%.

**Batching limits speculation.** Speculation trades extra arithmetic for fewer weight reads, so it pays only while verification is memory-bound. With the roofline step time $t(m)=\max(W/\mathrm{BW},\thinspace2Pm/F)$ for $m$ tokens in a forward pass, a batch of $B$ sequences each verifying $\gamma+1$ tokens costs $t(B(\gamma+1))$, and the drafts cost $\gamma t_q(B)$. The speedup over ordinary decoding is

```math
\frac{\mathbb E[N]\thinspace t(B)}{t(B(\gamma+1))+\gamma t_q(B)},
```

with $\mathbb E[N]$ the expected tokens per verification. While $B(\gamma+1)$ is below the ridge $m^\star=WF/(2P\thinspace\mathrm{BW})$, the verification costs the same as one step and the speedup is $\mathbb E[N]/(1+\gamma t_q/t)$; once $B(\gamma+1)$ exceeds the ridge, verification cost grows linearly and the speedup falls below one at a batch size near $m^\star\mathbb E[N]/(\gamma+1)$, ignoring the draft cost. For the 70B example at 60% of peak arithmetic, the ridge is 177 tokens per pass. Take $\gamma=4$, 3.36 expected tokens per pass and a draft step that costs 5% of a target step. At batch 32, verification processes 160 tokens, still below the ridge, and the speedup is $3.36/1.2=2.8$. At batch 64 it processes 320 tokens and costs $320/177=1.81$ ordinary steps, so the speedup drops to $3.36/2.01=1.67$. Engines therefore disable or shorten speculation at high load, and drafts that reuse the target's features (EAGLE, EAGLE-2's dynamic draft trees, EAGLE-3's multi-layer feature fusion with "training-time test") aim to raise $\mathbb E[N]$ enough to keep a gain at moderate batch sizes; EAGLE-3 reports up to 6.5 times speedup and a 1.38 times throughput gain at batch 64 in SGLang (abstract).

### KV-cache compression

**Quantization axis.** The keys of many trained models have a few channels with large magnitude across all tokens, while the values have no such channel structure. A per-token scale for keys is set by the outlier channels and leaves the ordinary channels with a coarse grid, whereas a per-channel scale (computed over a group of tokens) adapts to each channel. Values enter the output as a convex combination, so their per-token errors average out. This is the argument behind KIVI's choice of per-channel quantization for keys and per-token quantization for values at 2 bits (Liu et al., 2024, abstract); KVQuant adds per-channel pre-RoPE key quantization and non-uniform levels (abstract). Errors in keys act through the softmax, so the right metric is the change in attention weights, for example their total variation, not the error of the keys themselves.

**Eviction.** Keeping only a subset $S$ of the cached tokens and renormalizing the attention over them gives an output $\hat o=\sum_{i\in S}a_iv_i/A_S$, where $A_S=\sum_{i\in S}a_i$ is the retained attention mass. Writing $o=A_S\hat o+\sum_{i\notin S}a_iv_i$,

```math
\Vert o-\hat o\Vert=\Big\Vert\sum_{i\notin S}a_iv_i-(1-A_S)\hat o\Big\Vert\le2(1-A_S)\max_i\Vert v_i\Vert.
```

The error is controlled by the evicted attention mass, so a good eviction policy keeps the tokens with the largest attention. For example, three cached tokens have attention weights 0.6, 0.3 and 0.1 and values 1, 2 and 10. The full output is 2.2. Without the third token the output is $(0.6+0.6)/0.9=1.33$. The error of 0.87 is below the bound of $2\times0.1\times10=2$. It is large because the token with the least attention had the largest value: attention alone does not tell the whole story. Attention sinks (Xiao et al., 2023, abstract), early tokens that receive large attention regardless of content, explain why a pure sliding window fails and keeping the first few tokens plus a window works; heavy-hitter policies such as H2O (abstract) keep tokens with large accumulated attention. The bound uses the attention of the current query, which an online policy does not know in advance; policies estimate it from past queries, and tokens that become important later (a fact needed at the end of a long document) are the failure case.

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
s44b_traffic = s44b_stream[50_000:]
s44b_destinations = s44b_rng.integers(0, s44b_R, len(s44b_traffic))
s44b_rand_hits = 0.0
for r in range(s44b_R):
    trace = s44b_traffic[s44b_destinations == r]
    s44b_rand_hits += len(trace) * s44b_lru(trace, s44b_K)
s44b_rand = s44b_rand_hits / len(s44b_traffic)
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
    n = len(arr)
    first, fin = np.empty(n), np.empty(n)
    free = 0.0
    for i, arrival in enumerate(arr):
        free = max(arrival, free) + s44b_pf * S[i]
        first[i] = free                  # Prefill emits the first token.
    fin[:] = first                       # One-token responses are now finished.
    ready = first + s44b_xfer
    order = np.flatnonzero(L > 1)         # Positive remaining token count only.
    t, k, dec = 0.0, 0, {}
    while k < len(order) or dec:
        while k < len(order) and ready[order[k]] <= t:
            i = order[k]
            dec[i] = L[i] - 1
            k += 1
        if not dec:
            t = ready[order[k]]
            continue
        t += s44b_dec_a + s44b_dec_b * len(dec)
        for i in list(dec):
            dec[i] -= 1
            if dec[i] == 0:
                fin[i] = t
                del dec[i]
    return first - arr, (fin - first) / np.maximum(L - 1, 1)


def s44b_attain(ttft, tpot, slo_ttft, slo_tpot):
    warmup = len(ttft) // 10
    return np.mean((ttft[warmup:] <= slo_ttft) & (tpot[warmup:] <= slo_tpot))


simple_ttft, simple_tpot = s44b_disaggregated(
    np.array([0., 1.]), np.array([100, 100]), np.array([1, 2])
)
np.testing.assert_allclose(simple_ttft, [100 * s44b_pf, 100 * s44b_pf])
np.testing.assert_allclose(simple_tpot, [0, s44b_xfer + s44b_dec_a + s44b_dec_b])

slos = [(1.0, 0.025), (2.5, 0.040), (1.0, 0.100)]
capacity = {kind: {slo: (0.0, 0.0) for slo in slos}
            for kind in ("colocated", "disaggregated")}
for lam in np.arange(0.5, 8.01, 0.25):
    rng = np.random.default_rng(4412)
    arr, S, L = s44b_requests(lam, 1500, rng)
    assignment = rng.integers(0, 2, len(arr))
    co_ttft, co_tpot = np.empty(len(arr)), np.empty(len(arr))
    for gpu in (0, 1):
        chosen = assignment == gpu
        co_ttft[chosen], co_tpot[chosen] = s44b_colocated(arr[chosen], S[chosen], L[chosen])
    metrics = {"colocated": (co_ttft, co_tpot), "disaggregated": s44b_disaggregated(arr, S, L)}
    for kind, (ttft, tpot) in metrics.items():
        for slo in slos:
            fraction = s44b_attain(ttft, tpot, *slo)
            if fraction >= 0.9:
                capacity[kind][slo] = (lam, lam * fraction)
for slo in slos:
    for kind, capacities in capacity.items():
        offered, goodput = capacities[slo]
        assert 0.9 * offered <= goodput <= offered
        print(f"{kind}, TTFT<={slo[0]} s and TPOT<={slo[1]*1000:.0f} ms: "
              f"SLO capacity {offered:.2f} req/s; estimated goodput there {goodput:.2f} req/s")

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

**Measured results.** *Prefix cache.* For 10,000 prefixes with Zipf(0.9) popularity and room for 500, LRU hit 0.456 of requests and the Che approximation predicted 0.455. Over eight replicas, random routing hit 0.454, while routing by prefix hash hit 0.798 (Che at eight times the capacity: 0.803); the busiest replica received 0.240 of the traffic against a fair share of 0.125, with the most popular prefix alone accounting for 0.064. *Disaggregation.* The simulator sends the same synthetic arrival trace to both configurations. Under colocation, an independent random assignment sends each request to one of the two GPUs. Under disaggregation the prefill GPU emits the first token and the decode GPU takes over after the cache transfer. Each row reports the highest scanned offered rate at which at least 90 percent meet both objectives, and estimated goodput at that rate. The estimate multiplies the offered rate by the joint passing fraction. A finite trace drained after arrivals stop cannot establish steady-state capacity or real GPU performance. The SLOs, prefill/decode split, transfer cost and chunk size are all part of this comparison. *Multi-draft speculation.* With one, two and four drafts, acceptance was 0.701, 0.745 and 0.814 (single-draft theory 0.700), and the output distribution matched the target to within 0.0015 in every case. *Batching.* Under the roofline cost model for the 70B example with $\gamma=4$, $\alpha=0.8$ and a draft costing 5% of a target step, the speedup was 2.80 up to batch 32, 1.68 at 64, 0.88 at 128 and 0.65 at 512; it fell to one at batch 112, against a ridge of 177 tokens per step. *KV compression.* With two key channels fifteen times larger than the rest, 4-bit keys changed the attention weights by a mean total variation of 0.244 with per-token scales and 0.124 with per-channel scales; at 2 bits the figures were 0.829 and 0.497. Keeping 128 of 1,024 cached tokens, a recent window retained 0.109 of the attention mass (mean relative output error 2.959), a sink plus window 0.291 (1.175) and the heavy hitters 0.795 (0.331); the derived bound held for every query. The heavy-hitter policy here is an oracle that uses the true attention of these queries, and relative errors above one mean the approximation is worse than outputting zero, which is what evicting most of the mass does.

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

**"How would you serve 1,000 fine-tuned versions of one model?"** Train them as LoRA adapters, keep one copy of the base weights, and compute the adapter term separately for each request so that different adapters share a batch. Keep the inactive adapters in CPU memory. Include the adapter in the prefix-cache key. Merge an adapter into its own copy only when its traffic fills a replica.

**"Two requests have the same prompt. Why might the second one miss the prefix cache?"** The first may not have finished its prefill, its blocks may have been evicted, the requests may have reached different replicas, or something else in the key differs, such as the adapter, the tenant or an image. In a cache of full blocks, the last incomplete block always misses.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Inference questions are increasingly common for research engineers, because serving cost and latency now constrain model design. The answers use nominal hardware figures for arithmetic only.

**Q1 (math). "Estimate the time per output token of a 70B model in bfloat16 served on 8 H100s with tensor parallelism, at batch size one."** Decoding at batch size one is memory-bound: each step reads all weights. The weights are $140$ GB, $17.5$ GB per GPU with 8-way tensor parallelism; at $3.35$ TB/s, reading them takes at least $5.2$ ms. The KV cache adds a little at short contexts (320 KiB per token for this model, Chapter 17, Q4, so 1.3 GB for a 4K context, split over 8 GPUs). Each layer also needs two all-reduces of a tiny activation, about $16$ KB, whose cost is dominated by latency, perhaps 10 to 20 μs each, so $160$ all-reduces add 2 to 3 ms. If transfers and reductions were on the critical path and the assumed link timings held, this accounts for roughly 7 to 9 ms before other overhead. A real time-per-token estimate needs the execution trace, including overlap, scheduling and host costs. Larger batches amortize the weight reads, so total throughput grows almost linearly with batch size until the KV-cache reads or the compute limit dominate; that crossover is the subject of the short questions above.

**Q2 (math).** A replica receives 20 admitted requests per second. Each request spends 10 seconds in active decode. Assume the cache contains 2,000 prompt tokens at decode entry and grows approximately linearly to 2,500 tokens when the response finishes. At 320 KiB per token, how much cache is occupied on average? How would you size a hard cap?

The mean active decode concurrency is $20\cdot10=200$. Each request holds an average of $(2000+2500)/2=2250$ cached tokens *during decode*, so the mean cache use is $200\cdot2250\cdot327{,}680=147{,}456{,}000{,}000$ bytes, or about 147.5 GB. This uniform-length example is an application of an area argument. Sum the token-seconds held by each active request, and divide by observation time. For mixed requests, the mean is $\lambda c\thinspace\mathbb E[\int_0^D S(t)\thinspace dt]$, with $D$ the active residence duration and $S(t)$ its cache length as a function of age. A longer request contributes more time. Multiplying average concurrency by an unweighted mean of completed lengths can misestimate the resident cache.

If every admitted request reserves its full 2,500-token capacity, a 400 GB pool fits $\lfloor400\times10^9/(2500\cdot327{,}680)\rfloor=488$ such reservations before block overhead. The cap could be lower on the most loaded rank, and a timing cap can be lower still. If a separate queue holds only tokens and request metadata before prefill, those queued requests are part of end-to-end concurrency and absent from the active KV total.

**Q3 (depth). "Why is continuous batching so much better than static batching for LLM serving?"** With static batching, a batch of requests is formed and run until every request in it has finished; requests that finish early leave their slots idle, and new requests wait for the whole batch, so utilization falls and latency rises when output lengths vary, which they do by orders of magnitude (in the laboratory's simulation with log-normal output lengths and batches of 32, static batching keeps only 19% of the batch slots busy). Continuous (iteration-level) batching, introduced in Orca (Yu et al., 2022), reschedules at every decoding step: finished sequences leave the batch immediately and waiting requests join, so the batch stays full. Combined with paged KV-cache memory (PagedAttention, the short questions above), which removes fragmentation from variable-length caches, this raised throughput several-fold over earlier systems in reported benchmarks. The remaining scheduling problem is mixing prefill, which is compute-heavy, with decode steps of other requests, which chunked prefill and prefill–decode disaggregation (Q5) address.

**Q4 (depth). "What is prefix caching, and when does it pay off?"** Many requests share long prefixes: a system prompt, few-shot examples, a document being discussed in several turns, or earlier turns of a conversation. The KV cache for a shared prefix depends only on those tokens (with standard positional encodings starting at position zero), so it can be computed once and reused, skipping prefill for the shared part and saving memory by sharing physical cache blocks. SGLang's RadixAttention stores cached prefixes in a radix tree and matches each new request's longest cached prefix, with least-recently-used eviction. It pays off when prefixes are long and shared: for a 2,000-token system prompt shared by all requests, prefill work per request falls by most of its cost and time to first token improves correspondingly. It pays off little for unique prompts, and cache hits require exact token-level matches, so templating that inserts timestamps or user names at the start of the prompt destroys reuse; such variable content should be placed after the shared part.

**Q5 (depth). "Why do some systems run prefill and decode on different GPUs?"** Prefill is compute-bound and benefits from large batches of tokens; decode is memory-bound and benefits from many concurrent sequences, low latency per step, and plenty of memory for KV caches. On the same GPUs, a long prefill inserted into a decoding batch stalls all the decoding sequences for that iteration, hurting time per output token, while prioritizing decode delays prefill and hurts time to first token. Chunked prefill splits long prompts into pieces mixed into decode iterations, which smooths the interference. Disaggregation (DistServe, Splitwise, Mooncake) goes further: prefill and decode run on separate pools of GPUs, each with its own parallelism configuration and batch size, and the KV cache of each request is transferred from the prefill pool to the decode pool over a fast network. The costs are the transfer of the KV cache, which for long prompts is gigabytes, and more complex scheduling; the benefit is meeting both latency targets at higher throughput ("goodput").

**Q6 (math). "Estimate the cost per million output tokens."** If a node of 8 GPUs costs $c$ per hour and sustains a total throughput of $R$ output tokens per second at the latency target, the cost per million output tokens is $10^6c/(3600R)$. With a node price of 16 USD per hour (2 USD per GPU-hour) and $R=4{,}000$ tokens per second, that is about 1.11 USD per million output tokens; doubling throughput through larger batches or quantization halves it. Input tokens are cheaper per token, because prefill processes them in parallel at high utilization, which is why providers price input and output tokens differently. The estimate is sensitive to utilization: if traffic averages 40% of the provisioned peak, the effective cost is 2.5 times higher, so autoscaling and batching across many users matter as much as kernel efficiency.

**Q7 (stats). "How do you load-test an LLM service?"** Generate traffic with realistic distributions of prompt and output lengths (heavy-tailed, from logs if possible), realistic arrival processes (Poisson at least, with bursts), and realistic prefix sharing, since synthetic uniform prompts give misleading cache-hit rates and batch shapes. Measure time to first token and time per output token (or inter-token latency) at the median and at high percentiles, end-to-end latency, throughput, and error and timeout rates, as functions of the offered load, up to and beyond the target. Report goodput, the throughput of requests that meet the latency targets, since throughput alone rewards systems that queue requests indefinitely. Warm the system up first, run long enough to reach steady state, and repeat runs to estimate variability. Check output quality on a sample at each configuration, because quantization, speculative decoding acceptance settings, and batching bugs can change outputs.


**Q8 (math). "Requests arrive at 80 per second and one replica serves one request per second on average. How many replicas do you need so that at most 1% of requests wait more than a quarter of a service time?"** Treat each replica as a server with exponential request times and pool the replicas behind one queue, an M/M/$`c`$ system with offered load $a=80$ Erlangs. The probability of waiting longer than $t$ is $C(c,a)e^{-(c-a)\mu t}$ with Erlang C's $C(c,a)$, evaluated stably by the Erlang B recursion. The smallest $c$ meeting the objective is 92, a utilization of 0.870. At 8 Erlangs the same objective needs 14 replicas (utilization 0.571) and at 800 Erlangs 816 (0.980), in this model. The same wait objective costs proportionally fewer idle replicas when requests can share a larger pool. These are results for the stated fixed-rate queue. Continuous batching changes each replica's service rate with load and can move a real service in either direction. Benchmark against the same waiting and inter-token targets.

**Q9 (depth). "Your server is memory-bound at a small batch. Should it admit the shortest requests first?"** Ordering by shortest processing time minimizes the mean completion time by an exchange argument, and shortest-remaining-processing-time is optimal for mean response with arrivals. Output lengths are unknown, so the scheduler orders by a predicted length. In the laboratory with a batch cap of 8 at load 0.9, prediction-ordered admission halved the mean response time (12.2 s to 6.9 s with exact predictions, 7.9 s with log-normal prediction noise of 1.5) while raising the 99th percentile from 50.8 s to between 62.8 and 73.9 s. If the objective is a tail percentile or per-client fairness, the answer changes: add aging so long requests cannot starve, cap the advantage a short prediction can buy, or use a fair-share counter. State the objective before choosing the policy.

**Q10 (math). "Why does speculative decoding stop helping at large batch sizes, and where is the crossover?"** Verification of $\gamma+1$ tokens per sequence costs one step only while the forward pass is memory-bound, that is while $B(\gamma+1)$ is below the ridge $WF/(2P\thinspace\mathrm{BW})$ tokens per step. Beyond it the verification cost grows linearly with $B(\gamma+1)$ while the baseline step still costs a weight read, so the speedup becomes about $\mathbb E[N]m^\star/(B(\gamma+1))$ and reaches one near $B=\mathbb E[N]m^\star/(\gamma+1)$. For the 70B example on eight GPUs at 60% of peak, the ridge is 177 tokens; with $\gamma=4$ and $\alpha=0.8$, $\mathbb E[N]=3.36$, so the crossover is near 119, and the laboratory's full cost model with a draft costing 5% of a target step puts it at 112. Engines shorten or disable speculation as the batch grows, or use drafts with higher acceptance so that $\mathbb E[N]$ compensates.

```python
# Checks for the interview answers of this section.
# Q1: memory-bound lower bound on time per output token.
w_bytes = 70e9 * 2; per_gpu = w_bytes / 8; bw = 3.35e12
print(f"Q1 weight read per GPU {per_gpu / 1e9:.1f} GB -> {per_gpu / bw * 1e3:.2f} ms; KV cache at 4K context {320 * 1024 * 4096 / 1e9:.2f} GB; all-reduce payload {8192 * 2 / 1e3:.0f} KB")

# Q2: Little's law and KV memory.
arrival_rate, active_time = 20, 10
active = arrival_rate * active_time
mean_cache_bytes = active * ((2000 + 2500) / 2) * 320 * 1024
full_reservations = 400_000_000_000 // (2500 * 320 * 1024)
assert mean_cache_bytes == 147_456_000_000 and full_reservations == 488
print(f"Q2 mean active requests {active}, mean cache {mean_cache_bytes / 1e9:.3f} GB, "
      f"before page rounding {full_reservations} full reservations fit in 400 GB")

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

## Graded practice: serving a large model

The first five exercises need only the definitions and a calculator. The others are at interview level. Their themes appear in published collections of serving questions: first-token and per-token latency, cache size, paging, admission control, troubleshooting, autoscaling and disaggregation. The collections we read do not tie any of these questions to a candidate's report from a named company, so none is presented that way here. Try each exercise before reading its solution.

### Warm-up

**Exercise 44.8.** A client receives four tokens at 300, 340, 360 and 460 ms after sending its request. Compute TTFT, the mean gap and the largest gap. Which of them does a user notice?

*Solution.* TTFT is 300 ms. The gaps are 40, 20 and 100 ms, with mean $160/3=53.3$ ms and maximum 100 ms. The user notices the first wait and may notice the 100 ms pause. The mean hides the pause, which is why gaps are also reported as percentiles.

**Exercise 44.9.** A 7B model has 32 layers and 32 key-value heads of size 128, all in BF16. How much cache does a 32,768-token context need? What changes if the model has 8 key-value heads?

*Solution.* One token needs $2\times32\times32\times128\times2=524{,}288$ bytes, or 512 KiB. The context needs $32{,}768\times512$ KiB $=16$ GiB, more than the 14 GB of weights. With 8 key-value heads it needs a quarter of that, 4 GiB.

**Exercise 44.10.** Requests of 1, 5, 2 and 4 output tokens wait for a server with two slots. How many steps do static and continuous batching need, and what fraction of the slots is useful?

*Solution.* Static batching needs $5+4=9$ steps. With continuous batching, one slot runs the 5-token request. The other runs the requests of 1, 2 and 4 tokens one after another, which takes 7 steps. There are 12 useful tokens, so the fractions are $12/18=0.67$ and $12/14=0.86$. The last two steps still have an empty slot because no request is waiting.

**Exercise 44.11.** A prefix cache stores full blocks of 16 tokens. A new prompt of 100 tokens shares its first 50 tokens with a cached prompt. How many tokens must be processed? What if every prompt starts with the current time?

*Solution.* Three full blocks match, so 48 tokens are reused and 52 are processed. The two extra shared tokens are in a block that differs. If the time comes first, the first block differs in every request. All later hashes depend on it, so nothing is reused. Put the time after the shared text.

**Exercise 44.12.** The target distribution is $p=(0.5,0.3,0.2)$ and the draft distribution is $q=(0.7,0.2,0.1)$. Find the acceptance probability and the distribution used after a rejection. Then assume this acceptance at every position and compute the expected tokens per round for three drafts.

*Solution.* The acceptance probability is $0.5+0.2+0.1=0.8$. The remaining mass is $(0,0.1,0.1)$, so after a rejection the server samples from $(0,0.5,0.5)$. The expected number of tokens is $1+0.8+0.64+0.512=2.952$.

### Interview level

**Exercise 44.13.** "TTFT has tripled since yesterday. Time per output token is unchanged. How do you find the cause?"

*Solution.* First split TTFT into its parts for the slow requests: waiting in the queue, tokenization, loading (for example an adapter), prefill, and sending the first token. Decoding is healthy, so do not start with the decode kernels.

If the time is in the queue, compare arrivals and prompt lengths with yesterday, and check whether a replica is missing or the cache pool is full. A full pool blocks new requests while the running ones continue normally. If the time is in prefill, compare the number of processed prompt tokens per request. A lower prefix-cache hit rate is a common reason, for example after someone added a date at the start of the system prompt. A smaller prefill chunk also slows the first token and leaves decoding unchanged or faster.

Test the explanation before calling it the cause: restore the old prompt template on a small share of the traffic and see whether TTFT recovers. If users are suffering now, limit long requests or add replicas while you look.

**Exercise 44.14.** A replica has room for 40 GB of cache, and one token takes 327,680 bytes. A decode step with $n$ sequences takes $10+0.2n$ ms. Prefill runs at 50,000 tokens per second. Every request has a 1,000-token prompt and 400 output tokens, and the scheduler reserves all 1,400. The mean token gap must stay below 40 ms. How many requests per second can one replica serve? How many replicas are needed for 45 requests per second if each may be loaded to 75%?

*Solution.* Start with the time limit. At a gap of 40 ms a request decodes for 16 s, so $n=16\lambda$. Prefill uses a fraction $0.02\lambda=n/800$ of the time. The condition $10+0.2n=40(1-n/800)$ gives $n=120$ and $\lambda=7.5$.

Now check the memory. The pool holds $40\times10^9/327{,}680=122{,}070$ tokens, which is 87 reservations of 1,400. Memory is the tighter limit, so $n=87$. With fewer sequences the gap is shorter. A decode step takes 27.4 ms. If the gap is $g$ seconds, then $\lambda=87/(400g)$ and $g(1-0.02\lambda)=0.0274$. Since $g\lambda=0.2175$, we get $g=0.0274+0.02\times0.2175=0.03175$ s and $\lambda=6.85$ requests per second.

The fleet needs $\lceil45/(0.75\times6.85)\rceil=\lceil8.76\rceil=9$ replicas. Stopping after the time calculation would have given 8. Improving the decode kernels alone would not raise the number of sequences that fit. A smaller cache per token, a tighter output limit or a policy that reserves less would.

**Exercise 44.15 (coding).** Write a block allocator with a prefix cache. It should reuse full blocks, count references, evict the least recently used unused blocks, and keep adapters separate. State when a request must be refused.

*Solution.* The key of a block contains the previous key, so it identifies the whole prefix. This version uses the tokens themselves inside the key and cannot confuse two prefixes. A real engine uses a strong hash to keep the key short. The function returns `None` when there are not enough free or evictable blocks, and it checks this before changing anything.

```python
from collections import OrderedDict

class PrefixBlockPool:
    def __init__(self, blocks, size):
        self.size, self.free = size, list(range(blocks))
        self.refs, self.by_key, self.key_of = {}, {}, {}
        self.idle = OrderedDict()                  # cached, unused blocks; oldest first

    def keys(self, tokens, adapter):
        key, out = ("root", adapter), []
        for i in range(0, len(tokens) - len(tokens) % self.size, self.size):
            key = (key, tuple(tokens[i:i + self.size])); out.append(key)
        return out

    def admit(self, tokens, adapter=None):
        keys, hits = self.keys(tokens, adapter), []
        # Leave at least one token to process, because its logits are needed.
        for key in keys[:(len(tokens) - 1) // self.size]:
            if key not in self.by_key: break
            hits.append(self.by_key[key])
        need = -(-len(tokens) // self.size) - len(hits)
        evictable = len(self.idle) - sum(b in self.idle for b in hits)
        if need > len(self.free) + evictable: return None
        for b in hits:
            self.idle.pop(b, None); self.refs[b] = self.refs.get(b, 0) + 1
        table = list(hits)
        for j in range(len(hits), len(hits) + need):
            if self.free: b = self.free.pop()
            else:
                b, _ = self.idle.popitem(last=False)
                del self.by_key[self.key_of.pop(b)]
            self.refs[b] = 1; table.append(b)
            # A real engine publishes a block only after its prefill has finished.
            if j < len(keys) and keys[j] not in self.by_key:
                self.by_key[keys[j]] = b; self.key_of[b] = keys[j]
        return table, len(hits) * self.size

    def release(self, table):
        for b in reversed(table):                  # later blocks become evictable first
            self.refs[b] -= 1
            if self.refs[b] == 0:
                del self.refs[b]
                if b in self.key_of: self.idle[b] = None
                else: self.free.append(b)

pbp = PrefixBlockPool(blocks=6, size=4)
pbp_a, pbp_hit_a = pbp.admit(list(range(10)))                 # 3 blocks, nothing cached
pbp_b, pbp_hit_b = pbp.admit(list(range(6)) + [90, 91, 92])   # shares one full block
assert (pbp_hit_a, pbp_hit_b) == (0, 4) and pbp_a[0] == pbp_b[0] and pbp.refs[pbp_a[0]] == 2
assert pbp.admit(list(range(8)), adapter="x") is None         # one free block, two needed
pbp.release(pbp_a)
assert pbp.refs[pbp_b[0]] == 1                                # still used by the second request
pbp_c, pbp_hit_c = pbp.admit(list(range(8)), adapter="x")
assert pbp_hit_c == 0 and not set(pbp_c) & set(pbp_b)         # same tokens, different adapter
pbp.release(pbp_b); pbp.release(pbp_c)
assert not pbp.refs and len(pbp.free) + len(pbp.idle) == 6    # no block is lost
pbp_d, pbp_hit_d = pbp.admit(list(range(8)), adapter="x")
assert pbp_hit_d == 4                                         # whole prompt cached: last block runs again
print("prefix block pool: sharing, separation, refusal and release checked")
```

A request is refused when the blocks it needs exceed the free blocks plus the unused cached blocks that it is not going to reuse itself. The caller then leaves it in the queue. The class covers only prompts. A full engine also allocates blocks for generated tokens and copies a shared partial block before writing to it. Good follow-up tests cancel requests in random order and check after each step that every block is in exactly one place.

**Exercise 44.16 (coding).** Implement the LoRA term for a batch in which every request uses a different adapter. Check it against merged weights.

*Solution.* Store the adapters in two arrays and index them with the adapter number of each request. For batch size $b$, the selected $A$ has shape $b\times r\times d$ and the selected $B$ has shape $b\times d\times r$.

```python
import numpy as np

def multi_lora_forward(W, A, B, scale, x, adapter):
    """x: (batch, d_in); A: (adapters, r, d_in); B: (adapters, d_out, r)."""
    down = np.einsum("bri,bi->br", A[adapter], x)          # A x, one adapter per row
    up = np.einsum("bor,br->bo", B[adapter], down)         # B (A x)
    return x @ W.T + scale[adapter][:, None] * up

ml_rng = np.random.default_rng(44)
ml_W = ml_rng.normal(size=(6, 8)); ml_A = ml_rng.normal(size=(5, 2, 8)); ml_B = ml_rng.normal(size=(5, 6, 2))
ml_scale = np.array([0.5, 1.0, 2.0, 1.0, 0.0]); ml_x = ml_rng.normal(size=(7, 8))
ml_ids = np.array([3, 0, 0, 4, 2, 1, 3])
ml_out = multi_lora_forward(ml_W, ml_A, ml_B, ml_scale, ml_x, ml_ids)
ml_ref = np.stack([(ml_W + ml_scale[i] * ml_B[i] @ ml_A[i]) @ v for i, v in zip(ml_ids, ml_x)])
assert np.allclose(ml_out, ml_ref) and np.allclose(ml_out[3], ml_W @ ml_x[3])
print("mixed-adapter batch matches merged weights; largest error", f"{abs(ml_out - ml_ref).max():.1e}")
```

Adapter 4 has scale zero and stands for the plain base model, so base requests can share the batch too. This version copies the selected adapters, once per request. Grouping the rows that use the same adapter avoids repeated copies, which is one of the ideas in Punica. Adapters of different ranks can be padded with zeros to the largest rank, at the cost of wasted work.

**Exercise 44.17.** A 13B model (40 layers, width 5,120, 40 key-value heads of size 128, BF16) serves 500 adapters of rank 8. Each changes two $5120\times5120$ matrices per layer. Compare the memory with 500 merged copies. How many cached tokens take as much memory as one adapter? Which design would you choose if a single adapter had 60% of the traffic?

*Solution.* One adapter has $2\times5120\times8\times2\times40=6{,}553{,}600$ parameters, or 13.1 MB. All 500 take 6.55 GB, next to 26 GB of base weights. Merged copies would take 13 TB. One cached token needs $2\times40\times40\times128\times2=819{,}200$ bytes, so an adapter is worth 16 cached tokens.

For the popular adapter, merge it into its own replicas if its traffic can fill them, and serve the other 499 from a shared pool. If the whole service fits on one or two replicas, keep one shared pool, because splitting it would leave both parts less full. Compare the two at the same latency target, with a second replica of the popular model included for failures.

**Exercise 44.18.** A server decodes 40 sequences. An iteration takes $15+0.5n+0.04m$ ms with $n$ sequences and $m$ prompt tokens. Gaps must stay below 45 ms. What is the largest prefill chunk, and how long does a 4,000-token prompt take? Someone proposes a chunk of 2,000 because it doubles prefill throughput. What do you answer?

*Solution.* Decoding takes 35 ms and leaves 10 ms, so the chunk is at most $10/0.04=250$ tokens. The prompt needs 16 iterations of 45 ms, or 720 ms, compared with $4000\times0.04=160$ ms alone. With 2,000 tokens the iteration takes $35+80=115$ ms. Prefill then processes $2000/115=17.4$ tokens per millisecond instead of $250/45=5.6$, which is about three times faster and not two. But all 40 users see gaps of 115 ms, far beyond the target. A chunk of 2,000 could suit batch jobs. If interactive users need both a short TTFT and short gaps, consider separate prefill workers.

**Exercise 44.19.** Prompts of 4,000 tokens arrive at 30 per second. A token needs 327,680 bytes of cache. The link between the prefill and decode workers delivers 25 GB/s. Does disaggregation work?

*Solution.* One prompt's cache has 1.31 GB and takes 52 ms to send. That may look acceptable. At 30 per second, however, the traffic is $30\times1.31=39.3$ GB/s, more than the link can carry. The queue for the link would grow without limit. The link can sustain at most 19 such prompts per second, and fewer with bursts. Possible remedies are more links, 8-bit cache values, which halve the traffic to 19.7 GB/s, or not sending prefixes that the decode worker already has. Check the average load before the time for one request.

**Exercise 44.20.** "Which signal would you use to scale an LLM service up and down?"

*Solution.* GPU utilization is a poor signal. It usually reports whether some kernel was running, so it is close to 100% with one active sequence and with one hundred. Requests per second are also misleading, because one request can hold a hundred times more tokens than another.

Better signals describe the resource that runs out: tokens waiting for prefill, queue time, the share of the cache pool in use, and the number of active sequences compared with the tested limit. Use queue time to protect the latency target and the other signals to see it coming.

The start-up time decides how early to act. If a new replica needs five minutes to load its weights and warm up, a rise in queue time comes too late. Follow the daily pattern in advance and keep some spare replicas. When scaling down, stop sending new requests to a replica, let the running ones finish, and remember that its prefix cache disappears with it.

**Exercise 44.21.** Verifying a block costs the same as one ordinary target step, and one draft step costs 0.1 of that. Every reached draft token is accepted with probability 0.8. Which block length gives the largest speedup? Find a rule that says when one more draft token is worth it.

*Solution.* With $\gamma$ drafts, the expected number of tokens is $E(\gamma)=1+0.8+\cdots+0.8^\gamma$ and the cost is $1+0.1\gamma$. The speedup is $S(\gamma)=E(\gamma)/(1+0.1\gamma)$. For $\gamma=4,5,6,7$ it is 2.401, 2.460, 2.470 and 2.448, so six drafts are best.

One more draft adds $0.8^{\gamma+1}$ tokens and 0.1 of a step. It improves the ratio when the added tokens per added cost exceed the present ratio:

```math
\frac{0.8^{\gamma+1}}{0.1}>S(\gamma).
```

From 5 to 6 the left side is $0.262/0.1=2.62$, above 2.460. From 6 to 7 it is 2.10, below 2.470. The curve is flat around the best value, so the exact choice matters little here. On a busy server, verification costs more than one step and the best length is shorter. A real draft model is also more certain about some tokens than others. Stopping the draft when its own confidence is low can use this, provided that the decision to stop does not depend on the token that would then be discarded. If it does, the exactness argument no longer applies as written.

**Exercise 44.22.** "Design a service for 20,000 customers with their own adapters. Most send a few requests per day. The largest 50 send most of the traffic."

*Solution.* Begin with the requirements: latency targets, prompt lengths, whether customers accept a slower first request, and whether any need separate hardware. Assume the 7B example, where an adapter takes 33.6 MB. All adapters together take 671 GB. They fit on local disks or in shared storage, and the active ones in CPU memory.

Use one shared pool of base-model replicas. Route each request to a replica that already has the adapter, and its cached prefix if there is one, unless that replica is too busy. Put the 50 large customers on several replicas each. For the others, load the adapter from disk on first use and accept a slower first token. At 2 GB/s, reading 33.6 MB takes about 17 ms, so the wait in the queue is likely to matter more.

Limit how much one customer can use, counted in tokens, so that a large customer cannot fill all adapter places or the whole cache. Prefix-cache keys contain the customer, the adapter version and the base version. Every upload is checked for shape, rank and base version and goes through quality and safety tests before it receives traffic.

Measure TTFT separately for requests that found their adapter on the GPU, in CPU memory and on disk. Watch the number of different adapters per batch, the time spent waiting for an adapter place and the hit rate of the prefix cache. The hardest event is a new base version, because every adapter must be retrained and tested. Run the old and the new base side by side and move customers in groups. This needs extra GPUs for a while, so include it in the plan.

This block checks the small examples of the chapter and of these exercises.

```python
import math
import numpy as np

def check_serving_examples():
    close = lambda a, b, tol=6e-4: np.allclose(a, b, atol=tol, rtol=0)
    def static(n, slots): return sum(max(n[i:i + slots]) for i in range(0, len(n), slots))
    def continuous(n, slots):
        free, ends = [0] * slots, []
        for k in n:
            i = free.index(min(free)); free[i] += k; ends.append(free[i])
        return max(free), ends
    assert static([2, 6, 3, 3], 2) == 9 and continuous([2, 6, 3, 3], 2) == (8, [2, 6, 5, 8]) and close(14 / 18, .778)
    assert static([1, 5, 2, 4], 2) == 9 and continuous([1, 5, 2, 4], 2)[0] == 7 and close([12 / 18, 12 / 14], [.667, .857])
    # Paging, cache sizes and chunks.
    c70, c7 = 2 * 80 * 8 * 128 * 2, 2 * 32 * 32 * 128 * 2
    assert c70 == 327680 and c7 == 524288 and 4096 * c70 == 1.25 * 2**30 and math.ceil(300 / 16) * 16 * c70 == 95 * 2**20
    assert 32768 * c7 == 16 * 2**30 and close([(50 - 36) / .05, 2800 / 280 * 50, 2800 * .05], [280, 500, 140])
    # Adapters.
    W, x = np.array([[1, 2], [0, 1]]), np.array([1, 2])
    a1, a2 = np.outer([0, 1], [1, 0]), np.outer([2, 0], [0, 1])
    assert (W @ x).tolist() == [5, 2] and ((W + a1) @ x).tolist() == [5, 3] and ((W + a2) @ x).tolist() == [9, 2]
    lora = 2 * 4096 * 16 * 4 * 32 * 2
    assert lora == 33554432 and lora / c7 == 64 and close(14 + 1000 * lora / 1e9, 47.6, .05)
    assert close([32 * lora / 1e9, 32 * lora / 14e9, 32 / 4096, lora / 25e9 * 1e3, lora / 2e9 * 1e3], [1.07, .077, .008, 1.34, 16.8], .03)
    assert close([100 * 2000 * c7 / 1e9, 2000 * c7 / 1e9, 20000 * lora / 1e9], [104.9, 1.05, 671.1], .05)
    l13, c13 = 2 * 5120 * 8 * 2 * 40, 2 * 40 * 40 * 128 * 2
    assert l13 == 6553600 and 2 * l13 / c13 == 16 and close([2 * l13 / 1e6, 1000 * l13 / 1e9], [13.1, 6.55], .01)
    # Capacity: decode and prefill share one replica.
    assert int((640 - 140 - 64) * 1e9 // (3000 * c70)) == 443 and close((30 - 12) / .15, 120)
    n = (30 - 12) / (.15 + 30 * .05 / 15)
    assert close([n, n / 15, 12 + .15 * n, (12 + .15 * n) / (1 - .05 * n / 15)], [72, 4.8, 22.8, 30])
    assert math.ceil(60 / (.8 * 4.8)) == 16 and close([r / (1 - r) for r in (.5, .8, .9, .95)], [1, 4, 9, 19])
    assert close([100 * 1000 * c70 / 1e9, 100 * 100000 * c70 / 1e12], [32.8, 3.28], .05)
    n = 30 / (.2 + 40 / 800); assert close([n, n / 16], [120, 7.5])
    n = int(40e9 // c70) // 1400; g = (10 + .2 * n) / 1e3 + .02 * n / 400
    assert int(40e9 // c70) == 122070 and n == 87 and close([g, n / 400 / g], [.03175, 6.85], .001)
    assert close(45 / (.75 * n / 400 / g), 8.76, .01)
    # Roofline with quantized weights or cache.
    cache = 64 * 8192 * c70 / 1e9
    assert close([140 / 26.8, 35 / 26.8, (140 + cache) / 26.8, (35 + cache) / 26.8, (140 + cache / 2) / 26.8], [5.22, 1.31, 11.63, 7.72, 8.43], .006)
    # Queues, LRU, drafts and eviction.
    second = .9 * .5**2 + .1 * 5.5**2; assert close([.9 * .5 + .1 * 5.5, second, second / 2], [1, 3.25, 1.625])
    q = np.array([.7, .2, .1]); T = 1.4009
    assert close([(1 - np.exp(-q * T)).sum(), (q * q).sum()], [1, .54]) and close((q * (1 - np.exp(-q * T))).sum(), .5, .001)
    p, d = np.array([.3, .4, .3]), np.array([.6, .4, 0]); r = np.maximum(p - d, 0)
    assert close(r.sum(), .3) and close(np.minimum(r / r.sum(), d).sum(), 0)
    ridge = 8 * .6 * 989e12 / (8 * 3.35e12); E = sum(.8**i for i in range(5))
    assert close(ridge, 177.1, .1) and close([E / 1.2, 320 / ridge, E / (320 / ridge + .2)], [2.80, 1.81, 1.67], .006)
    assert close([.6 + .6 + 1, 1.2 / .9, 2.2 - 1.2 / .9], [2.2, 1.333, .867])
    # Exercises.
    assert close(np.minimum([.5, .3, .2], [.7, .2, .1]).sum(), .8) and close(sum(.8**i for i in range(4)), 2.952)
    assert close([10 / .04, 4000 / 250 * 45, 2000 / 115, 250 / 45], [250, 720, 17.4, 5.6], .05)
    size = 4000 * c70 / 1e9; assert close([size, size / 25 * 1e3, 30 * size, 25 / size], [1.31, 52.4, 39.3, 19.07], .05)
    S = [sum(.8**i for i in range(k + 1)) / (1 + .1 * k) for k in range(12)]
    assert close(S[4:8], [2.401, 2.460, 2.470, 2.448]) and int(np.argmax(S)) == 6 and close([.8**6 / .1, .8**7 / .1], [2.62, 2.10], .005)
    print("serving examples: all numbers agree")

check_serving_examples()
```

## Fundamentals and follow-up

### Serving and cache growth

**Fundamentals.** A request has 10 cached tokens using 4 KiB per token. How much KV cache does it consume before allocation overhead?

**Follow-up.** Two requests start with 50 and 100 stored tokens. Both generate 20 new tokens. With 4 KiB per token and page allocation in blocks of 16 tokens, compute the final allocated cache.

### Worked solutions

**Fundamentals.** It requires $10\cdot4=40$ KiB. KV means the key and value tensors retained for later attention steps.

**Follow-up.** Their final token counts are 70 and 120. Rounding each up to a multiple of 16 gives 80 and 128 slots. The total allocation is $(80+128)\cdot4=832$ KiB. Logical usage is $190\cdot4=760$ KiB. The difference is unused space in the last page of each request.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

Kwon et al., "Efficient memory management for LLM serving with PagedAttention" (SOSP 2023). Yu et al., "Orca" (OSDI 2022), for iteration-level scheduling. Leviathan, Kalman, and Matias, "Fast inference from Transformers via speculative decoding" (ICML 2023), and Chen et al., "Accelerating LLM decoding with speculative sampling" (2023). Cai et al., "Medusa" (2024), and Li et al., "EAGLE" (2024). Agrawal et al., "Sarathi-Serve" (OSDI 2024), for chunked prefill. Chen et al., "Punica" (MLSys 2024), and Sheng et al., "S-LoRA" (MLSys 2024), for serving many adapters. Zhong et al., "DistServe" (OSDI 2024), and Patel et al., "Splitwise" (ISCA 2024), for disaggregation. Zheng et al., "SGLang" (2024), for RadixAttention. Pope et al., "Efficiently scaling Transformer inference" (MLSys 2023), for the partitioning analysis. Dao et al., "Flash-Decoding" (2023). Chapters 18 (KV-efficient attention), 39 (kernels), and 45 (quantization) give the components.

For the theory sections: Harchol-Balter, *Performance Modeling and Design of Computer Systems* (2013), for Pollaczek–Khinchine, Erlang C and SRPT; Dai et al., "Throughput-optimal scheduling algorithms for LLM inference and AI agents" ([arXiv:2504.07347](https://arxiv.org/abs/2504.07347)); Jaillet et al. ([2502.07115](https://arxiv.org/abs/2502.07115)); Ao et al. ([2504.11320](https://arxiv.org/abs/2504.11320)); Li et al. ([2611.04807](https://arxiv.org/abs/2611.04807)); Sheng et al., "Fairness in serving large language models" ([2401.00588](https://arxiv.org/abs/2401.00588)); Che, Tung and Wang (*IEEE JSAC*, 2002) for the LRU approximation; Srivatsa et al., "Preble" ([2407.00023](https://arxiv.org/abs/2407.00023)); Qin et al., "Mooncake" ([2407.00079](https://arxiv.org/abs/2407.00079)); Agrawal et al., "Sarathi-Serve" ([2403.02310](https://arxiv.org/abs/2403.02310)); DeepSeek-AI, "DeepSeek-V3" ([2412.19437](https://arxiv.org/abs/2412.19437)), Section 3.4; Miao et al., "SpecInfer" ([2305.09781](https://arxiv.org/abs/2305.09781)); Sun et al., "SpecTr" ([2310.15141](https://arxiv.org/abs/2310.15141)) and "Block verification" ([2403.10444](https://arxiv.org/abs/2403.10444)); Hu et al. ([2502.18779](https://arxiv.org/abs/2502.18779)); Li et al., EAGLE-2 and EAGLE-3 ([2406.16858](https://arxiv.org/abs/2406.16858), [2503.01840](https://arxiv.org/abs/2503.01840)); Sharma ([2606.30265](https://arxiv.org/abs/2606.30265)); Liu et al., "KIVI" ([2402.02750](https://arxiv.org/abs/2402.02750)); Hooper et al., "KVQuant" ([2401.18079](https://arxiv.org/abs/2401.18079)); Xiao et al., attention sinks ([2309.17453](https://arxiv.org/abs/2309.17453)); Zhang et al., "H2O" ([2306.14048](https://arxiv.org/abs/2306.14048)); Ye et al., "FlashInfer" ([2501.01005](https://arxiv.org/abs/2501.01005)); Zhu et al., "NanoFlow" ([2408.12757](https://arxiv.org/abs/2408.12757)); Sun et al., "Llumnix" ([2406.03243](https://arxiv.org/abs/2406.03243)); Prabhu et al., "vAttention" ([2405.04437](https://arxiv.org/abs/2405.04437)).

The mechanisms and exact sampling argument are documented in [PagedAttention](https://arxiv.org/abs/2309.06180), [DistServe](https://arxiv.org/abs/2401.09670), and [speculative decoding](https://arxiv.org/abs/2211.17192). For the M/G/1 second-moment argument see [MIT Urban Operations Research, Section 4.7](https://web.mit.edu/urban_or_book/www/book/chapter4/4.7.html).
