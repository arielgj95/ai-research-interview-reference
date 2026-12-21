# Perceiver, memory, and efficient attention variants

Suppose you represent a $224$-by-$`224`$ image with one input vector per pixel. There are 50,176 input vectors. If each compares itself with every other one, a single attention head computes about 2.5 billion scores. Now suppose you first ask 512 learned queries to read the image. Each query can still look at every pixel, but the result has only 512 rows. The question is whether those rows preserve the details needed for the task.

Computing fewer scores is only one possible saving. Some methods change which inputs can interact. Some approximate the score calculation. Others compute the same output while storing fewer intermediate values. The trade-off depends on which of those changes the task can tolerate.

## The Perceiver

### Cross-attention as a learned compressor

The Perceiver (Jaegle et al., 2021) maps a large input array $X\in\mathbb{R}^{N\times C}$ (pixels, audio samples, points, or a mix of modalities, each with positional features) to a small latent array $Z\in\mathbb{R}^{M\times D}$ with $M\ll N$, typically a few hundred to a thousand, using cross-attention in which the latents provide the queries and the inputs provide keys and values:

```math
Z\leftarrow Z+\mathrm{CrossAttn}\big(Q=ZW_Q,\ K=XW_K,\ V=XW_V\big).
```

The cost is $O(MN)$ in the number of attention scores instead of $O(N^2)$ at fixed head size. The initial latents are learned vectors shared across inputs. After cross-attention their values depend on the input. Think of one vector as a slot that learns which input features to collect. A deep stack of ordinary self-attention blocks then processes the latents at cost $O(M^2)$ per layer, independent of $N$. The original Perceiver interleaves further cross-attention layers that re-read the input ("iterative attention"), optionally sharing weights across repeats like a recurrent network unrolled over depth.

**Complexity example.** For an image with $N=50{,}176$ pixels, $M=512$ latents, and $L=24$ latent layers, full self-attention over pixels would need $N^2\approx2.5\times10^9$ scores per layer. The Perceiver needs $MN\approx2.6\times10^7$ for one cross-attention and $M^2\approx2.6\times10^5$ per latent layer, about $3.2\times10^7$ in total, two orders of magnitude fewer than a single full attention layer over pixels.

### Positional and modality information

The Perceiver makes almost no assumption about input structure: the input is treated as an unordered array, and all spatial or temporal structure must be supplied through positional features concatenated to each input element. The original model used Fourier features of the coordinates, $[\sin(\pi f_kx),\cos(\pi f_kx)]$ for a set of frequencies up to the Nyquist frequency of the input grid, together with the raw coordinate. Multimodal inputs are concatenated into one array, each element carrying a learned modality embedding. The same architecture then handles images, audio, video, and point clouds with little change, at the cost of weaker inductive biases than convolutions on grids: on ImageNet without 2D structure built in, it needs more data or augmentation to match CNNs.

### Perceiver IO: outputs through queries

Perceiver IO (Jaegle et al., 2022) adds a decoder: output queries $O\in\mathbb{R}^{K\times D}$ cross-attend to the final latents, producing $K$ outputs at cost $O(KM)$. Each output query encodes what is being asked: a pixel coordinate for dense prediction such as optical flow, a token position for language modelling, or a task embedding for classification. The output queries act as a functional interface, so the same latent representation can be decoded at arbitrary locations and sizes. This decoupling of input size, latent size, and output size is the Perceiver's main idea.

### Measure what the latent bottleneck loses

For 256 slots of width 1,024, the latent state contains $256\cdot1{,}024=262{,}144$ numbers per input. Doubling the slot count to 512 doubles those numbers. For the same input length, the input-to-latent score matrix also doubles in size. The latent-to-latent score matrix grows by a factor of four because each of the 512 slots now compares itself with 512 slots.

How would you tell whether 256 slots are holding back quality? Train otherwise matched models with 128, 256 and 512 slots. Evaluate all three on the same broad classification task and on a task that asks for a detail at an arbitrary input location. Also compare peak memory and step time. In the first sweep keep width, depth and training examples fixed, and account for the added learned slot parameters. If compute might explain the gain, run a second comparison at matched training compute. If classification saturates at 128 while detail retrieval still improves at 512, the two tasks need different amounts of retained detail. Neither result establishes whether the latent state can reconstruct every input. In a video system, 20 frames with 1,024 visual tokens per frame give 20,480 input tokens. A resampler that emits 512 tokens cuts the number passed to the language model by a factor of 40. The resampler still reads the original inputs. Measure whether the compressed sequence preserves brief events, such as a label visible in only one frame, alongside the reduction in downstream attention and cache use. [Jaegle et al., Perceiver](https://proceedings.mlr.press/v139/jaegle21a.html)

### Relation to other architectures

Cross-attention from a small set of learned queries appears widely. Set Transformer's induced set attention (below) uses inducing points the same way. DETR's object queries cross-attend to image features to produce detections (Chapter 50). Flamingo's Perceiver resampler compresses a variable number of image features into a fixed number of visual tokens for a language model, and the Q-Former in BLIP-2 does likewise (Chapter 26). An encoder-decoder Transformer's decoder cross-attends to the encoder, but its queries are the target sequence rather than learned latents. Global pooling is the extreme case of one latent with fixed uniform attention. The Perceiver's limitation is the bottleneck itself: everything the model knows about the input must pass through $M$ latent vectors, so tasks needing fine-grained detail from many locations at once can suffer, and the latent array must be large enough for the task.

## Attention over sets with inducing points

Set Transformer (Lee et al., 2019) builds permutation-equivariant and invariant models from attention. Its self-attention block over a set of $n$ elements costs $O(n^2)$. The induced set attention block introduces $m$ learned inducing points $I$:

```math
H=\mathrm{MAB}(I,X),\qquad\mathrm{ISAB}(X)=\mathrm{MAB}(X,H),
```

where $\mathrm{MAB}(A,B)$ is a multi-head attention block with queries from $A$ and keys and values from $B$. The inducing points first summarize the set, and then each element attends to the summary, at cost $O(nm)$. Pooling by multi-head attention, $\mathrm{MAB}(S,X)$ with learned seed vectors $S$, produces a permutation-invariant set representation that can capture interactions among elements, which Deep Sets' sum pooling (Chapter 13) cannot do directly.

## Approximate attention

Many methods approximate softmax attention with lower cost. They differ in what they assume about the attention matrix.

**Low rank (Linformer).** Wang et al. (2020) observed that attention matrices of trained models are approximately low rank and projected keys and values along the sequence dimension with learned matrices $E,F\in\mathbb{R}^{k\times N}$: $\mathrm{softmax}(Q(EK)^\top/\sqrt d)(FV)$, costing $O(Nk)$. The projection mixes positions, which breaks causality, so it does not apply directly to autoregressive models, and the projection matrices tie the model to a fixed maximum length.

**Kernel feature maps.** For one query $q$, ordinary softmax attention uses weights proportional to $\exp(q^\top k_j)$, where $k_j$ is the key at input position $j$. For clarity we have absorbed the usual score scale into the vectors. A kernel approximation replaces $\exp(q^\top k_j)$ by a dot product of shorter feature vectors $\phi(q)^\top\phi(k_j)$. Use strictly positive features. With at least one key, the approximate weights then have a positive sum in exact arithmetic. Then the output is

```math
\frac{\sum_j [\phi(q)^\top\phi(k_j)]v_j^\top}{\sum_j\phi(q)^\top\phi(k_j)}
=\frac{\phi(q)^\top\bigl(\sum_j\phi(k_j)v_j^\top\bigr)}
{\phi(q)^\top\bigl(\sum_j\phi(k_j)\bigr)},
```

where each value $v_j$ is a column and the displayed output is its weighted combination written as a row. The two sums in parentheses depend only on keys and values. Compute them once and reuse them for all queries. The denominator is still needed. Without it, multiplying every approximate weight by two would also double the output.

For a concrete feature, draw $\omega\sim\mathcal N(0,I_d)$, where $I_d$ is the identity matrix and $d$ is the query and key dimension and let $f_\omega(x)=\exp(\omega^\top x-\lVert x\rVert_2^2/2)$. The product $f_\omega(q)f_\omega(k)$ has expectation $\exp(q^\top k)$. Indeed, $\omega^\top(q+k)$ is normal with mean zero and variance $\lVert q+k\rVert_2^2$. The expectation of its exponential is $\exp(\lVert q+k\rVert_2^2/2)$, as follows by completing the square in the Gaussian density. The fixed factors subtract $\lVert q\rVert_2^2/2+\lVert k\rVert_2^2/2$ from the exponent, leaving $q^\top k$. With $r$ independent draws, take the $r$ features to be $f_{\omega_i}(x)/\sqrt r$. Their dot product averages $r$ estimates of the kernel. This is the basic positive-feature idea in Performer (Choromanski et al., 2021). The kernel estimate is unbiased, but the attention output is a ratio of random sums and is generally biased. If a few keys dominate the true weights, errors in estimating their contributions can have a large effect.

**Hashing (Reformer).** Kitaev et al. (2020) used locality-sensitive hashing to group queries and keys with high dot products into buckets and attend only within buckets, approximating the largest attention weights at cost $O(N\log N)$. Hashing adds randomness and overhead; reversible layers in the same paper reduced activation memory.

**Sparse patterns.** Fixed patterns restrict which pairs interact: local windows, strided or dilated patterns (Sparse Transformer; Child et al., 2019), global tokens (Longformer), and random links (BigBird); Chapter 17 discusses them. They are exact within the pattern and rely on depth to propagate information across it.

**Exact but IO-aware.** FlashAttention (Chapter 39) computes exact attention without materializing the $N\times N$ matrix, reducing memory from quadratic to linear and making exact attention fast enough that most approximate methods lost their wall-clock advantage at the sequence lengths where they mattered. This is a lesson in measuring: an asymptotically cheaper operation with irregular memory access can be slower than an optimized quadratic one for practical sizes. "Efficient attention" is therefore not one family, and an interview answer should separate approximations that change the model (low rank, kernels, hashing, sparsity), architectural changes that reduce cache size (GQA, MQA, latent attention, sliding windows), and implementations that compute the same function faster (FlashAttention).

## Memory-augmented and retrieval-augmented models

A Transformer's working memory is its context window. Several designs add longer-term memory.

**Recurrent memory.** Transformer-XL caches the previous segment's hidden states (Chapter 17); the Compressive Transformer compresses older memories into a smaller set instead of discarding them; Recurrent Memory Transformers pass a few memory tokens from segment to segment, trained by backpropagation through segments.

**Non-differentiable external memory.** Memorizing Transformers (Wu et al., 2022) store past keys and values in an external memory and retrieve the top-$`k`$ by approximate nearest-neighbour search, combining the retrieved attention with local attention through a learned gate; the memory can hold hundreds of thousands of tokens because it is not part of the gradient computation. The kNN-LM (Khandelwal et al., 2020) interpolates a language model's next-token distribution with a distribution formed from nearest neighbours of the current context in a datastore of (context embedding, next token) pairs, improving perplexity, especially on rare patterns and domain adaptation, without retraining.

**Retrieval of text.** RETRO (Borgeaud et al., 2022) retrieves text chunks from a database of trillions of tokens by embedding similarity and lets the model cross-attend to them, matching larger models' perplexity with a smaller network. Retrieval-augmented generation for question answering, which retrieves documents and places them in the prompt, is developed in Chapter 34. Retrieval separates knowledge from parameters: the database can be updated without retraining, and retrieved sources can be cited, but the model must learn to use retrieved content and to ignore irrelevant or misleading retrievals.

**Neural Turing machines and differentiable memory.** Earlier work (Graves et al., 2014; 2016) gave recurrent controllers differentiable read and write heads over an external memory matrix, learning algorithms such as copying and sorting. Content-based addressing in these models is essentially attention; their training was difficult, and attention-based models subsumed most of their uses.

## Reducing the number of tokens

Instead of making attention cheaper per token, process fewer tokens. In vision Transformers, many patch tokens are redundant (background, uniform regions). Token pruning drops tokens with low importance scores, such as low attention from the class token, at intermediate layers (DynamicViT, EViT); token merging (ToMe; Bolya et al., 2023) merges similar tokens by bipartite matching on key similarity, reducing the count gradually without training and with modest accuracy loss. Pooling stages in hierarchical vision Transformers (Swin, PVT) reduce resolution like CNNs do. In language models, mixture-of-depths routes only some tokens through each block (Chapter 20), and compressing long prompts into fewer "gist" or memory tokens reduces the KV cache. Dynamic token reduction complicates batching, since different inputs keep different numbers of tokens, which affects real speedups on hardware.

## Mechanisms in depth: what each efficient variant gives up

Every method in this chapter buys lower cost by restricting something: the rank of an interaction, the sharpness of attention that can be represented, the number of facts a state can hold, or the set of pairs that interact. Interviews reward candidates who can state the restriction precisely and give the example where it bites. This section derives those restrictions.

### The latent bottleneck has a rank

Consider one attention head in a Perceiver IO decoder. Let $K$ be the number of output queries, $M$ the number of latent rows, and $d_v$ the width of one projected value. Let $P\in\mathbb R^{K\times M}$ contain the weights that each query assigns to the $M$ latents. Its output matrix is $PV$, with $V\in\mathbb R^{M\times d_v}$. Each output column is a linear combination of the $M$ columns of $P$, so the head’s output rank is at most $\min(K,M,d_v)$. For a given image, this bounds the number of independent output patterns the head expresses across query positions. Different heads can use different weight matrices, so concatenating their outputs can exceed rank $M$. A query residual or the later nonlinear decoder can also change the rank.

The dimension $M\times D$ describes the latent array’s scalar storage, with $D$ the width of each latent row. Rank alone does not tell you how many details are recoverable from that array. To test a bottleneck on segmentation, vary $M$ while measuring performance specifically on small or nearby objects, where losing one detail may barely shift the aggregate score.

The encoder side has an analogous limit. One cross-attention layer gives each latent a single convex combination of input values. If two distant small objects must both be represented and $M$ is small, they compete for latent slots, and iterative re-reading of the input is the mechanism that lets latents change what they extract based on what they already hold. This is the same capacity question as in slot attention and DETR's object queries: the number of queries is an upper bound on the number of separately represented things.

### Positive random features: unbiased, but with exponentially large variance for sharp attention

Performer approximates $\exp(x^\top y)$ by $\phi_\omega(x)\phi_\omega(y)$ with $\phi_\omega(x)=\exp(\omega^\top x-\Vert x\Vert^2/2)$ and $\omega\sim\mathcal N(0,I)$. Unbiasedness follows from the Gaussian moment-generating function $\mathbb E[e^{\omega^\top u}]=e^{\Vert u\Vert^2/2}$:

```math
\mathbb E\big[\phi_\omega(x)\phi_\omega(y)\big]=e^{-(\Vert x\Vert^2+\Vert y\Vert^2)/2}\thinspace e^{\Vert x+y\Vert^2/2}=e^{x^\top y}.
```

The same identity applied to $2(x+y)$ gives the second moment $e^{2\Vert x+y\Vert^2-\Vert x\Vert^2-\Vert y\Vert^2}$, so the relative variance of one feature is

```math
\frac{\mathrm{Var}[\phi_\omega(x)\phi_\omega(y)]}{e^{2x^\top y}}=e^{\Vert x+y\Vert^2}-1,
```

divided by $r$ when $r$ independent features are averaged. For aligned query and key vectors of norm 2 (after the $d^{-1/4}$ scaling applied to each), $\Vert x+y\Vert^2=16$ and the relative variance per feature is about $9\times10^6$; even ten thousand features leave a relative standard deviation near 30. The variance depends on $\Vert x+y\Vert_2$ as well as on the dot product. For example, orthogonal vectors $x$ and $y$ of norm 2 have dot product zero, so the exact kernel is one. But $\Vert x+y\Vert_2^2=8$, and the relative variance of one sampled product is $e^8-1\approx 2980$. With 100 independent draws the relative standard deviation is still about $\sqrt{2980/100}=5.46$. The attention ratios may behave differently because all keys share the same random features, and numerator and denominator errors can be correlated. The calculation concerns this estimator with independent Gaussian draws. A test of an optimized feature scheme should measure the actual normalized output, especially when one or a few keys receive most of the weight.

### How key overlap affects associative memory

Causal linear attention keeps a state $S_t=S_{t-1}+\phi(k_t)v_t^\top$ and reads $o_t=\phi(q_t)^\top S_t$ (with a separate normalizer). Without the feature map, this is the classical outer-product associative memory: storing pairs $(k_j,v_j)$ by summing $k_jv_j^\top$ and retrieving with $q=k_i$ gives

```math
k_i^\top S=\sum_j(k_i^\top k_j)v_j^\top=\Vert k_i\Vert^2v_i^\top+\sum_{j\ne i}(k_i^\top k_j)v_j^\top.
```

If the keys are orthonormal, retrieval is exact. A $d$-dimensional key space holds at most $d$ orthonormal keys. With more keys, some dot products are nonzero, although their effects may cancel for particular values. To estimate the typical interference, let $N$ keys be independent uniform unit vectors and condition on the queried key $k_i$ and on fixed values unrelated to the sampled keys. Each coefficient $k_i^\top k_j$ for $j\ne i$ is centered by symmetry and has variance $1/d$, since the $d$ squared coordinates of a uniform unit vector have equal expectations summing to one. The cross terms vanish by independence, leaving a mean squared interference of $d^{-1}\sum_{j\ne i}\Vert v_j\Vert_2^2$. If all values have unit norm, the root-mean-square interference is $\sqrt{(N-1)/d}$. A full KV cache retains individual records, while this associative memory mixes all writes into one matrix.

**Practice.** Store two scalar values $v_1=2$ and $v_2=-1$ with unit keys whose dot product is $1/2$. Query using the first key. What does the unnormalized memory return?

**Solution.** The first write contributes $1\cdot2$ and the second contributes $(1/2)(-1)$. The result is $1.5$. A delta-rule write changes the matrix by a key times the error in its current retrieval, which can correct repeated writes. The result also depends on the write step and key norm. With unit keys and a unit step, the newly written key retrieves its new value immediately.

### A low-rank score matrix can produce a full-rank attention matrix

Linformer's motivation was that trained attention matrices are approximately low rank. The pre-softmax score matrix $QK^\top$ has rank at most $d$, but the softmax applies an elementwise exponential, which can raise rank dramatically. With scalar queries and keys ($d=1$), scores $s_{ij}=q_ik_j$ form a rank-one matrix, while $\exp(q_ik_j)$ with distinct $q_i$ and $k_j$ is a generalized Vandermonde matrix and is generically of full rank. The executable check shows a rank-one score matrix of size $8\times8$ whose softmax has rank 8. Low rank of the *attention* matrix is therefore an empirical property of particular trained models and layers, not a consequence of the head dimension. When it holds approximately, projecting keys and values along the sequence works; when attention must be sharp at many different positions, it does not.

### Why angular hashing finds large dot products

Reformer buckets vectors by the signs of random projections. For one random hyperplane through the origin, two vectors at angle $\theta$ fall on the same side with probability

```math
P(\text{same sign})=1-\frac{\theta}{\pi},
```

because the hyperplane separates them exactly when its normal falls in a wedge of angle $\theta$ out of $\pi$. With $b$ independent hyperplanes, the probability that all signs agree is $(1-\theta/\pi)^b$. Vectors with large cosine similarity collide often and dissimilar ones rarely, so attention within buckets tends to capture the largest weights. Three practical issues follow. Similar vectors can still be split by a hyperplane, which multi-round hashing mitigates by repeating with fresh projections. Reformer ties queries and keys ($Q=K$) so that a query lands in the same bucket as similar keys, which restricts the model. And the method attends only to keys of high cosine similarity, which approximates softmax well only when key norms are comparable.

### Token merging needs proportional attention to stay faithful

When ToMe merges $s$ similar tokens into one by averaging, later attention would treat the merged token as a single key, reducing its influence relative to keeping the $s$ originals. Proportional attention adds $\log s$ to the merged token's attention logit. If the $s$ originals had identical keys and values, this reproduces the original attention exactly: the merged token's weight is $\frac{se^{q^\top k}}{se^{q^\top k}+Z}$, the combined weight of the $s$ copies (the duplication formula of Chapter 16). For merely similar tokens the equivalence is approximate, with error controlled by how much the merged keys and values differ. The check below verifies the exact case. The same bookkeeping applies to any method that pools tokens: a pooled token stands for a mass of originals, and ignoring that mass changes the attention distribution even when the pooled representation is accurate.

### A worked design question: one-million-token inputs

An interviewer asks for an architecture to classify genomic sequences of one million bases, where the label depends on a few motifs whose relative positions matter over long ranges. Exact attention over one million tokens costs about $10^{12}$ score entries per layer per head, which is infeasible for training at scale even with IO-aware kernels.

A Perceiver-style encoder with a few hundred latents reduces the cost to $O(MN)$ per cross-attention, but its latent bottleneck may blur the relative positions of distant motifs unless positional features are rich and the latent count is large enough. A hierarchical approach, convolution or local attention to downsample by a large factor followed by global attention over the shorter sequence, preserves local motif detection and gives global interactions over compressed positions. A state-space or gated linear recurrence handles the full length with linear cost and constant inference memory, but its fixed-size state limits how many distinct facts it can retain precisely, by the capacity argument above. Kernelized attention is a poor choice if the decision depends on sharp matches between specific motifs, by the variance argument.

A defensible answer chooses a hierarchical or SSM-based model, and proposes experiments that could falsify the choice: a synthetic task with planted motif pairs at controlled distances, measuring accuracy as a function of distance and number of distractor motifs, compared across the candidate architectures at matched compute. That experiment measures the restriction each method imposes, instead of relying on asymptotic complexity alone.

### Executable efficient-attention checks

```python
# Efficient-attention derivation checks: random features, associative memory, rank, LSH, merging.
def efficient_attention_checks():
    import numpy as np
    rng = np.random.default_rng(0)
    x, y = np.array([.3, -.2, .1]), np.array([.1, .4, -.3])
    w = rng.normal(size=(2_000_000, 3))
    feat = np.exp(w @ x - x @ x / 2) * np.exp(w @ y - y @ y / 2)
    assert abs(feat.mean() / np.exp(x @ y) - 1) < 3e-3
    rel_var = np.exp((x + y) @ (x + y)) - 1
    assert abs(feat.var() / np.exp(2 * x @ y) / rel_var - 1) < .05
    assert np.exp(16) - 1 > 8e6                                   # aligned norm-2 vectors
    d = 16
    K = np.linalg.qr(rng.normal(size=(d, d)))[0]; V = rng.normal(size=(d, 4))
    S = K @ V                                                     # sum_j k_j v_j^T, keys are columns of K
    assert np.allclose(K[:, 3] @ S, V[3])
    def interference(n):
        keys = rng.normal(size=(n, d)); keys /= np.linalg.norm(keys, axis=1, keepdims=True)
        vals = rng.normal(size=(n, 4)); S = keys.T @ vals
        return np.mean(np.linalg.norm(keys @ S - vals, axis=1) / np.linalg.norm(vals, axis=1))
    assert interference(256) > 2 * interference(16)
    q, k = np.linspace(-1, 1, 8), np.linspace(-.9, 1.1, 8)
    scores = np.outer(q, k)
    P = np.exp(scores); P /= P.sum(1, keepdims=True)
    assert np.linalg.matrix_rank(scores) == 1 and np.linalg.matrix_rank(P, tol=1e-12) == 8
    a, b = np.array([1., 0.]), np.array([np.cos(1.), np.sin(1.)])
    normals = rng.normal(size=(1_000_000, 2))
    same = np.mean(np.sign(normals @ a) == np.sign(normals @ b))
    assert abs(same - (1 - 1 / np.pi)) < 2e-3
    qv, keys = rng.normal(size=4), rng.normal(size=(3, 4)); s = 5
    full = np.r_[np.repeat(keys[:1], s, 0), keys[1:]] @ qv
    w_full = np.exp(full) / np.exp(full).sum()
    merged = keys @ qv; merged[0] += np.log(s)
    w_merged = np.exp(merged) / np.exp(merged).sum()
    assert np.isclose(w_full[:s].sum(), w_merged[0])
    print('Efficient attention: feature mean ratio', feat.mean() / np.exp(x @ y),
          'softmax rank from rank-one scores', np.linalg.matrix_rank(P, tol=1e-12),
          'LSH collision', same)
efficient_attention_checks()
```

The two Monte Carlo checks use fixed seeds and sample sizes large enough that the stated tolerances are several standard errors wide; the other checks are exact.

## Lower bounds: when sub-quadratic attention is impossible

The approximations above trade accuracy for speed in different ways, and each fails on sharp attention. That pattern has a theorem behind it. Alman and Song (2023) studied the problem of computing $\mathrm{Att}(Q,K,V)=\mathrm{diag}(A\mathbf 1)^{-1}AV$ with $A=\exp(QK^\top/d)$ entrywise, for $n$ tokens, head dimension $d=O(\log n)$ and all entries of $Q$, $K$ and $V$ bounded in magnitude by $B$, up to an additive error of $1/\mathrm{poly}(n)$. They found a sharp transition at $B=\Theta(\sqrt{\log n})$. If $B=o(\sqrt{\log n})$, there is an algorithm running in time $n^{1+o(1)}$, nearly linear. If $B=\Theta(\sqrt{\log n})$, no algorithm runs in truly sub-quadratic time $n^{2-\Omega(1)}$, assuming the Strong Exponential Time Hypothesis (SETH), the standard conjecture of fine-grained complexity that satisfiability of CNF formulas cannot be solved in time $(2-\epsilon)^n$. Keles, Wijewardena and Hegde (2023) proved, also under SETH, that self-attention needs time quadratic in the input length even when computed approximately, for several attention variants, and complemented this with a linear-time Taylor-series approximation whose cost grows exponentially with the polynomial order.

The upper bound explains the threshold. On a bounded interval the exponential is well approximated by a polynomial of low degree $g$, and a polynomial in a dot product factorises through tensor powers: $(q^\top k)^j=\langle q^{\otimes j},k^{\otimes j}\rangle$. Collecting all monomials up to degree $g$ gives feature maps $\phi$ of dimension $\binom{d+g}{g}$ with $\sum_{j\le g}(q^\top k)^j/j!=\phi(q)^\top\phi(k)$, so the attention matrix is approximated by a matrix of that rank, and the output is computed as $\phi(Q)(\phi(K)^\top V)$ in time linear in $n$, exactly as in linear attention. The degree needed grows with the range of the scores, and the rank grows combinatorially with the degree. When the scores range over an interval of width $\Theta(\log n)$, the degree needed is $\Theta(\log n)$ and the rank becomes polynomial in $n$, so the factorisation saves nothing; the lower bound shows that no cleverer algorithm can do better in the worst case. The laboratory computes the Taylor degree needed for 1 percent relative accuracy of $e^s$ on $[-R,R]$: 3, 5, 8, 15 and 30 for $R=0.5$, 1, 2, 4 and 8, which with head dimension 16 means ranks of about $10^3$, $2\times10^4$, $7\times10^5$, $3\times10^8$ and $10^{12}$. It also checks the factorisation explicitly for $d=3$ and degree 6 (84 features): the output error is $5\times10^{-7}$ when scores lie in $[-1,1]$ and $5\times10^{-3}$ in $[-4,4]$.

The practical reading is the one the earlier sections reached informally. Diffuse attention (small score range) is cheap to approximate by kernels, low rank or random features; sharp attention, the kind used for copying and retrieval, is not, and in the worst case nothing sub-quadratic computes it. Methods that survive at scale therefore do not approximate the softmax everywhere: they compute it exactly on a subset of keys chosen by some other mechanism (sliding windows, trainable sparse selection, retrieval), or they replace it by a different operator trained from the start (linear recurrences, Chapter 19).

## Trainable sparse attention (2025)

Fixed sparsity patterns (windows, strides, global tokens) are cheap but blind to content; post-hoc pruning of a dense model's attention is content-aware but changes a model that was never trained to work sparsely. The 2025 designs train the selection mechanism together with the model, and they choose *blocks* of contiguous keys, because GPUs read contiguous memory far faster than scattered indices and blockwise computation fits tensor-core tiles.

**Native sparse attention (NSA).** Yuan et al. (2025) give each query three branches over the cached keys and values and mix them with learned sigmoid gates $g_t^c$ computed from the input. The *compression* branch summarises blocks of $l$ consecutive keys (and values), taken with stride $d$, into one coarse key each with a small learned network, and attends over all compressed keys. The *selection* branch reuses the compression branch's attention probabilities as importance scores for blocks of size $l'$, sums them over the query heads of a GQA group so that the group shares one selection (which keeps memory access coalesced), keeps the top $n$ blocks and attends to their tokens at full resolution. The *sliding-window* branch attends to the most recent $w$ tokens. With $l=32$, $d=16$, $l'=64$, $n=16$ blocks (including one initial and two local blocks) and $w=512$, a 27-billion-parameter model pretrained on 270 billion tokens matched or exceeded full attention on general, long-context and reasoning evaluations in the authors' comparison. Because decoding is bandwidth-bound, its cost is the number of key–value entries loaded: at most $\lfloor(s-l)/d\rfloor$ compressed tokens, $nl'$ selected tokens and $w$ window tokens for a cache of $s$ tokens, which the authors count as 5,632 token-equivalents at 64K context, an expected 11.6-fold decoding speed-up.

**Mixture of block attention (MoBA).** Lu et al. (2025) apply the MoE idea to attention: the context is split into blocks of $B$ tokens, each query scores each block by its dot product with the block's *mean-pooled* key, $s_i=\langle q,\mathrm{mean}(K_{I_i})\rangle$, keeps the top-$`k`$ blocks (always including its own block, with the causal mask inside it), and attends to their tokens. The gate has no parameters, so a model can switch between full and MoBA attention layer by layer. The authors deployed it for long-context requests in Kimi and report efficiency experiments up to 10 million tokens with 64 blocks and top-3 selection, a sparsity of 95.31 percent.

**DeepSeek Sparse Attention (DSA).** DeepSeek-V3.2 (2025) selects individual tokens rather than blocks. A *lightning indexer* computes, for query $t$ and earlier token $s$, $I_{t,s}=\sum_jw^I_{t,j}\thinspace\mathrm{ReLU}(q^I_{t,j}\cdot k^I_s)$ with a few small heads, and each query attends with the main MLA attention to the 2,048 tokens of highest index score. The indexer is still quadratic in sequence length, but it is far cheaper per pair than the main attention, which becomes linear in the context length for a fixed selection size. Training proceeded in two stages from a dense checkpoint: a warm-up of 1,000 steps (2.1 billion tokens) with dense attention, all other parameters frozen, training the indexer to match the main attention distribution (summed over heads and normalised) by a KL-divergence loss; then 15,000 steps (943.7 billion tokens at 128K context) of sparse training of the whole model, with the indexer detached from the main loss and still trained by KL on the selected tokens. The report states that the only architectural change from DeepSeek-V3.1-Terminus is DSA and that performance on its parity evaluations was similar.

**What block selection can miss.** A block score built from a mean-pooled key dilutes a single relevant key. Suppose a query's dot products with ordinary keys are independent with unit variance and one needle key exceeds them by a margin $m$. The needle's block has mean score $m/B$ plus noise of standard deviation $1/\sqrt B$, and the strongest of $n/B$ competing blocks reaches about $\sqrt{2\ln(n/(Bk))/B}$ above zero when $k$ are kept. Selection therefore needs $m\gtrsim\sqrt B\sqrt{2\ln(n/(Bk))}$: the margin needed grows like the square root of the block size. In the laboratory, with 4,096 keys and a budget of 512 selected tokens, a needle with margin 8 is found 80 percent of the time with blocks of 16, 44 percent with blocks of 64 and 25 percent with blocks of 256, and finding it reliably needs a margin of about 16, 32 and more than 32 respectively; token-level selection of 512 tokens finds a needle of margin 4 every time. This is the trade-off among the three designs: MoBA's parameter-free mean pooling dilutes, NSA learns its block summaries (and adds a window and a compressed global view) to reduce the dilution, and DSA pays a quadratic but light indexer to score every token. The learned designs may well beat the bound for the patterns they are trained on; the bound shows what an unlearned block summary can and cannot detect.

## Evicting the key–value cache

When even a sparse computation over the whole cache is too expensive in memory, the cache itself can be pruned. StreamingLLM keeps the first few tokens (the attention sinks) and a recent window. H2O (Zhang et al., 2023) keeps a recent window plus "heavy hitters", the tokens with the largest attention accumulated over the queries seen so far. SnapKV (Li et al., 2024) scores prompt tokens by the attention they receive from an *observation window* at the end of the prompt, pools the scores locally so that selected tokens bring their neighbours, and keeps the top tokens per head before generation starts.

Every eviction rule predicts future importance from past attention, and eviction is irreversible. The prediction is good when the queries that will matter resemble the queries already seen, and fails when they do not. SnapKV's observation window works for single-turn question answering because the question sits at the end of the prompt, inside the window, and its attention identifies the evidence. Accumulated attention favours tokens that were popular with *earlier* queries, which need not include the evidence for a question asked later. The laboratory builds a 1,024-token prompt, keeps 128 tokens (12.5 percent), and asks for one random earlier token. A recent window keeps the target in 8 percent of trials, accumulated attention in 8 percent, and the observation-window rule in 100 percent when the question is the last prompt token but 12 percent when the question arrives after eviction, as in a multi-turn conversation. Methods that keep everything but load selectively (the sparse attention designs above, or query-aware paging) avoid the irreversibility at the price of keeping the full cache in some tier of memory (Chapter 44 covers offloading).

**Keep a record or keep a summary?** Consider a cache with room for three items. After accesses A, B, C, B, D, least recently used (LRU) evicts A because its last use occurred earliest. A question that now needs A misses. A store that still holds A on a slower tier can fetch it again. A store that discarded the only copy cannot. Keeping the average of A's and B's values can also change the answer: if their scalar values were 8 and 0, the average is 4, while a query that identified A alone would have returned 8. The cache policy, the retained representation and the ability to reload are three distinct design choices.

At decode time, suppose a layer stores 16,384 positions for one request with eight key/value heads, 128 numbers per head, and two bytes per number. Keys and values together occupy $2\cdot16{,}384\cdot8\cdot128\cdot2=67{,}108{,}864$ bytes, or 64 MiB. Reading only 2,048 positions lowers the selected payload to 8 MiB. A system that keeps all old keys for later requests still needs 64 MiB of backing storage for this layer. Tiled exact attention during prompt processing saves writes of the score matrix. It need not change either of these cache budgets.

## Parametric memory: product keys and memory layers

The previous sections add memory *of the context*. A different line adds memory *as parameters*, accessed sparsely, to store knowledge without dense compute. A memory layer holds $N$ learned keys and values; a query retrieves the top-$`k`$ keys by dot product and returns the softmax-weighted average of their values. Scoring all $N$ keys costs $O(Nd)$ per token, which defeats the purpose for large $N$. **Product keys** (Lample et al., 2019) make the keys the Cartesian product of two sets of $\sqrt N$ half-keys, $`k_{(i,j)}=[c_i;c'_j]`$, and split the query into halves, so that $`q^\top k_{(i,j)}=q_1^\top c_i+q_2^\top c'_j`$. Exact top-$`k`$ search then needs only $2\sqrt N$ half-scores and $k^2$ candidates. The proof is short: if $(i,j)$ is among the overall top $k$ but $i$ is not among the top $k$ first-half scores, then the $k$ first halves $i'$ that beat $i$ give $k$ pairs $(i',j)$ that all beat $(i,j)$, a contradiction; the same holds for $j$. The laboratory confirms exact recovery of the top 8 among 4,096 product keys in 200 of 200 trials from $128+64$ scores instead of 4,096.

Berges et al. (2024) scaled such memory layers, replacing some feed-forward layers in language models up to 8 billion base parameters with memory layers of up to 128 billion memory parameters trained on 1 trillion tokens. They report that memory-augmented models outperform dense models with more than twice the compute and mixture-of-experts models matched for compute and parameters, with the largest gains on factual tasks. A memory layer is an extreme form of the sparse capacity of Chapter 20: about a million tiny "experts" (single key–value pairs) with a retrieval-based router, whose costs are memory bandwidth for the selected values and the engineering of sharded lookups.

## Compressive memories are linear attention

Infini-attention (Munkhdalai et al., 2024) processes a long input in segments. Within a segment it uses ordinary causal softmax attention; across segments it keeps a compressive memory updated by the linear-attention rule $M_s=M_{s-1}+\sigma(K_s)^\top V_s$ with normaliser $z_s=z_{s-1}+\sum_t\sigma(K_{s,t})$, where $\sigma$ is ELU plus one, and it reads the memory with $\sigma(Q_s)M_{s-1}/(\sigma(Q_s)z_{s-1})$; a learned scalar gate per head mixes memory readout and local attention, and a delta-rule variant subtracts what the memory already returns before writing. The authors report results on 1-million-token passkey retrieval and 500,000-token book summarisation with 1- and 8-billion-parameter models. In the language of this chapter and Chapter 19, the memory is a matrix-valued linear-attention state, so the capacity argument above applies: with $d$-dimensional keys it can store about $d$ associations before crosstalk dominates, however long the input. Passkey retrieval, in which one item must be recalled among filler, is the easy case for such a memory; tasks that need many distinct facts from far back are where its capacity binds.

## Tokens that adapt: byte-level patching and dynamic chunking

The ultimate way to reduce the number of tokens is to choose the tokenisation by learning. The **Byte Latent Transformer** (Pagnoni et al., 2024) reads raw bytes, groups them into variable-length patches, and runs a large latent Transformer over patches, with small local encoder and decoder models translating between bytes and patches. Patch boundaries are placed where a small byte-level language model's next-byte entropy is high, so predictable stretches become long patches and hard ones short, allocating more compute where the data is less predictable. The authors report the first FLOP-controlled scaling study of byte-level models, up to 8 billion parameters and 4 trillion training bytes, matching tokenisation-based models and scaling better at fixed inference cost by growing patch size and model size together. **H-Net** (Hwang, Wang and Gu, 2025) learns the segmentation end to end: a routing module predicts boundaries from the similarity of adjacent hidden states, the chunks are processed by a main network, and the result is upsampled back; with one stage of hierarchy at the byte level it outperformed a BPE-token Transformer at matched compute and data, and with more stages matched a token-based Transformer twice its size, with markedly better robustness to character-level perturbations. Both make sequence length a learned quantity: they reduce the number of positions the expensive network sees, the same lever as token merging but applied at the input.

## Implementation laboratory

```python
import math, torch, torch.nn as nn
torch.manual_seed(0)

class CrossAttention(nn.Module):
    def __init__(self, Dq, Dkv, D, H):
        super().__init__()
        self.H, self.dh = H, D // H
        self.q = nn.Linear(Dq, D); self.kv = nn.Linear(Dkv, 2 * D); self.o = nn.Linear(D, Dq)
    def forward(self, queries, inputs):
        B, M, _ = queries.shape; N = inputs.shape[1]
        q = self.q(queries).view(B, M, self.H, self.dh).transpose(1, 2)
        k, v = self.kv(inputs).view(B, N, 2, self.H, self.dh).permute(2, 0, 3, 1, 4)
        a = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(self.dh), -1)
        return self.o((a @ v).transpose(1, 2).reshape(B, M, -1))

def fourier_features(coords, n_bands=8, max_freq=32.0):
    freqs = torch.linspace(1.0, max_freq / 2, n_bands)
    x = coords[..., None] * freqs * math.pi
    return torch.cat([coords, x.sin().flatten(-2), x.cos().flatten(-2)], -1)

class TinyPerceiver(nn.Module):
    def __init__(self, C_in, M=32, D=64, H=4, L=4, n_out=10):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(M, D) * 0.02)
        self.encode = CrossAttention(D, C_in, D, H)
        self.process = nn.ModuleList(nn.TransformerEncoderLayer(D, H, 4 * D, batch_first=True, norm_first=True) for _ in range(L))
        self.out_query = nn.Parameter(torch.randn(1, D) * 0.02)
        self.decode = CrossAttention(D, D, D, H); self.head = nn.Linear(D, n_out)
    def forward(self, x):                                   # x: (B, N, C_in), any N
        z = self.latents.expand(x.shape[0], -1, -1)
        z = z + self.encode(z, x)
        for layer in self.process: z = layer(z)
        out = self.decode(self.out_query.expand(x.shape[0], -1, -1), z)
        return self.head(out[:, 0])

# A 32x32 "image" as an unordered array of pixels with Fourier positional features.
B, Hh, Ww = 2, 32, 32
ys, xs = torch.meshgrid(torch.linspace(-1, 1, Hh), torch.linspace(-1, 1, Ww), indexing="ij")
coords = torch.stack([ys, xs], -1).view(-1, 2)
pix = torch.randn(B, Hh * Ww, 3)
inp = torch.cat([pix, fourier_features(coords).expand(B, -1, -1)], -1)
model = TinyPerceiver(inp.shape[-1]).eval()           # eval(): disable dropout for the checks
print("logits:", model(inp).shape)

# Permutation invariance: shuffling pixels (with their positional features) does not change the output.
perm = torch.randperm(Hh * Ww)
print("invariant to input order:", torch.allclose(model(inp), model(inp[:, perm]), atol=1e-5))

# The same model accepts a different number of inputs.
print("works on 4096 inputs:", model(torch.randn(1, 4096, inp.shape[-1])).shape)

# Cost comparison: attention scores computed per layer.
N, M, L = 224 * 224, 512, 24
print(f"full self-attention: {N**2:.2e} scores/layer;  Perceiver total: {M * N + L * M * M:.2e}")

# Random-feature (Performer-style) approximation of softmax attention weights.
d, n, r = 16, 64, 4096
q = torch.randn(1, d) * 0.5; K = torch.randn(n, d) * 0.5
exact = torch.softmax(q @ K.T, -1)
W = torch.randn(r, d)
phi = lambda x: torch.exp(x @ W.T - (x ** 2).sum(-1, keepdim=True) / 2) / math.sqrt(r)
approx = phi(q) @ phi(K).T; approx = approx / approx.sum()
print("max abs error of random-feature attention weights:", (approx - exact).abs().max().item(), " max weight:", exact.max().item())
# The error is comparable to the weights themselves: the estimator's variance is large unless r is very large.
```

### Average the weights, then check the ratio

Take keys 0 and 1, values 0 and 1, and scalar query 0. Both exact kernel weights equal 1, so the exact output is $1/2$. For the one-feature Gaussian estimator defined earlier, the first estimated weight is always 1. The second estimate is $U=e^{\omega-1/2}$ with $\omega\sim\mathcal N(0,1)$, so $\mathbb E U=1$. The returned output is $U/(1+U)$. Its second derivative as a function of $U$ is $-2/(1+U)^3<0$, which means the graph bends downward. Jensen's inequality now gives $\mathbb E[U/(1+U)]<1/2$. An unbiased estimate of each weight therefore gives a biased output in this example. Averaging more independent features shrinks the weight fluctuations.

### Laboratory: lower bounds, sparse selection, eviction and product keys

The block below computes the polynomial degree and factorisation rank needed to approximate the exponential on growing score ranges and checks an explicit degree-6 factorisation of attention; measures how often mean-pooled block selection finds a needle key as a function of block size and margin, against token-level selection; compares cache-eviction rules on a delayed question; and verifies exact top-$`k`$ search over product keys. Every number quoted in the sections above is printed here. Each check uses its own seed; the block takes about 10 seconds on a CPU.

```python
# Efficient-attention theory checks: polynomial factorisation rank versus score range (the idea
# behind the Alman-Song threshold), block selection by mean-pooled keys, cache-eviction recall,
# and exact top-k search over product keys.
import itertools
import math
import numpy as np
from math import comb, factorial


def p21_lab_polynomial_rank():
    # Degree needed for |e^s - Taylor_g(s)| <= 0.01 e^s on [-R, R], and the rank of the induced
    # factorisation sum_j (q.k)^j / j! = <phi(q), phi(k)> with all monomials up to degree g.
    s = np.linspace(-1, 1, 2001)
    for d in (16, 64):
        row = []
        for R in (0.5, 1, 2, 4, 8):
            g = 0
            while True:
                p = sum((R * s) ** j / factorial(j) for j in range(g + 1))
                if np.max(np.abs(p - np.exp(R * s)) / np.exp(R * s)) <= 0.01:
                    break
                g += 1
            row.append(f"R={R}: degree {g}, rank {comb(d + g, g):.2e}")
        print(f"A d = {d}: " + "; ".join(row))
    rng = np.random.default_rng(2101)                          # explicit check for d = 3
    n, d, g = 400, 3, 6
    def features(X):
        cols = [np.ones(len(X))]
        for j in range(1, g + 1):
            for idx in itertools.combinations_with_replacement(range(d), j):
                counts = np.bincount(idx, minlength=d)
                coef = math.sqrt(factorial(j) / np.prod([factorial(c) for c in counts]) / factorial(j))
                cols.append(coef * np.prod(X[:, list(idx)], axis=1))
        return np.stack(cols, 1)
    for R in (1.0, 4.0):
        Q = rng.normal(size=(n, d)); K = rng.normal(size=(n, d)); V = rng.normal(size=(n, 2))
        scale = R / np.abs(Q @ K.T).max(); Q = Q * scale
        A = np.exp(Q @ K.T); exact = (A @ V) / A.sum(1, keepdims=True)
        fq, fk = features(Q), features(K)
        num = fq @ (fk.T @ V); den = fq @ fk.sum(0)                 # linear-time evaluation
        err = np.abs(num / den[:, None] - exact).max()
        print(f"A d = 3, degree {g}, rank {fq.shape[1]}: scores in [-{R:g}, {R:g}], max output error {err:.1e}")


def p21_lab_block_selection():
    # One needle key with score margin m (in units of the score noise) among n keys; blocks of B
    # keys are scored by the query's dot product with the mean key, and the top k = 512 / B blocks
    # are kept. Recall of the needle's block versus the margin, for three block sizes.
    rng = np.random.default_rng(2102)
    n, budget, trials = 4096, 512, 2000
    for B in (16, 64, 256):
        nb, k = n // B, budget // B
        out = []
        for m in (4, 8, 16, 32):
            hits = 0
            for _ in range(trials):
                scores = rng.normal(size=n); needle = rng.integers(n); scores[needle] += m
                block = scores.reshape(nb, B).mean(1)
                hits += (needle // B) in np.argpartition(-block, k)[:k]
            out.append(f"margin {m}: {hits / trials:.2f}")
        pred = math.sqrt(B) * math.sqrt(2 * math.log(nb / k))
        print(f"B block {B:3d} (keep {k:2d} of {nb:3d}): " + ", ".join(out) + f"; margin scale sqrt(B)*sqrt(2 ln(nb/k)) = {pred:.1f}")
    hits = 0                                                    # token-level indexer (DSA-like), budget 512 tokens
    for _ in range(trials):
        scores = rng.normal(size=n); needle = rng.integers(n); scores[needle] += 4
        hits += needle in np.argpartition(-scores, budget)[:budget]
    print(f"B token-level selection of 512 tokens, margin 4: {hits / trials:.2f}")


def p21_lab_eviction():
    # A 1,024-token prompt; a cache budget of 128 tokens; the question targets a random earlier token.
    rng = np.random.default_rng(2103)
    n, d, budget, window, trials = 1024, 64, 128, 32, 200
    res = {"recent window": 0, "accumulated attention (H2O-like)": 0,
           "observation window, question in prompt (SnapKV-like)": 0, "observation window, question later": 0}
    for _ in range(trials):
        K = rng.normal(size=(n, d)) / math.sqrt(d) * 3
        Qp = rng.normal(size=(n, d)) / math.sqrt(d) * 3                   # ordinary prompt queries
        target = rng.integers(0, n - window)
        q_question = K[target] * 4 + rng.normal(size=d) / math.sqrt(d)
        S = Qp @ K.T; S = np.where(np.tril(np.ones((n, n), bool)), S, -np.inf)
        P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        recent = set(range(n - budget, n))
        res["recent window"] += target in recent
        acc = P.sum(0); keep = set(np.argsort(-acc[:n - budget // 2])[:budget // 2]) | set(range(n - budget // 2, n))
        res["accumulated attention (H2O-like)"] += target in keep
        obs = P[n - window:].copy(); s_q = K @ q_question; p_q = np.exp(s_q - s_q.max()); p_q /= p_q.sum()
        obs[-1] = p_q                                                     # last prompt token is the question
        score = obs.sum(0)
        res["observation window, question in prompt (SnapKV-like)"] += target in set(np.argsort(-score)[:budget])
        score_later = P[n - window:].sum(0)
        res["observation window, question later"] += target in set(np.argsort(-score_later)[:budget])
    for name, h in res.items():
        print(f"C {name:52s}: target kept in {h / trials:.2f} of trials (budget fraction {budget / n:.3f})")


def p21_lab_product_keys():
    rng = np.random.default_rng(2104)
    sqrtN, dh, k, trials = 64, 32, 8, 200
    ok = 0
    for _ in range(trials):
        C1, C2 = rng.normal(size=(sqrtN, dh)), rng.normal(size=(sqrtN, dh))
        q1, q2 = rng.normal(size=dh), rng.normal(size=dh)
        s1, s2 = C1 @ q1, C2 @ q2
        full = (s1[:, None] + s2[None, :]).ravel()                       # all N = 4,096 product keys
        brute = set(np.argsort(-full)[:k])
        i1, i2 = np.argsort(-s1)[:k], np.argsort(-s2)[:k]                # k candidates per half
        cand = [(a * sqrtN + b, s1[a] + s2[b]) for a in i1 for b in i2]
        fast = set(i for i, _ in sorted(cand, key=lambda t: -t[1])[:k])
        ok += fast == brute
    print(f"D product keys: exact top-{k} recovered in {ok}/{trials} trials; scores computed "
          f"{2 * sqrtN} + {k * k} instead of {sqrtN * sqrtN}")
    assert ok == trials


for p21_lab in (p21_lab_polynomial_rank, p21_lab_block_selection, p21_lab_eviction, p21_lab_product_keys):
    p21_lab()
```

## Interview questions with model answers

**"How does a Perceiver handle huge inputs?"** A small learned latent array cross-attends to the input, costing $O(MN)$, and all deep processing happens on the latents at $O(M^2)$ per layer, independent of input size; outputs are produced by cross-attention from output queries.

**"What does the Perceiver give up?"** Built-in structure (positions must be supplied as features), and capacity: all information passes through $M$ latent vectors, which can bottleneck tasks needing many fine details.

**"Do efficient attention approximations replace standard attention?"** Low-rank, kernel, and hashing approximations change the model and often lose quality, particularly on retrieval-heavy tasks; IO-aware exact kernels such as FlashAttention made exact attention fast enough that approximations rarely win at moderate lengths. Sparse patterns and sliding windows remain common for very long contexts.

**"How can a language model use more information than fits in its context?"** Through recurrence or memory tokens across segments, external key-value memories retrieved by nearest-neighbour search, or retrieval of documents placed in the prompt or attended to by cross-attention.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Questions about efficient attention variants test whether a candidate can analyse cost and approximation error, and whether they know why most variants did not replace standard attention.

**Q1 (math). "Give the cost of a Perceiver with $M$ input elements, $N$ latents of width $D$, and $L$ latent self-attention layers."** The cross-attention from latents to inputs computes $N\times M$ scores, so its attention cost is $O(NMD)$, linear in the input size $M$; the input keys and values also need projections costing $O(MD_{\text{in}}D)$. Each latent self-attention layer costs $O(N^2D+ND^2)$, independent of $M$. The total is $O(MND+L(N^2D+ND^2))$, against $O(LM^2D)$ for a Transformer applied directly to the inputs. For an image of $M=50{,}176$ pixels ($224^2$), $N=512$ latents, and $D=1024$, the cross-attention needs $2.6\times10^{10}$ multiply-adds for the scores, while a single full self-attention layer over the pixels would need $2.6\times10^{12}$ for the scores alone. The price is the bottleneck: all input information must pass through $N$ latent vectors, so tasks requiring fine detail at every position need either many latents or output queries that cross-attend back to the inputs (Perceiver IO).

**Q2 (math). "How do Performers approximate softmax attention, and is the approximation unbiased?"** The softmax kernel $\exp(q^\top k)$ can be written as an expectation over random features. For $w\sim\mathcal{N}(0,I)$, $\mathbb{E}[\exp(w^\top q)\exp(w^\top k)]=\exp(\Vert q+k\Vert^2/2)$, so with the positive features $\phi(x)=\exp(w^\top x-\Vert x\Vert^2/2)$, $\mathbb{E}[\phi(q)\phi(k)]=\exp(\Vert q+k\Vert^2/2-\Vert q\Vert^2/2-\Vert k\Vert^2/2)=\exp(q^\top k)$. Averaging over $m$ features gives an unbiased estimate of each unnormalized kernel value, and attention becomes $\phi(Q)(\phi(K)^\top V)$ with linear cost (Chapter 1, Q10). The normalized attention weights, a ratio of two estimates, are only consistent, not unbiased. Positive features matter: trigonometric random features can produce negative estimates of the kernel and unstable normalizers. The variance grows with $\Vert q+k\Vert$, so the approximation is poor exactly where attention is sharp, which is where it matters for retrieval. In the laboratory, with $d=16$ and coordinates of standard deviation $0.3$, one feature has relative standard deviation $3$; at $0.6$ it is $115$, and even the average of 200,000 features is still 29% off the exact kernel value; this explains the quality gap observed on tasks that need precise lookup.

**Q3 (depth). "Linformer projects keys and values along the sequence dimension to a fixed length $k$. What assumption does that make, and what does it break?"** Linformer computes $\mathrm{softmax}(Q(EK)^\top/\sqrt d)(FV)$ with learned $E,F\in\mathbb{R}^{k\times n}$, reducing cost to $O(nk)$. The justification is that attention matrices are approximately low rank, so a projection to $k$ dimensions preserves most of their information. Two problems follow. The projections mix all positions together, so causal masking is impossible: a projected key contains information from future positions, which rules out autoregressive decoding. And $E$ and $F$ have a fixed input length $n$, so the model cannot handle sequences longer than it was built for without changes. In the laboratory, the best rank-32 approximation of a smooth $256\times256$ attention matrix has relative error $0.17$, while for a sharp, permutation-like one it is $0.94$. Empirically, attention matrices in trained models are often not low rank in the heads that matter for precise retrieval, which are close to permutation-like. Linformer is therefore mainly of interest for encoders with fixed-length inputs.

**Q4 (depth). "How does Transformer-XL reuse memory across segments, and why is the cached memory detached from the graph?"** Transformer-XL processes a long sequence in segments, caching the hidden states of the previous segment at every layer and letting the current segment attend to them as extra keys and values. Information can thus propagate across segments, with a dependency length that grows linearly with depth times segment length. The cache is detached (no gradient flows into the previous segment) so that memory and compute stay bounded, as in truncated backpropagation through time (Chapter 15, Q4); the model learns to use the memory but not to write into it with long-horizon credit assignment. Because cached states come from different absolute positions in different segments, absolute positional encodings would be inconsistent, so Transformer-XL introduced relative position encodings, which make the attention score depend only on the distance between query and key.

**Q5 (breadth). "Sparse attention patterns: what do Longformer and BigBird do, and what guarantees do they claim?"** Longformer combines sliding-window attention for every token with global attention for a few designated tokens (such as the classification token or question tokens), which attend to and are attended by all positions; cost is linear in length for a fixed window. BigBird adds a few random attention links per token to the window and global tokens. Zaheer et al. (2020) proved that this sparse pattern, with global tokens, keeps the universal-approximation property of full Transformers and can simulate a Turing machine, the theoretical argument that sparsity need not lose expressiveness. The guarantee is about representational power with enough layers, not about learning efficiency or quality at a fixed size, and in practice these models were overtaken for most uses by full attention with efficient kernels and by retrieval for very long inputs.

**Q6 (depth). "Why did efficient-attention approximations not replace exact attention in large language models?"** Several reasons combined. FlashAttention made exact attention much faster and linear in memory, removing the main motivation up to tens of thousands of tokens, and at typical training lengths the quadratic attention term is a modest fraction of total FLOPs (Chapter 16, Q2). Approximations degraded quality on tasks requiring precise retrieval and in-context learning, where sharp attention to specific tokens is essential (Q2, Q3), and benchmarks such as Long Range Arena did not predict language-modelling quality at scale. Many variants were incompatible with causal decoding or with efficient KV caching. And the hardware favours dense matrix multiplications over irregular sparse patterns, so theoretical FLOP savings often did not become wall-clock savings. The ideas survived in other forms: sliding-window layers interleaved with full attention, linear-attention and state-space layers in hybrids (Chapter 19), and retrieval for knowledge beyond the context.

**Q7 (depth). "Long context or retrieval: how do you choose for a question-answering system over a large document collection?"** Retrieval-augmented generation selects a few relevant passages with a retriever and puts them into a short context; it scales to collections of any size, is cheap per query, and its retrieved evidence can be cited, but it fails when the retriever misses the relevant passage or when the answer requires combining information spread across many documents. Long-context models can read entire documents and reason across them, but cost grows with context length (linearly in KV memory and per-token decoding, quadratically in prefill attention), quality degrades in the middle of long contexts (Chapter 17, Q6), and the collection rarely fits anyway. In practice the two are combined: retrieval narrows the collection, and a long context holds more retrieved material, whole documents rather than fragments, and conversation history. The decision should be made on a task-specific evaluation that measures retrieval recall and end-to-end accuracy separately (Chapter 34).

```python
# Checks for the interview answers of this section.
import numpy as np
rng = np.random.default_rng(0)

# Q1: Perceiver cross-attention vs full self-attention score cost.
M, N, D = 224 * 224, 512, 1024
print(f"Q1 cross-attention scores {M * N * D:.2e} multiply-adds, full self-attention scores {M * M * D:.2e}")

# Q2: positive random features give an unbiased estimate of exp(q.k); variance grows with |q + k|.
d, m = 16, 200_000
for scale in (0.3, 0.6):
    q = rng.standard_normal(d) * scale; k = rng.standard_normal(d) * scale; W = rng.standard_normal((m, d))
    phi = lambda x: np.exp(W @ x - x @ x / 2)
    est = phi(q) * phi(k)
    print(f"Q2 scale {scale}: estimate {est.mean():.4f}, exact {np.exp(q @ k):.4f}, relative sd of one feature {est.std() / np.exp(q @ k):.2f}")

# Q3: a sharp (permutation-like) attention matrix is far from low rank; a smooth one is close.
n, r = 256, 32
sharp = np.eye(n)[rng.permutation(n)] * 0.9 + 0.1 / n
smooth_scores = rng.standard_normal((n, 8)) @ rng.standard_normal((8, n)) * 0.3; smooth = np.exp(smooth_scores); smooth /= smooth.sum(1, keepdims=True)
for name, Amat in (("sharp", sharp), ("smooth", smooth)):
    s = np.linalg.svd(Amat, compute_uv=False); print(f"Q3 {name}: relative error of best rank-{r} approximation {np.sqrt((s[r:] ** 2).sum() / (s ** 2).sum()):.3f}")
```


### Worked chains on efficient attention, 2023–2026

**Q8 (math). "Is there a fundamental reason linear-time approximations of softmax attention fail?"** Yes, for sharp attention. Alman and Song (2023) proved that with head dimension $O(\log n)$ and entries bounded by $B$, attention can be approximated in nearly linear time when $B=o(\sqrt{\log n})$, but not in truly sub-quadratic time when $B=\Theta(\sqrt{\log n})$, unless SETH fails. The algorithmic side is the polynomial method: approximate $e^{s}$ by a degree-$`g`$ polynomial and factor it through tensor powers into features of dimension $\binom{d+g}{g}$, which is useful only while $g$ stays small, that is, while scores stay in a narrow range. In the laboratory, 1 percent accuracy on $[-R,R]$ needs degree 5 for $R=1$ but 30 for $R=8$, and rank $10^{12}$ for $d=16$. The follow-up is what the theorem does not say: it is worst-case, so trained models whose attention is mostly diffuse can be approximated in most heads; the methods that work at scale compute exact softmax on a selected subset instead.

**Q9 (design). "Compare NSA, MoBA and DeepSeek Sparse Attention."** All three compute exact attention over a query-dependent subset. MoBA scores blocks by the query's dot product with mean-pooled block keys and keeps the top $k$, with no parameters; NSA combines a learned compressed view of all blocks, full-resolution attention on the top blocks chosen from the compressed scores (shared across a GQA group for coalesced memory access), and a sliding window, mixed by learned gates; DSA scores every earlier token with a light multi-head ReLU indexer and keeps the top 2,048 tokens. The selection granularity is the trade-off: mean-pooled block scores dilute a single relevant key, so the needed margin grows like $\sqrt B$ (measured in the laboratory), learned summaries reduce the dilution, and token-level scoring removes it at the price of a quadratic but cheap indexer. The training recipes differ as well: NSA trains from scratch, DSA adapts a dense checkpoint by first distilling the indexer from the dense attention distribution.

**Q10 (debugging). "After enabling KV-cache compression, single-turn QA is unchanged but multi-turn chat degrades on questions about the document. Why?"** Observation-window rules such as SnapKV choose what to keep using the attention of the last prompt tokens, which in single-turn QA include the question. In multi-turn use, eviction happens before later questions exist, so the kept tokens reflect the first question's needs; in the laboratory the rule keeps the target in 100 percent of trials when the question is in the window and 12 percent, about the budget fraction, when it comes later. Remedies: re-score from an offloaded full cache at each turn, use query-aware loading (sparse attention or paging) instead of eviction, keep a larger budget for document tokens, or evaluate compression with multi-turn and late-question benchmarks before deployment.

**Q11 (math). "Why can product-key memory search a million keys with about two thousand dot products, exactly?"** Keys are pairs $`(c_i,c'_j)`$ from two sets of $\sqrt N=1{,}024$ half-keys, and the score is additive, $`q_1^\top c_i+q_2^\top c'_j`$. If a pair is in the top $k$, its first half must be in the top $k$ first-half scores, since otherwise $k$ better first halves paired with the same second half would beat it; likewise for the second half. Search therefore scores $2\sqrt N$ halves and $k^2$ candidates, exactly. Memory layers at scale (Berges et al., 2024) use this to add up to 128 billion parameters with little compute and report the largest gains on factual tasks.

**Q12 (depth). "Does a compressive memory like Infini-attention let a model use a million tokens of context?"** It lets the model *process* them with bounded memory: across segments the memory is a linear-attention state $M_s=M_{s-1}+\sigma(K)^\top V$ read by $\sigma(Q)M/(\sigma(Q)z)$. Its capacity is that of a $d\times d$ associative memory: about $d$ well-separated associations before crosstalk dominates, regardless of length (the derivation earlier in this chapter). Passkey retrieval, one fact among filler, fits within that capacity, which is why it is reported; questions that need many specific facts from early segments do not. The delta-rule variant reduces interference for repeated keys but does not raise the capacity.

**Q13 (breadth). "Tokenisation is a fixed preprocessing step. What do byte-level patching and dynamic chunking change?"** They make the sequence length seen by the expensive network a learned or data-dependent quantity. BLT places patch boundaries where a small byte model's next-byte entropy is high and runs the large model over patches, matching tokeniser-based models in a FLOP-controlled study up to 8 billion parameters; H-Net learns boundaries end to end from the similarity of adjacent states and, in its authors' compute-matched comparison, outperforms a BPE Transformer. The gains reported are robustness to character-level noise and better scaling at fixed inference cost; the costs are more complex training and inference pipelines and variable-length patches that complicate batching.

## Exercises

**Exercise 21.1.** A video of 16 frames at $224\times224$ with $16\times16$ patches gives how many tokens? Compare one layer of full attention with a Perceiver encoder with 256 latents.

*Solution.* $16\cdot196=3136$ tokens; full attention $3136^2\approx9.8\times10^6$ scores per head; cross-attention $256\cdot3136\approx8.0\times10^5$, then $256^2=65{,}536$ per latent layer.

**Exercise 21.2.** Why is a Perceiver's output invariant to permuting its input array, and when is that a problem?

*Solution.* Cross-attention from fixed latents sums over input elements with weights depending only on each element's content and features, so reordering does not change the result. Order information must therefore be supplied through positional features; without them, an image would be a bag of pixel colours.

**Exercise 21.3.** Show that Linformer's sequence-dimension projection cannot be used directly in a causal decoder.

*Solution.* $EK$ mixes keys from all positions into $k$ combinations, so every query sees information from future positions; masking cannot remove it because the mixing happens before the scores.


**Exercise 21.4.** How many monomial features does a degree-4 polynomial factorisation of attention need for head dimension 64, and how does that compare with a context of 100,000 tokens?

*Solution.* $\binom{68}{4}=814{,}385$ features, eight times the context length, so computing $\phi(K)^\top V$ costs more than exact attention's $n^2d$ per head would at this length; the factorisation pays only for short-range scores and small $d$.

**Exercise 21.5.** With 8,192 cached tokens, MoBA blocks of 512 and top-3 selection plus the current block, what fraction of keys does a query in the last block attend to?

*Solution.* Four blocks of 512, 2,048 of 8,192 keys, 25 percent. With 64 blocks at a fixed top-3 the fraction is about $3/64$, the 95.3 percent sparsity quoted by the authors.

**Exercise 21.6.** In NSA with $l=32$, $d=16$, $l'=64$, $n=16$ and $w=512$, how many key–value entries does one decoding step load for a 64K-token cache?

*Solution.* $\lfloor(65{,}536-32)/16\rfloor=4{,}094$ compressed entries, $16\cdot64=1{,}024$ selected and 512 window entries, about 5,630, matching the 5,632 reported (up to the rounding convention), against 65,536 for full attention.

**Exercise 21.7.** A needle key exceeds unit-variance distractors by margin $m$. Show that its block's mean-pooled score has signal $m/B$ and noise standard deviation about $1/\sqrt B$, and give the margin needed for detection among $n/B$ blocks.

*Solution.* The block mean is $(m+\sum_{j=1}^{B}\epsilon_j)/B$ with $B-1$ or $B$ unit-variance terms, so its signal is $m/B$ and its noise $\approx1/\sqrt B$. Competing block means are $N(0,1/B)$, whose maximum over $n/B$ blocks is about $\sqrt{2\ln(n/B)/B}$, so detection needs $m\gtrsim\sqrt{2B\ln(n/B)}$.

**Exercise 21.8.** Prove that the product-key candidate set contains the exact top-$`k`$.

*Solution.* Let $(i,j)$ be in the top $k$ and suppose $i$ is not among the top $k$ first-half scores. Then there are $k$ indices $i'$ with $q_1^\top c_{i'}>q_1^\top c_i$, and each pair $(i',j)$ scores higher than $(i,j)$, so at least $k$ pairs beat $(i,j)$, contradicting its membership. The same argument applies to $j$.

## Fundamentals and follow-up

### Latent bottlenecks in attention

**Fundamentals.** A latent array contains 8 query slots and cross-attends to 64 input tokens. How many query-key scores does one head evaluate?

**Follow-up.** Compare full self-attention over $N$ input tokens against one latent read with $M$ slots and one self-attention layer over those slots. Ignore output decoding and hold head width fixed.

### Worked solutions

**Fundamentals.** Each of the 8 slots evaluates 64 keys, so a head computes $8\cdot64=512$ scores.

**Follow-up.** Full self-attention evaluates $N^2$ query-key pairs. The latent read evaluates $MN$ and the latent self-attention evaluates $M^2$, giving $MN+M^2$. For $M\ll N$, the pair count is smaller. This comparison accounts for the specified attention layers only and the latent array may discard details needed for a downstream task.

## Further reading

Primary sources: Jaegle et al., "Perceiver: general perception with iterative attention" (2021) and "Perceiver IO" (2022); Lee et al., "Set Transformer" (2019); Wang et al., "Linformer" (2020); Choromanski et al., "Rethinking attention with Performers" (2021); Kitaev, Kaiser, and Levskaya, "Reformer" (2020); Child et al., "Generating long sequences with sparse Transformers" (2019); Tay et al., "Efficient Transformers: a survey" (2022); Wu et al., "Memorizing Transformers" (2022); Khandelwal et al., "Generalization through memorization: nearest neighbor language models" (2020); Borgeaud et al., "Improving language models by retrieving from trillions of tokens" (2022); Bolya et al., "Token merging" (2023); Alayrac et al., "Flamingo" (2022) for the Perceiver resampler. For the later sections: Alman and Song, "Fast attention requires bounded entries" (2023); Keles, Wijewardena and Hegde, "On the computational complexity of self-attention" (2023); Yuan et al., "Native sparse attention" (2025); Lu et al., "MoBA: mixture of block attention" (2025); DeepSeek-AI, "DeepSeek-V3.2" (2025) for DeepSeek Sparse Attention; Xiao et al., "Efficient streaming language models with attention sinks" (2024); Zhang et al., "H2O" (2023); Li et al., "SnapKV" (2024); Lample et al., "Large memory layers with product keys" (2019); Berges et al., "Memory layers at scale" (2024); Munkhdalai, Faruqui and Gopal, "Leave no context behind: Infini-attention" (2024); Pagnoni et al., "Byte latent transformer" (2024); Hwang, Wang and Gu, "Dynamic chunking for end-to-end hierarchical sequence modeling" (2025).
