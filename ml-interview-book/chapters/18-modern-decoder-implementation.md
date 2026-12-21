# The modern decoder block, implemented

A model has just read “The station closes at” and is about to predict the next token. If it predicts “midnight”, the next step treats that token as part of the prefix. Earlier tokens can still influence the new prediction. But if each token can only look backward, the computation for “station” did not have access to “midnight” and does not change just because the sequence got longer. That observation lets us reuse some of the work from earlier steps.

We will follow the state for a token through one layer, then work out what to save for the next decoding step and what that storage costs.

## The block

A representative modern block, applied to the residual stream $x_l\in\mathbb{R}^{B\times S\times D}$, is

```math
u_l=x_l+\mathrm{Attn}\big(\mathrm{RMSNorm}(x_l)\big),\qquad x_{l+1}=u_l+\mathrm{SwiGLU}\big(\mathrm{RMSNorm}(u_l)\big).
```

### The residual stream

Think of the hidden state not as being replaced at every layer but as a residual stream flowing through the whole network, into which each sublayer reads (through its normalization and input projections) and writes an additive update. Attention writes information gathered from other positions; the MLP writes a token-local nonlinear transformation. Because updates add, the stream must have the same width $D$ throughout, which fixes the shapes of every projection back into it. The stream provides a high-bandwidth path along which information and gradients travel with identity Jacobians, and interpretability research models features as directions in this stream that later layers read (Chapter 59).

### Pre-norm and the final norm

Pre-norm places the normalization inside the residual branch, so the block's Jacobian with respect to its input is $I+J_FJ_N$, keeping an explicit identity path; post-norm, $x_{l+1}=N(x_l+F(x_l))$, has Jacobian $J_N(I+J_F)$, routing even the identity path through every normalization (Chapter 2). Pre-norm trains stably at depth with larger learning rates and less warmup. Its known drawback is that the residual stream's norm grows with depth, so later layers' contributions are relatively smaller, and very deep pre-norm models can underuse their last layers; variants such as DeepNorm and sandwich normalization rebalance this. Because the stream is never normalized inside a pre-norm stack, a final normalization is applied before the language-model head.

### RMSNorm

$\mathrm{RMSNorm}(x)=\gamma\odot x/\sqrt{\frac1D\sum_jx_j^2+\epsilon}$ first divides each token's vector by a regularized root mean square, then applies one learned gain per channel. If the gain is one and the stability constant is zero, a nonzero vector has output root mean square one. With positive stability constant or unequal gains, its final root mean square need not be one. With zero epsilon it is invariant to positive rescaling, $\mathrm{RMSNorm}(cx)=\mathrm{RMSNorm}(x)$ for $c>0$; with positive epsilon this is approximate away from zero, it has one reduction instead of LayerNorm's two and no bias, and its quality relative to LayerNorm depends on the architecture and training setup. Its statistics are computed in float32 even in bfloat16 models.

### The gated MLP

The feed-forward sublayer often holds most of a decoder block's parameters. Let $D$ be the model width, $F$ the hidden width of the feed-forward sublayer, and $x$ one token's input vector. The SwiGLU variant (Shazeer, 2020) computes

```math
\mathrm{SwiGLU}(x)=W_{\text{down}}\big(\mathrm{SiLU}(W_{\text{gate}}x)\odot W_{\text{up}}x\big),
```

Here $W_{\text{gate}}$ and $W_{\text{up}}$ each have shape $F\times D$, and $W_{\text{down}}$ has shape $D\times F$. The function $\mathrm{SiLU}(z)=z/(1+e^{-z})$ acts on each gate coordinate. The symbol $\odot$ means elementwise multiplication: multiply the $f$-th gate value by the $f$-th up-projection value before applying the down projection. In a fused implementation one matrix produces the two $F$-wide branches, which are then split.

To compare weight budgets, take a bias-free two-matrix MLP with a hidden width of $4D$. Its $D\to4D$ projection uses $4D^2$ weights and its $4D\to D$ projection uses another $4D^2$. SwiGLU has two $D\to F$ projections and one $F\to D$ projection, for $DF+DF+FD=3DF$ weights. Setting $3DF=8D^2$ and dividing by $3D$ gives $F=8D/3$. For $D=4{,}096$, this is $10{,}922\tfrac{2}{3}$. Rounding up to a multiple of 256 gives $11{,}008$, the width used by Llama 2 7B. Counting a multiply and an addition as two floating-point operations, the three matrix products cost about $6DF$ operations per token. This count leaves out the elementwise activation and multiplication.

### Grouped-query attention and the KV cache

**The inference problem.** During generation, a self-attention layer forms a query, key, and value at the new token's position. Its query scores all keys in the visible prefix, including its own. It then uses those scores to average the corresponding values. A **key-value cache** holds the keys and values computed for previous positions so that the layer need only project the new token at this step. Earlier queries can be discarded because future outputs compare their own queries against the earlier *keys*.

To check why reuse works, take a fixed model in evaluation mode and extend an existing sequence by one token. At the input, the token vectors at earlier positions are the same, provided those positions retain the same encoding. At each higher layer, every old position can still attend to the same set of old positions because the causal mask excludes the appended token. Token-wise operations also receive the same inputs as before. By applying this argument one layer at a time, the old states, keys, and values are unchanged. Cache reuse relies on these conditions. If a method changes old position rotations when the length increases, the cache must account for that change. With standard rotary positions, where each rotation is fixed by the token's position, a key can be rotated before it is stored.

If we generate $T$ tokens from a prefix of fixed initial length, the number of projected positions without a cache grows like $1+2+\cdots+T$, hence quadratically in $T$. With a cache, each new token is projected once per layer. Attention still compares each new query with the prefix. The number of these comparisons over the whole generation remains quadratic for full causal attention, even though caching makes the projection work linear.

**Cache size.** Per sequence, the cache holds

```math
2\times L\times S\times n_{kv}\times d_h\times\text{bytes per value},
```

for $L$ layers, context length $S$, $n_{kv}$ key-value heads of dimension $d_h$, with the factor 2 for keys and values. For a 7B-class model with 32 layers, 32 heads of dimension 128, and full multi-head attention ($n_{kv}=32$), at 4,096 tokens in bf16 this is $2\cdot32\cdot4096\cdot32\cdot128\cdot2$ bytes $=2$ GiB per sequence. A batch of 32 such sequences needs 64 GiB, more than the roughly 14 GB needed to store seven billion two-byte weights, before accounting for other allocations. The cache grows linearly in context length (not quadratically: each token adds one key and one value per head per layer).

**Prefill and decode.** Processing the prompt (prefill) computes all positions in parallel, like training: large matrix multiplications with high arithmetic intensity, compute-bound. Generating each subsequent token (decode) multiplies a single token's activation by every weight matrix and reads the entire KV cache to compute one attention row per head. Its arithmetic intensity is about one multiply-add per weight or cache element loaded, so decode is memory-bandwidth-bound: its speed is set by how fast weights and cache can be read, not by FLOPs. Batching many sequences reuses each weight read across the batch, raising intensity for the weight-matrix products; the KV cache, however, is per-sequence and is not amortized by batching, so for long contexts cache reads dominate decode time. Chapter 44 develops this roofline analysis.

**Multi-query and grouped-query attention.** Multi-query attention (MQA; Shazeer, 2019) keeps $H$ query heads but shares a single key head and value head among them, cutting the cache by a factor $H$. Grouped-query attention (GQA; Ainslie et al., 2023) interpolates: $n_{kv}$ key-value heads, each shared by a group of $H/n_{kv}$ query heads. With $H=32$ and $n_{kv}=8$, the cache shrinks 4×, to 512 MiB per 4,096-token sequence in the example above. Quality is close to full multi-head attention with GQA, slightly worse with MQA; too few KV heads limit how many distinct attention patterns over different content the layer can implement. A model trained with multi-head attention can be "uptrained" into GQA by mean-pooling key and value heads within each group and continuing training for a small fraction of the original compute. GQA reduces cache memory and decode bandwidth; it barely changes training cost, since the projection FLOPs shrink only for $W_K$ and $W_V$ and attention scores are still computed per query head.

In the implementation, each KV head is repeated (or broadcast) across its group of query heads before the score computation. The attention parameters become $W_Q\in\mathbb{R}^{D\times Hd_h}$, $W_K,W_V\in\mathbb{R}^{D\times n_{kv}d_h}$, and $W_O\in\mathbb{R}^{Hd_h\times D}$, so the attention block has $2D\cdot Hd_h+2D\cdot n_{kv}d_h$ parameters.

**Further reductions.** Multi-head latent attention (DeepSeek-V2) compresses keys and values into a low-rank latent vector per token and caches only the latent, reconstructing per-head keys and values from it, with a decoupled RoPE component; it reduces the cache well below GQA at similar quality. KV-cache quantization to 8 or 4 bits, cache eviction of unimportant tokens, and sliding-window layers are other levers (Chapter 44). Quantizing the persistent cache matters more than quantizing queries, because the cache is read at every step while each query is used once.

### Embeddings, the language-model head, and weight tying

The input embedding $E\in\mathbb{R}^{V\times D}$ maps token IDs to vectors, a table lookup whose input-side gradient touches only rows used in the batch. A tied output head also contributes dense softmax gradients to the same matrix. The language-model head maps the final hidden state to vocabulary logits, $z=hW_{\text{lm}}^\top$ with $W_{\text{lm}}\in\mathbb{R}^{V\times D}$. With $V=128{,}000$ and $D=4096$, each matrix has 524 million parameters, and the head's matrix multiplication is a substantial share of compute for small models. Weight tying sets $W_{\text{lm}}=E$, halving these parameters and tying the input and output representations of each token; it is common in small models and often dropped in large ones, where the parameter saving matters less. The output logits for a batch are large: $B\cdot S\cdot V$ values, 8 GiB in float32 for 16 sequences of 1,024 tokens with a 128,000 vocabulary, so fused or chunked cross-entropy kernels that never materialize all logits at once are used in training.

### Shifted targets and parallel training

Next-token prediction uses the sequence shifted by one as targets: the model's output at position $t$ predicts token $t+1$. With inputs $x_{1:S}$, logits at positions $1,\ldots,S-1$ are compared with tokens $x_{2:S}$. With a causal mask, each prediction uses the token at its own position and all earlier visible tokens, so one forward pass trains $S-1$ predictions in parallel (teacher forcing, Chapter 15). Off-by-one errors in this shift are among the most common bugs; a model that sees its target can reach near-zero loss suspiciously quickly. At initialization, with small random logits, the predicted distribution is nearly uniform and the loss is close to $\ln V$: about 11.76 for $V=128{,}000$, and 10.82 for 50,257. A very different initial loss signals a bug in initialization, the shift, or the loss.

### Other details

Modern models usually omit biases in linear layers, which saves relatively few parameters and can simplify kernels and sharding. Its quality effect is empirical; a bias-free RMSNorm does not itself supply an additive offset. Dropout is usually disabled in pretraining (Chapter 13). For stability at scale, some models add QK-normalization (normalizing queries and keys per head before the dot product, controlling query/key norms; learned gains and the remaining score scale still need attention), soft-capping of attention or output logits ($`c\tanh(z/c)`$), and a z-loss term $10^{-4}(\log\sum_je^{z_j})^2$ that keeps the softmax normalizer near 1. The nonlinearities in the whole block are the softmax in attention, the SiLU gate, and the normalizations; everything else is linear.

### Practice tracing projection shapes without allocating their tensors

A layer receives $B=8$ sequences with $S=2{,}048$ token positions each, and a model width of $D=4{,}096$. It has 32 query heads and eight key/value heads of width 128. Queries project each input to $32\cdot128=4{,}096$ values. Keys and values each project to $8\cdot128=1{,}024$. Keep the axes separate. The query tensor has shape $(8,32,2048,128)$ after splitting the last dimension into heads and moving the head axis forward. The key and value tensors have shape $(8,8,2048,128)$. Each key/value head serves four query heads. The attention scores for this full batch would have shape $(8,32,2048,2048)$ if explicitly materialized. Each head outputs 128 coordinates per token. Concatenating 32 heads gives 4,096 coordinates per token before the output projection, so the attention output can add to the input residual of shape $(8,2048,4096)$. With $F=11{,}008$, both SwiGLU branches and their elementwise product have shape $(8,2048,11008)$. The down projection returns to $(8,2048,4096)$ for the second residual addition.

For a second head assignment, take 48 query heads and eight KV heads. Each group contains $48/8=6$ query heads. With zero-based indices, query heads 0 through 5 use KV head 0 and heads 6 through 11 use KV head 1. In general query head $h$ uses KV head $\lfloor h/6\rfloor$. Two heads in the same group can give the same keys different weights. For example, with queries $(1,0)$ and $(-1,0)$ and keys $(1,0)$ and $(-1,0)$, the unscaled score pairs are $(1,-1)$ and $(-1,1)$. The first head gives more weight to the first value, and the second head gives more weight to the second.

For a length-8,192 sequence, 32 layers and two bytes per stored element, reducing key/value heads from 32 to eight reduces the cache payload from 4 GiB to 1 GiB for one sequence. The number of query heads stays 32, so the number of dense attention scores per query position does not fall fourfold.

## Counting parameters, compute, and memory

For a model with $L$ blocks, width $D$, $H$ query heads and $n_{kv}$ KV heads of dimension $d_h=D/H$, SwiGLU width $F$, and vocabulary $V$:

```math
\text{params}\approx L\big(\underbrace{2D^2+2Dn_{kv}d_h}_{\text{attention}}+\underbrace{3DF}_{\text{MLP}}+\underbrace{2D}_{\text{norms}}\big)+\underbrace{VD}_{\text{embedding}}+\underbrace{VD}_{\text{head, if untied}}+D.
```

The query projection maps $D$ inputs to $Hd_h=D$ outputs, so it has $D^2$ weights. The output projection has the same count. Each of the key and value projections has $n_{kv}d_h$ outputs, giving $Dn_{kv}d_h$ weights apiece. SwiGLU has two $D$-to-$`F`$ projections to form the two branches, then an $F$-to-$`D`$ projection after multiplying those branches elementwise. Each of the two RMSNorms per block learns $D$ scales. The last $D$ in the formula comes from the final RMSNorm.

For example, set $L=32$, $D=4096$, $H=n_{kv}=32$, $F=11{,}008$, and $V=32{,}000$. The blocks contribute $32(4\cdot4096^2+3\cdot4096\cdot11{,}008+2\cdot4096)=6{,}476{,}267{,}520$ weights and scales. The two vocabulary matrices each contribute $32{,}000\cdot4096=131{,}072{,}000$. Including the final norm gives $6{,}738{,}415{,}616$ parameters for an untied head, about 6.74 billion. Tying the head drops one vocabulary matrix, to about 6.61 billion.

To estimate work in a dense projection, count one multiplication and one addition per weight used, so its forward pass costs about two FLOPs per weight per input token. The weight-gradient and input-gradient matrix multiplications each have a similar cost, giving about six FLOPs per weight per training token. This estimate covers the projection work. Count the vocabulary projection if training evaluates the full vocabulary, and add the query–key and attention–value products separately because they depend on sequence length rather than on a fixed weight matrix.

Training memory is not determined by the parameter count alone. With bf16 weights and gradients, fp32 master weights, and two fp32 Adam moments, the model state costs 16 bytes per parameter, about 108 GB for 6.7 billion parameters before any activations. Activations scale with batch, sequence length, width, and depth, and are reduced by activation checkpointing at block boundaries, which stores only each block's input and recomputes the rest (Chapter 40).

### Depth, width, and heads

Deeper models compose more sequential computation steps, which helps multi-step reasoning and composition; wider models store more features per layer and parallelize better on hardware. Scaling-law studies found loss depends mainly on the total parameter count within a broad range of aspect ratios (Kaplan et al., 2020), with practical choices driven by hardware efficiency (wide layers use matrix units well; depth adds sequential latency and pipeline stages) and stability. The head dimension bounds each head's rank, so very many tiny heads hurt; $d_h=128$ is common.

## The decoder as a differentiable program

A block diagram becomes an implementation specification only when tensor layouts, numerical precision, state ownership and the loss reduction are defined. The model later in this chapter is a clear reference for unpadded equal-length examples and ordinary append-only caches. A production implementation must add explicit contracts for ragged batches, packed documents, empty requests, cache reuse and grammar state. Calling a model "complete" should mean complete for a stated input domain, not correct for every serving feature by implication.

### Deriving the RMSNorm Jacobian

Ignore the learned gain temporarily and write $r=\sqrt{x^\top x/D+\epsilon}$ and $y=x/r$. Differentiating a coordinate gives

```math
\frac{\partial y_i}{\partial x_j}=\frac{\delta_{ij}}r-\frac{x_ix_j}{D r^3}.
```

For upstream gradient $g$, the vector-Jacobian product is

```math
\bar x=\frac gr-\frac{x(x^\top g)}{D r^3}.
```

With gain $\gamma$, replace $g$ by $g\odot\gamma$ in this expression and accumulate $\bar\gamma=g\odot x/r$ over batch and sequence positions. The learned gain is shared across tokens; it does not get an independent parameter for each token position.

This Jacobian has a useful geometry. Any direction orthogonal to $x$ is scaled by $1/r$. Along $x$, direct substitution gives

```math
Jx=\frac{\epsilon}{r^3}x.
```

At zero epsilon, the radial direction is annihilated: normalization removes positive scale. With positive epsilon, it is not exactly annihilated. At $x=0$, the Jacobian is $I/\sqrt\epsilon$, so changing epsilon changes the behavior near a zero residual stream substantially. This is why approximate scale invariance is not a license to ignore epsilon in proofs, checkpoint conversions or low-precision tests.

For the worked vector $x=(3,4)$, the mean square is $12.5$. With zero epsilon, the normalized vector has squared norm 2, as expected for unit root-mean-square in dimension two. With epsilon $0.5$, the denominator becomes $\sqrt{13}$ and the squared norm is $25/13$, below two. The checker uses a nonzero epsilon deliberately; a zero-epsilon-only test would fail to exercise the corrected radial term.

### Pre-norm offers a path, not a guarantee

For $y=x+F(N(x))$, the block Jacobian is $I+J_FJ_N$. The identity term supplies a direct gradient contribution, but the other contribution can cancel it or have a large norm. Products of many such Jacobians can still explode, vanish or become poorly conditioned. Pre-norm is an architectural aid to optimization, not a proof of stable gradients at every depth and initialization.

A useful heuristic tracks residual variance. If a stream with variance $v_l$ receives an approximately uncorrelated update with variance $u_l$, then $v_{l+1}\approx v_l+u_l$. Correlation adds a covariance term. Scaling residual-branch output weights with depth can control this growth at initialization under stated assumptions, but the learned network may develop correlations and nonuniform update scales. Logging residual norms and branch-to-stream norm ratios by layer is more diagnostic than asserting stability from the existence of residual connections alone.

The final normalization in a pre-norm model has a separate role: it controls the representation passed to the vocabulary head. Removing it changes logits, gradients and the trained function. It is not simply a redundant copy of an internal normalization, because internal normalizations are read operations on branches rather than replacements of the main residual state.

## Differentiating the gated MLP and tied vocabulary head

### SwiGLU has two input-gradient paths

Use row-vector notation for one token. Let $a=xW_g$, $b=xW_u$, $h=\mathrm{SiLU}(a)\odot b$, and $y=hW_d$. The intermediate width is $F$. With $\sigma$ denoting the sigmoid,

```math
\mathrm{SiLU}'(a)=\sigma(a)+a\sigma(a)(1-\sigma(a)).
```

Given upstream $\bar y$, compute $\bar h=\bar yW_d^\top$, then

```math
\bar a=\bar h\odot b\odot\mathrm{SiLU}'(a),\qquad
\bar b=\bar h\odot\mathrm{SiLU}(a),\qquad
\bar x=\bar aW_g^\top+\bar bW_u^\top.
```

The weight derivatives are outer products accumulated over tokens. Omitting either term in $\bar x$ loses one differentiable path. The gate/up names are a convention, but swapping a SiLU-applied half with the other half of a checkpoint without changing weights consistently does not preserve the function.

Three matrices mean $3DF$ weights. A two-matrix MLP with width $4D$ has $8D^2$ weights, so matching parameter count before rounding requires $F=8D/3$. Rounding up introduces a small increase; it is not exact equality anymore. The correct hardware comparison includes the actual rounded width, activation storage and the fused gate/up execution layout. A theoretical parameter match does not guarantee equal kernel latency.

### A tied embedding is one parameter with two uses

Let $E\in\mathbb R^{V\times D}$ be used for both input lookup and output logits $z=Eh$ for a column hidden vector $h$. For target token $t$, cross-entropy gives $\bar z=p-e_t$. The output-side derivative is

```math
\bar E_{\text{out}}=(p-e_t)h^\top.
```

Every row with nonzero predicted probability can receive a contribution. The input-lookup derivative adds to rows corresponding to tokens that occurred as inputs. Both contributions accumulate into the same parameter. An implementation that creates a detached copy for the head is untied, even if it begins with identical values. An optimizer that updates two independently registered copies can also violate the intended sharing contract.

A tiny example separates the two paths. With zero input lookup usage for vocabulary row $j$, that row can still receive an output gradient $p_jh$ when it is a non-target class. Sparse input indexing therefore does not imply that the total tied-embedding gradient is sparse. This matters for optimizer memory, sparse-update assumptions and vocabulary-sharded implementations.

### A streaming vocabulary loss

For logits $z_1,\ldots,z_V$ and target $t$, the loss is $\log\sum_j e^{z_j}-z_t$. A maximum and exponential mass can be accumulated over vocabulary tiles, just as in the online-softmax derivation for attention. The target logit is recorded when its tile is visited. This avoids storing a large logits array if the implementation can also recompute or fuse the required backward information.

The gradient is still $p_j-\mathbf{1}\lbrace j=t\rbrace$ for *every* vocabulary entry. Retaining only the largest few logits changes the training objective unless a separate approximation is justified. Vocabulary padding has the same issue: appending rows to improve matrix shapes changes the denominator unless those rows are masked out of the declared distribution. "They are never targets" is not sufficient to preserve the loss.

## Training semantics: which prediction receives which weight?

Let a document be tokens $x_0,\ldots,x_T$. Inputs $x_0,\ldots,x_{T-1}$ predict targets $x_1,\ldots,x_T$. A valid-token mask $m_t$ defines the token-weighted loss

```math
L=\frac{\sum_t m_t[-\log p(x_{t+1}\mid x_{\le t})]}{\sum_t m_t}.
```

For instruction tuning, the loss mask may select response tokens while attention still permits those tokens to read the prompt. For packed independent examples, an additional document mask restricts attention. For distributed training, summing numerator and denominator over all ranks reproduces global token weighting. Averaging rank means gives a different result when ranks have different valid-token counts; Chapter 43 derives the required reduction.

**Practice.** In a batch of two independent four-token prompts, the first sequence has three valid targets with losses 1, 2 and 3. The second has one valid target with loss 6. What loss should a token-weighted objective report? What if you want to give each sequence equal weight?

**Solution.** The token-weighted numerator is $1+2+3+6=12$, and its denominator is four, giving 3. The sequence means are 2 and 6, so an objective that weights each sequence equally gives $(2+6)/2=4$. If the sequences land on different workers, computing their means first and averaging them gives 4. To reproduce the token-weighted loss, combine the two sums and counts before dividing.

A batch can have zero valid targets after filtering. Dividing by zero should not be hidden by a random numerical epsilon and treated as an ordinary update. Define whether the batch is skipped, resampled or assigned zero contribution with a coordinated optimizer/scheduler policy. In multi-rank execution, skipping a collective on only one rank can deadlock even if the scalar loss was mathematically well defined elsewhere.

Label smoothing changes the target distribution, so the zero-loss floor and calibration behavior also change. Normalizing by sequence length rather than by total valid tokens changes how long responses are weighted. A decoder implementation should expose these choices in the training objective, not bury them in a data-collation utility. A loss curve cannot be interpreted without its denominator.

## Cache equivalence and the shape of grouped attention

### Why append-only caching can be exact

In a deterministic causal decoder, an earlier token's hidden state does not depend on later tokens. Therefore its per-layer projected key and value can be reused when the prefix grows. Induct over layers: the earlier input embeddings are unchanged; if all earlier hidden states at layer $l$ are unchanged, the causal sublayer and token-local MLP produce unchanged earlier states at layer $l+1$. The cached projections then equal those obtained by full recomputation under the same model, positions and mask.

The proof assumes fixed parameters and inference behavior. Updating weights between tokens, changing adapters, applying fresh dropout masks or altering a context-dependent positional schedule can break it. It also does not prove that truncating the cache preserves the result: removing keys changes the attention distribution. Caching is exact reuse of a computation with unchanged inputs, whereas eviction is an approximation or an intentional change to the model's attention graph.

### GQA mapping is a semantic operation

Let $H_q$ query heads share $H_{kv}$ KV heads with integer group size $G=H_q/H_{kv}$. Under contiguous grouping, query head $h$ reads KV head $\lfloor h/G\rfloor$. Repeating the entire KV-head sequence gives a different mapping from repeating each head $G$ times. Both can have the same tensor shape, so shape assertions alone do not catch the error. The laboratory's explicit small head labels are more informative than a large random output comparison without an identified expected mapping.

When materializing repeated keys for a clear reference, the apparent memory allocation can still scale with $H_q$. A fused GQA implementation should reuse the shared keys and values directly to realize the storage/bandwidth advantage. The architectural cache size uses $H_{kv}$, while the score/output work still involves $H_q$. Stating that GQA reduces all attention compute by the grouping factor confuses these two counts.

### Chunked prefill is stronger than one-token decode

A cache test using only one new token exercises a single attention row. A multi-token appended chunk must also mask future tokens *within* the chunk while permitting every cached-prefix key. Compare the logits from full recomputation with a split at several prefix lengths and several chunk sizes. Test a zero-length prefix as well as a nonempty one. Varying the future tokens must leave earlier logits unchanged in each configuration.

### Count the cache after a multi-token append

Take a batch of two sequences, three layers, two KV heads of width four and a three-token prefix in every row. Append two tokens per row. Each layer now stores two tensors, one for keys and one for values, each with axes for batch, head, token and head coordinate. Their shapes are $(2,2,5,4)$. Each tensor holds $2\cdot2\cdot5\cdot4=80$ scalars. At two bytes per scalar the whole cache uses $3\cdot2\cdot80\cdot2=960$ bytes.

The first new query is at sequence index 3, so it may read keys 0 through 3. The second new query is at index 4 and may read keys 0 through 4. In general, if the prefix has length $P$, new query $i$ has sequence index $P+i$, so key $j$ is allowed when $j\le P+i$. In the example the mask rows are $[1,1,1,1,0]$ and $[1,1,1,1,1]$. A triangular mask drawn from the top-left without the offset $P$ would allow the first new query to see only key 0.

The implementation below assumes a common prefix length and starts each sequence at position zero when position IDs are omitted. For a batch of requests with different cache lengths, each row needs its own logical positions, valid-key mask and storage metadata.

## From a whiteboard block to a defensible debugging plan

For a model with unexpectedly low initial loss, first rule out target leakage and accidental label reuse. Compare a random-token batch against the expected near-uniform loss scale; this is a rough diagnostic, not an exact bound, because random logits can have non-negligible variance. Perturb a future input and check earlier outputs. Inspect label shifts independently of masking. Then inspect whether a padded vocabulary or an ignored-index convention changed the loss's effective support.

For a model with correct training loss but broken generation, compare teacher-forced logits with incremental logits on the *same known token sequence*. Sampling different continuations makes the comparison uninterpretable. Bisect by layer, checking embeddings, logical positions, rotated keys, cache lengths and attention outputs. Only after logits agree should sampling and stop handling be tested. A top-$`p`$ sampler must keep the smallest probability prefix reaching the threshold, including equality at a boundary; an off-by-one comparison can retain one extra token.

Finally test gradients independently of the forward equality. Finite differences of RMSNorm and SwiGLU on small float64 tensors exercise derivations. Autograd checks of tied embeddings verify that both uses reach one parameter. Overfitting one tiny batch exercises the optimization path, but does not prove generalization or correct independent-document masking. These tests answer different questions and should be retained as different assertions.

### Executable decoder identities

```python
# LLM-core derivation checks: nonzero-epsilon RMSNorm and vocabulary support.
def decoder_derivation_checks():
    import numpy as np
    x = np.array([3., 4.]); eps = .5; D = x.size
    r = np.sqrt(x@x/D+eps)
    J = np.eye(D)/r - np.outer(x,x)/(D*r**3)
    def norm(v): return v/np.sqrt(v@v/D+eps)
    h = 1e-5
    numerical = np.column_stack([(norm(x+h*e)-norm(x-h*e))/(2*h) for e in np.eye(D)])
    assert np.max(np.abs(J-numerical)) < 1e-10
    assert np.allclose(J@x, eps*x/r**3)
    assert not np.allclose(norm(x), norm(2*x))
    p = np.array([.2, .3, .5]); hidden = np.array([1., -2.])
    output_grad = np.outer(p-np.array([0.,1.,0.]), hidden)
    assert np.linalg.norm(output_grad[2]) > 0  # no input lookup is needed for this path
    z = np.array([0., 0.]); padded = np.r_[z, np.zeros(2)]
    loss = lambda a: np.log(np.exp(a-a.max()).sum())+a.max()-a[0]
    assert np.isclose(loss(padded)-loss(z), np.log(2))
    print('Decoder: RMSNorm Jacobian error', np.max(np.abs(J-numerical)),
          'unmasked vocabulary-padding loss increase', loss(padded)-loss(z))
decoder_derivation_checks()
```

## Multi-head latent attention, derived

Grouped-query attention shrinks the cache by sharing keys and values among query heads. Multi-head latent attention (MLA), introduced in DeepSeek-V2 and used in DeepSeek-V3 and Kimi K2, shrinks it further by caching a low-dimensional latent from which every head's keys and values are *computed*. It is the main architectural alternative to GQA in 2024–2026 models, and interviews for pretraining roles now expect its algebra.

### The layer

For token $t$ with hidden state $h_t\in\mathbb{R}^d$, MLA computes a key–value latent and a query latent by down-projections,

```math
c_t=W^{DKV}h_t\in\mathbb{R}^{d_c},\qquad c_t^{Q}=W^{DQ}h_t\in\mathbb{R}^{d_c'},
```

and, for each head $i$ with dimension $d_h$, content queries, keys and values by up-projections, $q_{t,i}^{C}=W_i^{UQ}c_t^{Q}$, $k_{t,i}^{C}=W_i^{UK}c_t$ and $v_{t,i}=W_i^{UV}c_t$. Position enters through a separate, small rotary part: each head has a rotary query $`q_{t,i}^{R}=\mathrm{RoPE}_t(W_i^{QR}c_t^{Q})`$ of dimension $d_h^R$, and all heads share one rotary key $`k_t^{R}=\mathrm{RoPE}_t(W^{KR}h_t)`$. Head $i$ uses the concatenations $q_{t,i}=[q_{t,i}^C;q_{t,i}^R]$ and $k_{j,i}=[k_{j,i}^C;k_j^R]$, so its score is

```math
s_{tj,i}=\frac{(q_{t,i}^C)^\top k_{j,i}^C+(q_{t,i}^R)^\top k_j^R}{\sqrt{d_h+d_h^R}}.
```

Only $c_j$ and $k_j^R$ are cached, $d_c+d_h^R$ numbers per token per layer. DeepSeek-V3 uses $n_h=128$ heads of $d_h=128$, $d_c=512$, $d_c'=1536$ and $d_h^R=64$, so it caches 576 numbers per token per layer, against $2n_hd_h=32{,}768$ for full multi-head attention, 57 times fewer. A GQA layer with $g$ key–value heads of dimension $d_h$ caches $2gd_h$; matching 576 requires $g=2.25$, which is the DeepSeek-V2 report's comparison ($d_c=4d_h$ and $d_h^R=d_h/2$ there as well).

### Absorption: attention computed against the latent

At decode time the per-head keys and values never need to be formed. For the content part of the score,

```math
(q_{t,i}^C)^\top k_{j,i}^C=(q_{t,i}^C)^\top W_i^{UK}c_j=\big((W_i^{UK})^\top q_{t,i}^C\big)^\top c_j,
```

so each head maps its query into the latent space once, $\tilde q_{t,i}=(W_i^{UK})^\top q_{t,i}^C\in\mathbb{R}^{d_c}$, and scores it directly against the cached latents. For the values, the head output is $\sum_jp_{tj,i}W_i^{UV}c_j=W_i^{UV}\big(\sum_jp_{tj,i}c_j\big)$, and the output projection's block for head $i$ can absorb the up-projection: $W_i^O W_i^{UV}$ is one $d\times d_c$ matrix computed once. Decode attention is then a multi-query attention in which all 128 heads share one "key" of dimension 576 (latent plus rotary key) and one "value" of dimension 512 (the latent), with per-head query and output maps. The laboratory implements both forms with RoPE and a causal mask and finds them equal to $10^{-15}$.

The cost profile changes with it. If the kernel reuses each cache read across heads, cache traffic per token is $2(d_c+d_h^R)$ bytes in bf16 while the FLOPs are about $2n_h(d_c+d_h^R+d_c)$. The laboratory's count gives about 240 FLOPs per byte of cache for DeepSeek-V3's dimensions, against 1 for multi-head attention and 8 for GQA with 64 query and 8 key–value heads. This estimate counts the cache payload and the arithmetic that uses it. Shared reads raise the arithmetic performed per byte, so whether the kernel is limited by memory or computation depends on the hardware and how effectively the implementation shares those reads. During prefill and training, implementations usually materialise per-head keys and values instead, because forming them once and reusing them for many queries is cheaper than scoring every query in the 576-dimensional latent space.

### Why RoPE forces the decoupled design

If RoPE were applied to the content keys, the score would be $(R_tW_i^{UQ}c_t^Q)^\top R_jW_i^{UK}c_j=(c_t^Q)^\top(W_i^{UQ})^\top R_{j-t}W_i^{UK}c_j$, with the position-dependent rotation $R_{j-t}$ between the two matrices. No single matrix can be absorbed, because it would have to depend on the relative position; caching rotated keys instead would require caching all $n_hd_h$ key coordinates, which defeats the purpose. The laboratory shows the size of the error: with RoPE on content keys, the "absorbed" scores differ from the true ones by up to 10 in its example. The decoupled design keeps all content dimensions position-free, so absorption is exact, and carries position in a separate 64-dimensional rotary component whose key is shared by all heads and cached once. The cost is that relative position information is confined to a low-dimensional subspace, and Chapter 17 discusses the related evidence that models use different RoPE frequencies for positional and semantic roles.

### Expressivity relative to GQA

Any GQA layer can be written as an MLA layer with the same cache: take the latent to be the stacked grouped keys and values, and let each head's up-projection select its group's block. The converse fails, because MLA gives each head its own linear map of the shared latent, so heads that read the same cache can still have different keys. Meng et al. (2025, TransMLA) prove this inclusion and convert GQA checkpoints into MLA form; they report compressing 93 percent of the cache of a Llama-2-7B-based model, a 10.6-fold inference speed-up at 8K context and recovery of benchmark performance after 6 billion tokens of fine-tuning. Two qualifications matter. With RoPE, the GQA-to-MLA rewrite has to be expressed in the absorbed form, because the rotated keys cannot pass through the up-projection; and expressivity at equal cache size is not the same as quality at equal training compute, which is an empirical comparison.

## Why attention logits grow, and the devices that bound them

### The mechanism

For normalised inputs $x_i,x_j$ (pre-norm guarantees bounded norms), the score obeys

```math
|q_i^\top k_j|\le\Vert x_i\Vert\thinspace\Vert x_j\Vert\thinspace\Vert W_Q\Vert\thinspace\Vert W_K\Vert,
```

so unbounded logits require growing spectral norms of the query and key projections. Training pushes them to grow whenever sharper attention lowers the loss, as it does for retrieval and copying heads, because the cross-entropy of a correct, already-winning attention row keeps decreasing as its logit gap grows (the same reason label smoothing exists, Chapter 13). With Adam-type optimisers the update magnitude per entry is roughly fixed by the learning rate, so the norm grows at a rate set by the learning rate rather than by the shrinking gradient. Large logits then make the softmax nearly one-hot, its Jacobian nearly zero for the row's winner and its sensitivity to small changes large near ties, and in bf16 they make probabilities and gradients coarse; Dehghani et al. (2023) observed divergence from attention-logit growth in a 22-billion-parameter vision Transformer, and Wortsman et al. (2023) reproduced the instability in small models trained at high learning rates, together with the divergence of output logits from log-probabilities that the z-loss addresses.

The Kimi K2 report gives a further, optimiser-specific argument. Muon updates each weight matrix by the orthogonalised momentum, whose singular values are all equal, so the update has full effective rank, while Adam's updates tend to have a few dominant directions; the authors hypothesise that full-rank updates make the spectral norms of $W_Q$ and $W_K$ grow more readily, and report that Muon was more prone to logit explosion than AdamW at scale.

### The devices and what each bounds

**Weight decay** pulls norms back toward an equilibrium (Chapter 13 derives the equilibrium for scale-invariant weights); it limits growth but does not impose a bound. **QK-normalisation** applies RMSNorm or LayerNorm with learned gains to queries and keys per head; the score becomes at most $\sqrt{d_h}$ times the product of the gains' magnitudes, so logit growth is transferred to the gains, which grow more slowly and can be decayed. Qwen3, OLMo 2 and Gemma 3 use it. It cannot be applied to MLA in its absorbed form, because the per-head keys are never materialised during decode, which motivated Kimi K2's alternative. **Logit soft-capping** replaces $s$ by $c\tanh(s/c)$ (Gemma 2 used $c=50$ for attention and 30 for the final logits); it bounds the score seen by the softmax, but the pre-cap logits can keep growing and the cap's derivative vanishes for large $s$, so it saturates rather than fixes. **QK-Clip** (Kimi K2) monitors each head's largest pre-softmax score $S^h_{\max}$ in the batch and, when it exceeds a threshold $\tau$, multiplies that head's query and key weights after the optimiser step by $\gamma^{\alpha}$ and $\gamma^{1-\alpha}$ with $\gamma=\tau/S^h_{\max}$, so the bilinear score is scaled by exactly $\gamma$; for MLA the head-specific content parts are each scaled by $\sqrt{\gamma}$, the head-specific rotary query by $\gamma$, and the shared rotary key is left alone. It changes weights, not the forward computation, and is inactive once training is stable. **The z-loss**, $10^{-4}(\log\sum_je^{z_j})^2$ on output logits (PaLM; $10^{-5}$ in OLMo 2), fixes the free additive constant of the softmax, which otherwise drifts.

The laboratory trains a single retrieval head at a deliberately high learning rate of 0.1. Without weight decay, the largest logit reaches about 1,360 and $\Vert W_Q\Vert\Vert W_K\Vert$ about 505; QK-normalisation holds it at 33, QK-Clip with $\tau=10$ at 11.6 (the measured maximum precedes each step's rescaling), and soft-capping at 15 keeps the post-cap scores bounded while the pre-cap maximum reaches 21. With weight decay 0.1 the plain head stays at 11.4 in this small problem, so the toy does not show that decay alone is insufficient at scale; it shows what each device bounds.

## Multi-token prediction

Next-token prediction gives one training signal per position. Multi-token prediction (MTP) adds predictions of further tokens. Gloeckle et al. (2024) attached independent output heads to a shared trunk to predict the next several tokens in parallel. DeepSeek-V3 instead used *sequential* MTP modules that keep the complete causal chain at each prediction depth. Module $k$ combines the representation of token $i$ at depth $k-1$ (the main model's output for $k=1$) with the embedding of the token $i+k$, which at training time is known:

```math
h_i'^{k}=M_k\big[\mathrm{RMSNorm}(h_i^{k-1});\mathrm{RMSNorm}(\mathrm{Emb}(t_{i+k}))\big],\qquad h_{1:T-k}^{k}=\mathrm{TRM}_k(h_{1:T-k}'^{k}),
```

and the shared output head predicts $t_{i+k+1}$ from $h_i^k$. The embedding and output head are shared with the main model, each module adds one Transformer block and a $d\times2d$ projection, and the objective adds $`\mathcal{L}_{\mathrm{MTP}}=\frac{\lambda}{D}\sum_{k=1}^{D}\mathcal{L}_{\mathrm{MTP}}^k`$ to the next-token loss, each $`\mathcal{L}_{\mathrm{MTP}}^k`$ a cross-entropy over the positions that have a target. DeepSeek-V3 used $D=1$, with $\lambda=0.3$ for the first 10 trillion tokens and 0.1 for the remaining 4.8 trillion.

The design choices have reasons that can be checked. Conditioning module $k$ on the true token $t_{i+k}$ makes its prediction of $t_{i+k+1}$ an ordinary next-token problem one step ahead rather than a two-step guess, while the gradient through $h_i^{k-1}$ asks the main model's representation to carry information useful beyond the next token, which is the intended densification of the signal. The prediction at position $i$ may depend on tokens up to $i+k$ and on nothing later; the laboratory checks this for depth 1 by perturbing later tokens (no change, to machine precision) and the token $i+1$ (a change of 4.7 in the logits). At inference the modules can be discarded, leaving an ordinary decoder, or reused as a draft model for speculative decoding (Chapter 44): DeepSeek-V3 reports that the second token predicted by its MTP module was accepted 85 to 90 percent of the time, giving about 1.8 times the tokens per second. Whether MTP improves the main model's quality is an empirical claim of these reports for their scales, not a general theorem.

## Decoder configurations of 2024–2026

The table gives the bf16 cache payload that grows with context length. The 131,072-token column multiplies that payload by 131,072 to compare storage on the same basis. Check the release configuration before using that length with a given checkpoint. Add the occupied sliding-window slots and the fixed recurrent state separately when budgeting serving memory.

| Model | Layers | Attention | KV cache per token | Payload at 131,072 tokens |
|---|---:|---|---:|---:|
| Llama 3 405B | 126 | GQA, 128 query and 8 KV heads of 128 | 504 KiB | 63 GiB |
| Qwen3-235B-A22B | 94 | GQA, 64 query and 4 KV heads of 128, QK-norm | 188 KiB | 23.5 GiB |
| DeepSeek-V3, Kimi K2 | 61 | MLA, $d_c=512$, rotary 64 (128 and 64 heads) | 68.6 KiB | 8.6 GiB |
| gpt-oss-120b | 36 | GQA, 64 query and 8 KV heads of 64, alternating dense and 128-token banded layers, learned sinks | 36 KiB | 4.5 GiB |
| Qwen3-Next-80B-A3B | 48 | 12 gated-attention layers (16 query and 2 KV heads of 256) among 36 Gated DeltaNet layers | 24 KiB | 3.0 GiB |

For example, Qwen3-235B-A22B stores two vectors of 128 bf16 values per KV head. With four KV heads across 94 layers, $2\cdot2\cdot128\cdot4\cdot94=192{,}512$ bytes per token, or 188 KiB. At 131,072 tokens this is 23.5 GiB. The smaller payloads in the table come from fewer KV heads, latent compression, fewer full-attention layers, or a combination. Pre-norm RMSNorm, SwiGLU feed-forward layers and large RoPE bases recur across these releases. Whether the linear projections have biases depends on the model. For instance, gpt-oss sets its attention bias option to true.

Sources for the table are the [Llama 3 technical report](https://arxiv.org/html/2407.21783), the released [Qwen3 configuration](https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/d0aa57e/config.json), [DeepSeek-V3 configuration](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json), [Kimi K2 configuration](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/22bf139/config.json), [gpt-oss configuration](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json), and [Qwen3-Next configuration](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/1f3f9fc/config.json).

Kimi K2 halved DeepSeek-V3's 128 attention heads to 64 because doubling heads gave a validation-loss gain of only about 0.5 to 1.2 percent in their scaling runs while raising long-context inference cost; such reasoning, a measured quality gain set against a measured serving cost, is the form an architecture argument should take.

## A complete implementation

The following dense GQA decoder combines RMSNorm, rotary positions, SwiGLU and a tied vocabulary head. The training method shifts the targets by one token. The generation method takes optional temperature, top-$`k`$ and top-$`p`$ settings. Position IDs can be provided explicitly or inferred from the length of the current cache. Inferred positions apply to contiguous sequences starting at zero.

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
from dataclasses import dataclass

@dataclass
class Config:
    vocab: int = 512; D: int = 128; L: int = 4; H: int = 8; n_kv: int = 2
    F: int = 344; max_seq: int = 256; rope_base: float = 10000.0; eps: float = 1e-6

class RMSNorm(nn.Module):
    def __init__(self, D, eps):
        super().__init__(); self.g = nn.Parameter(torch.ones(D)); self.eps = eps
    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.g

def rope_tables(cfg, device):
    dh = cfg.D // cfg.H
    inv = cfg.rope_base ** (-torch.arange(0, dh, 2, device=device).float() / dh)
    ang = torch.arange(cfg.max_seq, device=device).float()[:, None] * inv[None]
    return torch.cat([ang.cos(), ang.cos()], -1), torch.cat([ang.sin(), ang.sin()], -1)   # (max_seq, dh)

def apply_rope(x, cos, sin, pos):                    # x: (B, h, S, dh); pos: (B, S)
    c, s = cos[pos][:, None], sin[pos][:, None]       # (B, 1, S, dh)
    d = x.shape[-1]
    rot = torch.cat([-x[..., d // 2:], x[..., :d // 2]], -1)
    return x * c + rot * s

class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.H, self.n_kv, self.dh = cfg.H, cfg.n_kv, cfg.D // cfg.H
        self.wq = nn.Linear(cfg.D, cfg.H * self.dh, bias=False)
        self.wkv = nn.Linear(cfg.D, 2 * cfg.n_kv * self.dh, bias=False)
        self.wo = nn.Linear(cfg.H * self.dh, cfg.D, bias=False)
    def forward(self, x, cos, sin, pos, cache=None):
        B, S, _ = x.shape
        q = self.wq(x).view(B, S, self.H, self.dh).transpose(1, 2)
        k, v = self.wkv(x).view(B, S, 2, self.n_kv, self.dh).permute(2, 0, 3, 1, 4)   # each (B, n_kv, S, dh)
        q, k = apply_rope(q, cos, sin, pos), apply_rope(k, cos, sin, pos)            # rotate before caching
        if cache is not None:                          # cache: dict with 'k', 'v' of shape (B, n_kv, T, dh)
            if "k" in cache:
                k = torch.cat([cache["k"], k], 2); v = torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
        T = k.shape[2]
        rep = self.H // self.n_kv                      # repeat each KV head for its query group
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)                         # (B, H, S, T)
        # Query at absolute position T-S+i may see keys 0..T-S+i.
        allowed = torch.ones(S, T, dtype=torch.bool, device=x.device).tril(T - S)
        scores = scores.masked_fill(~allowed, float("-inf"))
        out = torch.softmax(scores.float(), -1).to(q.dtype) @ v
        return self.wo(out.transpose(1, 2).reshape(B, S, -1))

class SwiGLU(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate_up = nn.Linear(cfg.D, 2 * cfg.F, bias=False); self.down = nn.Linear(cfg.F, cfg.D, bias=False)
    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, -1)
        return self.down(F.silu(g) * u)

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n1, self.attn = RMSNorm(cfg.D, cfg.eps), Attention(cfg)
        self.n2, self.mlp = RMSNorm(cfg.D, cfg.eps), SwiGLU(cfg)
    def forward(self, x, cos, sin, pos, cache=None):
        x = x + self.attn(self.n1(x), cos, sin, pos, cache)
        return x + self.mlp(self.n2(x))

class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.D)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.L))
        self.norm = RMSNorm(cfg.D, cfg.eps)
        self.apply(self._init)
        for b in self.blocks:                          # scale residual-branch outputs by 1/sqrt(2L)
            nn.init.normal_(b.attn.wo.weight, std=0.02 / math.sqrt(2 * cfg.L))
            nn.init.normal_(b.mlp.down.weight, std=0.02 / math.sqrt(2 * cfg.L))
        cos, sin = rope_tables(cfg, "cpu")
        self.register_buffer("cos", cos, persistent=False); self.register_buffer("sin", sin, persistent=False)
    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, std=0.02)
    def forward(self, ids, pos=None, caches=None):
        B, S = ids.shape
        if pos is None:
            prefix_len = 0
            if caches and "k" in caches[0]:
                prefix_len = caches[0]["k"].shape[2]
            pos = torch.arange(prefix_len, prefix_len + S, device=ids.device).expand(B, S)
        x = self.emb(ids)
        for i, blk in enumerate(self.blocks):
            x = blk(x, self.cos, self.sin, pos, None if caches is None else caches[i])
        return self.norm(x) @ self.emb.weight.T        # tied language-model head

    def loss(self, ids):
        logits = self(ids[:, :-1])                     # predict token t+1 from tokens <= t
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))

    @torch.no_grad()
    def generate(self, prompt, n_new, temperature=1.0, top_k=None, top_p=None, generator=None):
        if n_new < 0:
            raise ValueError("n_new must be nonnegative")
        if n_new == 0:
            return prompt
        prompt_len = prompt.shape[1]
        if prompt_len == 0 or prompt_len + n_new - 1 > self.cfg.max_seq:
            raise ValueError("the prompt and processed tokens must fit the position table")
        caches = [dict() for _ in self.blocks]
        logits = self(prompt, caches=caches)[:, -1]    # prefill
        out = [prompt]
        for t in range(n_new):
            nxt = sample(logits, temperature, top_k, top_p, generator)
            out.append(nxt)
            if t + 1 < n_new:
                logits = self(nxt, caches=caches)[:, -1]  # predict the next token
        return torch.cat(out, 1)

def sample(logits, temperature=1.0, top_k=None, top_p=None, generator=None):
    if temperature < 0: raise ValueError("temperature must be nonnegative")
    if top_p is not None and not 0 < top_p <= 1: raise ValueError("top_p must be in (0, 1]")
    if temperature == 0: return logits.argmax(-1, keepdim=True)          # greedy
    logits = logits / temperature
    if top_k is not None:
        if not 1 <= top_k <= logits.shape[-1]:
            raise ValueError("top_k must be between 1 and the vocabulary size")
        values, idx = logits.topk(top_k, -1)
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, values)
    if top_p is not None:                              # smallest set with cumulative probability >= top_p
        sorted_logits, idx = logits.sort(-1, descending=True)
        probs = sorted_logits.softmax(-1)
        mass_before = torch.cat([torch.zeros_like(probs[:, :1]), probs.cumsum(-1)[:, :-1]], dim=-1)
        drop = mass_before >= top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)
    return torch.multinomial(logits.softmax(-1), 1, generator=generator)
```

### Tests that catch the usual bugs

```python
torch.manual_seed(0)
cfg = Config()
model = Decoder(cfg)
ids = torch.randint(0, cfg.vocab, (2, 32))

# 1. Initial loss is close to ln V.
initial_loss = model.loss(ids).item()
assert abs(initial_loss - math.log(cfg.vocab)) < .2
print("initial loss", initial_loss, "ln V", math.log(cfg.vocab))

# 2. Causality: changing a future token must not change earlier logits.
ids2 = ids.clone(); ids2[:, 20] = (ids2[:, 20] + 1) % cfg.vocab
l1, l2 = model(ids), model(ids2)
assert torch.allclose(l1[:, :20], l2[:, :20], atol=1e-5)
assert not torch.allclose(l1[:, 20:], l2[:, 20:])
print("no leakage and future-token perturbation checks passed")

# 3. Cached decoding equals full recomputation.
caches = [dict() for _ in model.blocks]
step_logits = [model(ids[:, :16], caches=caches)[:, -1]]
for t in range(16, 32):
    step_logits.append(model(ids[:, t:t + 1], pos=torch.full((2, 1), t), caches=caches)[:, -1])
full = model(ids)
assert torch.allclose(torch.stack(step_logits[:-1], 1), full[:, 15:31], atol=1e-4)
for cut in [0, 1, 7, 16]:
    cache_chunk = [dict() for _ in model.blocks]
    if cut: model(ids[:, :cut], caches=cache_chunk)
    pos_chunk = torch.arange(cut, 32).expand(2, -1)
    chunk_logits = model(ids[:, cut:], pos=pos_chunk, caches=cache_chunk)
    assert torch.allclose(chunk_logits, full[:, cut:], atol=1e-4)
    implicit_cache = [dict() for _ in model.blocks]
    if cut:
        model(ids[:, :cut], caches=implicit_cache)
    implicit_logits = model(ids[:, cut:], caches=implicit_cache)
    torch.testing.assert_close(implicit_logits, full[:, cut:], atol=1e-4, rtol=1e-5)
    assert all(c["k"].shape == (2, cfg.n_kv, 32, cfg.D // cfg.H) for c in implicit_cache)
print("one-token and multi-token cached decoding checks passed")

# 4. Parameter count matches the formula (tied head; no biases).
D, L, H, nkv, Fh, V = cfg.D, cfg.L, cfg.H, cfg.n_kv, cfg.F, cfg.vocab
dh = D // H
formula = L * (2 * D * H * dh + 2 * D * nkv * dh + 3 * D * Fh + 2 * D) + V * D + D
assert sum(p.numel() for p in model.parameters()) == formula
print("params", sum(p.numel() for p in model.parameters()), "formula", formula)

# 5. The model can overfit one small batch (the optimization path works end to end).
opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(300):
    loss = model.loss(ids); opt.zero_grad(); loss.backward(); opt.step()
assert loss.item() < .05
print("loss after overfitting one batch:", loss.item())

# 6. Greedy generation reproduces the memorized continuation.
gen = model.generate(ids[:1, :8], 24, temperature=0)
assert torch.equal(gen[0], ids[0])
print("memorized continuation recovered:", torch.equal(gen[0], ids[0]))
last_pos_model = Decoder(Config(max_seq=8))
prompt = ids[:1, :7]
assert torch.equal(last_pos_model.generate(prompt, 0), prompt)
assert last_pos_model.generate(prompt, 2, temperature=0).shape == (1, 9)

# 7. Top-p keeps the smallest prefix of mass >= p.
lg = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
kept = [sample(lg, top_p=0.75, generator=torch.Generator().manual_seed(i)).item() for i in range(500)]
assert set(kept) == {0, 1}
exact_boundary = torch.log(torch.tensor([[.5, .25, .25]]))
assert all(sample(exact_boundary, top_p=.5).item() == 0 for _ in range(50))
print("top-p support:", sorted(set(kept)))           # tokens 0 and 1 only
tied = torch.zeros(1, 4)
chosen = {sample(tied, top_k=1, generator=torch.Generator().manual_seed(i)).item()
          for i in range(32)}
assert len(chosen) == 1

# 8. Full-model parameter count for a Llama-2-7B-like configuration.
D, L, H, Fh, V = 4096, 32, 32, 11008, 32000
print("7B-class params (untied):", (L * (4 * D * D + 3 * D * Fh + 2 * D) + 2 * V * D + D) / 1e9)
```

The checklist behind these tests generalizes: check the initial loss against $\ln V$; check causality by perturbing a future token; check that cached decoding matches full recomputation, including position IDs; check parameter counts against the formula; overfit a single batch to confirm that gradients reach every parameter; check that greedy decoding is deterministic; and compare against a reference implementation where one exists. Packed sequences additionally need a test that documents in one row do not attend to each other, since an end-of-sequence token alone does not prevent attention across the boundary.

### Laboratory: latent attention, logit growth and multi-token prediction

The block below implements multi-head latent attention with decoupled RoPE in its naive and absorbed forms and checks that they agree, shows the error that RoPE on content keys would cause, and counts cache sizes and decode arithmetic intensity; trains one retrieval head at a high learning rate with no stabiliser, QK-normalisation, QK-Clip and soft-capping, with and without weight decay; checks which tokens a depth-1 multi-token-prediction module can see; and computes the key–value cache per token of the 2024–25 configurations in the table. Every number quoted in the sections above is printed here. Each check uses its own seed and the block takes about 10 seconds on a CPU.

```python
# Decoder theory checks: MLA absorption with decoupled RoPE, attention-logit growth and its
# controls, multi-token-prediction causality, and KV-cache arithmetic for 2024-25 configurations.
import math
import numpy as np
import torch


def p18_rope(x, pos, base=10000.0):
    # rotate-half RoPE on the last dimension; x: (..., T, d), pos: (T,)
    d = x.shape[-1]; half = d // 2
    freqs = base ** (-np.arange(half) * 2.0 / d)
    ang = np.asarray(pos)[:, None] * freqs[None, :]
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


def p18_lab_mla():
    rng = np.random.default_rng(1801)
    d, nh, dh, dc, dcq, dr, T = 64, 4, 16, 24, 32, 8, 10
    h = rng.normal(size=(T, d)); pos = np.arange(T) + 5
    W_dkv, W_dq = rng.normal(size=(dc, d)) / 8, rng.normal(size=(dcq, d)) / 8
    W_uk, W_uv = rng.normal(size=(nh, dh, dc)) / 5, rng.normal(size=(nh, dh, dc)) / 5
    W_uq, W_qr = rng.normal(size=(nh, dh, dcq)) / 5, rng.normal(size=(nh, dr, dcq)) / 5
    W_kr, W_o = rng.normal(size=(dr, d)) / 8, rng.normal(size=(d, nh * dh)) / 8
    c, cq = h @ W_dkv.T, h @ W_dq.T                             # cached latent (T, dc), query latent
    k_r = p18_rope(h @ W_kr.T, pos)                            # shared rotary key (T, dr), cached
    mask = np.tril(np.ones((T, T), bool)); scale = 1 / math.sqrt(dh + dr)
    def softmax(s):
        s = np.where(mask, s, -np.inf); s = s - s.max(-1, keepdims=True); e = np.exp(s); return e / e.sum(-1, keepdims=True)
    heads = []                                                 # naive: materialise per-head keys and values
    for i in range(nh):
        q = np.concatenate([cq @ W_uq[i].T, p18_rope(cq @ W_qr[i].T, pos)], -1)
        k = np.concatenate([c @ W_uk[i].T, k_r], -1); v = c @ W_uv[i].T
        heads.append(softmax(q @ k.T * scale) @ v)
    naive = np.concatenate(heads, -1) @ W_o.T
    absorbed = np.zeros_like(naive)                            # absorbed: attend to the latent itself
    for i in range(nh):
        q_lat = (cq @ W_uq[i].T) @ W_uk[i]                     # W_uk^T q^C, shape (T, dc)
        q_rot = p18_rope(cq @ W_qr[i].T, pos)
        p = softmax((q_lat @ c.T + q_rot @ k_r.T) * scale)
        absorbed += (p @ c) @ (W_o[:, i * dh:(i + 1) * dh] @ W_uv[i]).T   # W_o,i W_uv,i absorbed
    err = np.abs(naive - absorbed).max()
    # RoPE on the content key breaks absorption: the rotation sits between W_uq and W_uk.
    i = 0; qc = cq @ W_uq[i].T
    s_true = p18_rope(qc, pos) @ p18_rope(c @ W_uk[i].T, pos).T
    s_absorbed = (qc @ W_uk[i]) @ c.T
    print(f"A MLA naive vs absorbed: max difference {err:.1e}; RoPE on content keys, absorbed-score error "
          f"{np.abs(s_true - s_absorbed).max():.2f}")
    assert err < 1e-12
    n_h, d_h, d_c, d_r = 128, 128, 512, 64                      # DeepSeek-V3 attention dimensions
    mha, mla = 2 * n_h * d_h, d_c + d_r
    print(f"A cache per token per layer (elements): MHA {mha}, MLA {mla}, ratio {mha / mla:.1f}, "
          f"equivalent GQA groups {mla / (2 * d_h):.2f}")
    flop_mla = n_h * 2 * (d_c + d_r + d_c); bytes_mla = 2 * mla
    flop_gqa = 64 * 2 * (128 + 128); bytes_gqa = 2 * 2 * 8 * 128
    flop_mha = 2 * (128 + 128); bytes_mha = 2 * 2 * 128
    print(f"A decode attention FLOPs per cached byte: MHA {flop_mha / bytes_mha:.1f}, "
          f"GQA 64q/8kv {flop_gqa / bytes_gqa:.1f}, MLA absorbed {flop_mla / bytes_mla:.0f}")


def p18_lab_logit_growth():
    # One attention head must find the key matching a noisy copy in the query; the optimum is
    # infinitely sharp, so the logits grow under a high learning rate unless something bounds them.
    torch.manual_seed(1802)
    gen = torch.Generator().manual_seed(1802)
    d, n, B, steps = 32, 32, 64, 600
    def batch():
        x = torch.randn(B, n, d, generator=gen); x = x / x.pow(2).mean(-1, keepdim=True).sqrt()
        tgt = torch.randint(0, n, (B,), generator=gen)
        q = x[torch.arange(B), tgt] + 0.5 * torch.randn(B, d, generator=gen)
        q = q / q.pow(2).mean(-1, keepdim=True).sqrt()
        return x, q, tgt
    def run(kind, wd, lr=1e-1):
        g = torch.Generator().manual_seed(7)
        Wq = (torch.randn(d, d, generator=g) / math.sqrt(d)).requires_grad_()
        Wk = (torch.randn(d, d, generator=g) / math.sqrt(d)).requires_grad_()
        gq = torch.ones(d, requires_grad=True); gk = torch.ones(d, requires_grad=True)
        params = [Wq, Wk] + ([gq, gk] if kind == "qk-norm" else [])
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        tau, cap = 10.0, 15.0
        for step in range(steps):
            x, qin, tgt = batch()
            q, k = qin @ Wq, x @ Wk
            if kind == "qk-norm":
                q = gq * q / q.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
                k = gk * k / k.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
            s = torch.einsum('bd,bnd->bn', q, k) / math.sqrt(d)
            raw_max = s.abs().max().item()
            if kind == "soft-cap":
                s = cap * torch.tanh(s / cap)
            loss = torch.nn.functional.cross_entropy(s, tgt)
            opt.zero_grad(); loss.backward(); opt.step()
            if kind == "qk-clip" and raw_max > tau:            # rescale both projections by sqrt(gamma)
                with torch.no_grad():
                    gamma = tau / raw_max; Wq.mul_(gamma ** 0.5); Wk.mul_(gamma ** 0.5)
        with torch.no_grad():
            x, qin, tgt = batch(); q, k = qin @ Wq, x @ Wk
            if kind == "qk-norm":
                q = gq * q / q.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
                k = gk * k / k.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
            s = torch.einsum('bd,bnd->bn', q, k) / math.sqrt(d)
            acc = (s.argmax(-1) == tgt).float().mean().item()
        return raw_max, loss.item(), acc, torch.linalg.matrix_norm(Wq, 2).item() * torch.linalg.matrix_norm(Wk, 2).item()
    for wd in (0.0, 0.1):
        for kind in ("plain", "qk-norm", "qk-clip", "soft-cap"):
            m, l, a, sn = run(kind, wd)
            print(f"B weight decay {wd}, {kind:8s}: final max |logit| {m:7.1f}, loss {l:.3f}, "
                  f"retrieval accuracy {a:.2f}, ||Wq||*||Wk|| {sn:6.1f}")


def p18_lab_mtp():
    # DeepSeek-V3-style MTP with depth 1: h'_i = M [RMSNorm(h_i); RMSNorm(Emb(t_{i+1}))], a causal
    # block over positions 1..T-1, shared head predicting t_{i+2}. Check what each prediction may see.
    rng = np.random.default_rng(1803)
    V, d, T = 50, 16, 12
    Emb = rng.normal(size=(V, d)); M = rng.normal(size=(d, 2 * d)) / 4; Head = rng.normal(size=(d, V)) / 4
    Wa = rng.normal(size=(d, d)) / 4
    rms = lambda z: z / np.sqrt((z ** 2).mean(-1, keepdims=True) + 1e-6)
    def main_model(t):                                         # causal: prefix means of embeddings
        e = Emb[t]; return np.cumsum(e, 0) / np.arange(1, len(t) + 1)[:, None]
    def causal_block(z):
        s = z @ Wa @ z.T; s = np.where(np.tril(np.ones(s.shape, bool)), s, -np.inf)
        p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); return z + p @ z
    def mtp_logits(t):
        h = main_model(t)
        hp = np.concatenate([rms(h[:-1]), rms(Emb[t[1:]])], -1) @ M.T   # positions 0..T-2 use t_{i+1}
        return causal_block(hp) @ Head                                    # predicts t_{i+2}
    t = rng.integers(0, V, size=T); base = mtp_logits(t)
    worst_future = 0.
    for i in range(T - 1):
        t2 = t.copy(); t2[i + 2:] = rng.integers(0, V, size=max(0, T - i - 2))
        worst_future = max(worst_future, np.abs(mtp_logits(t2)[i] - base[i]).max())
    t3 = t.copy(); t3[4] = (t3[4] + 1) % V                     # change t_{i+1} for i = 3
    used_next = np.abs(mtp_logits(t3)[3] - base[3]).max()
    print(f"C MTP depth 1: change from tokens after i+1 {worst_future:.1e}; change from token i+1 {used_next:.2f}; "
          f"{base.shape[0]} positions for T = {T}, of which {T - 2} have targets inside the sequence")
    assert worst_future < 1e-12 and used_next > 1e-3


def p18_lab_kv_table():
    cfg = {  # name: (layers with a growing cache, cached elements per token per such layer)
        "Llama 3 405B (GQA 8x128)": (126, 2 * 8 * 128),
        "Qwen3-235B-A22B (GQA 4x128)": (94, 2 * 4 * 128),
        "DeepSeek-V3 / Kimi K2 (MLA 512+64)": (61, 512 + 64),
        "gpt-oss-120b (18 full layers, GQA 8x64)": (18, 2 * 8 * 64),
        "Qwen3-Next-80B (12 attention layers, GQA 2x256)": (12, 2 * 2 * 256),
    }
    for name, (layers, elems) in cfg.items():
        kib = layers * elems * 2 / 1024
        print(f"D {name:48s}: {kib:7.1f} KiB per token in bf16, {kib * 131072 / 2 ** 20:6.2f} GiB at 128K tokens")


for p18_lab in (p18_lab_mla, p18_lab_logit_growth, p18_lab_mtp, p18_lab_kv_table):
    p18_lab()
```

## The block-level explanation an interviewer wants

A strong answer to "walk me through a modern decoder block" covers its structure (pre-norm residual sublayers, RMSNorm, causal self-attention with RoPE on queries and keys, GQA, SwiGLU, final norm, tied or untied head), its shapes and parameter counts ($2D^2+2Dn_{kv}d_h$ for attention, $3DF\approx8D^2$ for the MLP), its training behaviour (identity paths through pre-norm residuals, shifted targets computed in parallel, initial loss near $\ln V$), and its inference behaviour (KV cache of size $2LSn_{kv}d_h$, compute-bound prefill versus bandwidth-bound decode, and why GQA mainly helps decode).

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Research-engineer interviews at large-model labs often ask candidates to implement or debug part of a decoder; the questions below are about the details that make an implementation correct, not only plausible.

**Q1 (math). "Verify that the Llama 2 7B configuration gives 6.74 billion parameters."** With $L=32$, $D=4096$, $n_{kv}=H=32$ (no grouping in the 7B model), $F=11{,}008$, and $V=32{,}000$: attention has $4D^2=67.1$ million parameters per layer, the SwiGLU MLP has $3DF=135.3$ million, and the two RMSNorm weights add $8{,}192$. That is $202.4$ million per layer and $6.476$ billion for 32 layers. The untied input embedding and output head add $2VD=262$ million, and the final norm $4{,}096$, for a total of $6.738$ billion. Note that $F=11{,}008$ is the value $8D/3=10{,}923$ rounded up to a multiple of 256 (Chapter 13, Q8). The same accounting with $n_{kv}=8$ and $L=80$, $D=8192$, $F=28{,}672$ gives the 70B model's 69 billion parameters.

**Q2 (debugging). "You load pretrained weights into your own RoPE implementation and the model outputs gibberish, although shapes match. What is the most likely cause?"** A mismatch between the two common RoPE layouts. The "interleaved" layout rotates adjacent pairs $(x_0,x_1),(x_2,x_3),\dots$, as in the original paper and Meta's reference code; the "rotate-half" layout used by many libraries pairs coordinate $i$ with $i+d_h/2$. Both are valid, but weights trained for one layout give wrong results in the other: the attention pattern changes even though the computation is still a rotation. Conversion between them is a fixed permutation of the rows of $W_Q$ and $W_K$ within each head, which conversion scripts apply. Other causes with the same symptom are a different RoPE base or scaling, positions starting at 1 instead of 0, applying RoPE to values, a wrong RMSNorm $\epsilon$ placement, or a transposed weight matrix in a layer with square shape, which no shape check can catch. The robust test is to compare logits with the reference implementation on the same input, layer by layer.

**Q3 (debugging). "In grouped-query attention you expand keys from 8 to 64 heads with `k.repeat(1, 8, 1, 1)`. Is that right?"** Usually not. With 64 query heads and 8 key–value heads, query heads $8g,\dots,8g+7$ share key–value head $g$ in the standard convention. `repeat` along the head dimension tiles the whole block, producing the order $0,1,\dots,7,0,1,\dots,7,\dots$, so query head 1 is paired with KV head 1 instead of KV head 0. The correct operation is `repeat_interleave(8, dim=1)`, which gives $0,0,\dots,0,1,1,\dots$, or equivalently reshaping queries to $(B,8,8,S,d_h)$ and broadcasting keys of shape $(B,8,1,S,d_h)$, which avoids materializing the copies. The two layouts give the same shapes and the same results when the model is trained from scratch with either one, so the bug appears only when loading weights trained with the other convention, which is exactly when it is hardest to diagnose.

**Q4 (depth). "With a KV cache, at which point is RoPE applied, and what goes wrong with chunked prefill?"** RoPE must be applied to each key using that token's absolute position, before the key is written to the cache; cached keys are then never rotated again. The new query is rotated with its own position, which is the current cache length. Since the score depends only on the difference of positions, this is equivalent to the full forward pass. Common bugs: rotating the cached keys again at every step, or rotating all positions of a decoding step with position 0. With chunked prefill, where a long prompt is processed in chunks, each chunk's queries attend to all cached keys plus a causal mask within the chunk, so the mask must be offset: query $i$ of chunk $c$ (absolute position $p=cC+i$) may attend to keys $0,\dots,p$. Using an ordinary square causal mask for each chunk forgets the earlier chunks entirely. During single-token decoding no mask is needed, because the new token may attend to everything in the cache. The best test is that incremental decoding reproduces the logits of a full forward pass, which the laboratory checks for a small model.

**Q5 (breadth). "Why do modern decoders drop bias terms, and what initialization do they use?"** LLaMA-style models have no biases in linear layers and no bias in RMSNorm. The biases contribute few parameters, removing them showed no quality loss in PaLM, and they were reported to improve training stability at large scale; with normalization before each sublayer, a bias adds little expressive power. Initialization typically draws weights from a normal distribution with a small standard deviation, such as $0.02$ (GPT-2) or $1/\sqrt D$, and scales the output projections of attention and MLP, the layers that write into the residual stream, by an additional factor $1/\sqrt{2L}$, so that the variance of the residual stream grows only by a constant factor over $2L$ sublayers rather than linearly. Embeddings are often initialized with standard deviation one or $0.02$ depending on whether they are multiplied by $\sqrt D$. These choices interact with learning-rate scaling across model sizes, which is the subject of maximal-update parametrization (μP, Chapter 12).

**Q6 (depth). "What is multi-head latent attention, and how does it reduce the KV cache?"** In multi-head latent attention, introduced in DeepSeek-V2 (2024), each token's keys and values are produced from a shared low-dimensional latent vector $c=W_{\text{down}}x$ of dimension $d_c$ (512 in DeepSeek-V2, against $2n_hd_h=32{,}768$ values for full keys and values with 128 heads of dimension 128), and only $c$ is cached. Keys and values for head $i$ are $W_{K,i}c$ and $W_{V,i}c$. At inference, the up-projection of keys can be absorbed into the query projection, since $q_i^\top W_{K,i}c=(W_{K,i}^\top q_i)^\top c$, and the value up-projection can be absorbed into the output projection, so attention is computed directly against the latent cache. RoPE does not commute with this absorption, because the rotation sits between the two matrices, so MLA uses a "decoupled" RoPE: a small extra key component of dimension 64, shared across heads, carries the positional rotation and is cached separately. The cache per token is then $d_c+64=576$ values, comparable to grouped-query attention with very few groups, while quality was reported to match or exceed standard multi-head attention.

**Q7 (math). "Estimate the activation memory of one Transformer layer during training."** Korthikanti et al. (2022) count the tensors saved for the backward pass in a standard layer with 16-bit activations: about $sbh(34+5as/h)$ bytes per layer, where $s$ is the sequence length, $b$ the micro-batch size, $h$ the hidden size, and $a$ the number of heads. The $34sbh$ term covers inputs to linear layers, normalization inputs, dropout masks, and MLP activations; the $5as^2b$ term covers the attention scores, softmax outputs, and dropout masks over the $s\times s$ matrices. For $s=4096$, $b=1$, $h=4096$, and $a=32$, the first term is $0.57$ GB and the second $2.7$ GB per layer, so for 32 layers about 104 GB, beyond a single accelerator. FlashAttention removes most of the quadratic term (Chapter 16, Q13), sequence parallelism splits the remaining activations across tensor-parallel ranks, and selective or full checkpointing trades recomputation for memory (Chapter 40). Models without dropout save the mask terms.

**Q8 (depth). "Prefill and decode have very different performance. Why?"** Prefill processes the whole prompt at once: the linear layers multiply a matrix of $S$ tokens by the weights, so each weight loaded from memory is used $S$ times and the computation is compute-bound for prompts beyond a few hundred tokens. Decoding produces one token per sequence per step: each weight is used once per sequence in the batch, so the arithmetic intensity is about $2B$ FLOPs per weight byte read in bfloat16 terms (two FLOPs per two-byte weight per sequence), and with small batches the step is memory-bound, its time set by reading all weights and the KV cache. A 7B model in bfloat16 reads 13.5 GB of weights per decoding step, so on a device with 2 TB/s of memory bandwidth one step takes at least about 7 ms regardless of batch size up to the point where compute dominates; batching many sequences amortizes the weight reads. This asymmetry drives the design of serving systems: continuous batching, separate prefill and decode stages, speculative decoding, and quantized weights (Chapter 44).

**Q9 (debugging). "Batched generation gives different outputs from single-sequence generation for the shorter prompts in a batch. What do you check?"** Padding. Decoder-only generation appends tokens at the end, so prompts of different lengths must be left-padded, with the attention mask excluding pad tokens and the position indices computed so that each sequence's first real token has position 0; with right padding, new tokens are appended after pad tokens. If positions are not adjusted for left padding, RoPE gives the shorter prompts shifted positions, which changes attention slightly and can change greedy outputs. Even with correct masking, tiny numerical differences arise because batched kernels may reduce in a different order (Chapter 6, Q4), so greedy outputs can diverge after a near-tie between two tokens; this is expected and should be distinguished from a masking bug by checking logits at the first generated position, which should agree to within numerical tolerance.

**Q10 (breadth). "What is the parallel-block formulation used in GPT-J and PaLM?"** Instead of applying attention and then the MLP sequentially, $x+\mathrm{MLP}(N(x+\mathrm{Attn}(N(x))))$, the parallel block computes both from the same normalized input, $x+\mathrm{Attn}(N(x))+\mathrm{MLP}(N(x))$. The input projections of attention and MLP can then be fused into one larger matrix multiplication, and in tensor-parallel training the two sublayers need one all-reduce instead of two. PaLM reported about 15% faster training at large scale with a small quality degradation at 8 billion parameters and none at 62 billion. The trade-off shows how architectural details are often chosen for hardware efficiency, with quality checked at the target scale rather than derived from first principles.

```python
# Checks for the interview answers of this section.
import torch, math
torch.manual_seed(0)

# Q1: Llama 2 7B and 70B parameter counts.
def count(L, D, H, nkv, F, V):
    dh = D // H; per = 2 * D * D + 2 * D * nkv * dh + 3 * D * F + 2 * D
    return L * per + 2 * V * D + D
print(f"Q1 7B: {count(32, 4096, 32, 32, 11008, 32000):,}   70B: {count(80, 8192, 64, 8, 28672, 32000):,}   8D/3 = {8 * 4096 / 3:.0f}")

# Q2: interleaved and rotate-half RoPE agree after permuting coordinates within a head.
dh, S = 8, 5; pos = torch.arange(S, dtype=torch.float32)[:, None]; theta = 10000 ** (-torch.arange(0, dh, 2) / dh); ang = pos * theta
def rope_interleaved(x):
    x1, x2 = x[..., 0::2], x[..., 1::2]; c, s = ang.cos(), ang.sin()
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)
def rope_half(x):
    x1, x2 = x[..., :dh // 2], x[..., dh // 2:]; c, s = ang.cos(), ang.sin()
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)
perm = torch.cat([torch.arange(0, dh, 2), torch.arange(1, dh, 2)])   # interleaved -> half layout
q, k = torch.randn(S, dh), torch.randn(S, dh)
s_int = rope_interleaved(q) @ rope_interleaved(k).T; s_half = rope_half(q[:, perm]) @ rope_half(k[:, perm]).T; s_wrong = rope_half(q) @ rope_half(k).T
print("Q2 scores, interleaved vs permuted rotate-half:", (s_int - s_half).abs().max().item(), " without the permutation:", round((s_int - s_wrong).abs().max().item(), 3))

# Q3: repeat vs repeat_interleave for GQA.
kv = torch.arange(8).view(1, 8, 1, 1).float()
print("Q3 KV head used by query heads 0..9 with repeat:", kv.repeat(1, 8, 1, 1)[0, :10, 0, 0].int().tolist(), " with repeat_interleave:", kv.repeat_interleave(8, 1)[0, :10, 0, 0].int().tolist())

# Q4: a tiny RoPE + GQA decoder: incremental decoding with a KV cache reproduces the full forward pass.
class Tiny(torch.nn.Module):
    def __init__(s, V=50, D=32, H=4, nkv=2, L=2):
        super().__init__(); s.H, s.nkv, s.dh = H, nkv, D // H; s.emb = torch.nn.Embedding(V, D)
        s.layers = torch.nn.ModuleList([torch.nn.ModuleDict(dict(q=torch.nn.Linear(D, D, bias=False), k=torch.nn.Linear(D, nkv * s.dh, bias=False),
                     v=torch.nn.Linear(D, nkv * s.dh, bias=False), o=torch.nn.Linear(D, D, bias=False), up=torch.nn.Linear(D, 2 * D, bias=False), down=torch.nn.Linear(D, D, bias=False))) for _ in range(L)])
        s.head = torch.nn.Linear(D, V, bias=False)
    def rope(s, x, start):
        T = x.shape[-2]; p = torch.arange(start, start + T, dtype=torch.float32)[:, None]; th = 10000 ** (-torch.arange(0, s.dh, 2) / s.dh); a = p * th
        x1, x2 = x[..., 0::2], x[..., 1::2]; return torch.stack([x1 * a.cos() - x2 * a.sin(), x1 * a.sin() + x2 * a.cos()], -1).flatten(-2)
    def forward(s, ids, cache=None):
        B, T = ids.shape; h = s.emb(ids); start = 0 if cache is None or cache[0] is None else cache[0][0].shape[-2]
        new = []
        for i, lyr in enumerate(s.layers):
            x = torch.nn.functional.rms_norm(h, (h.shape[-1],)) if hasattr(torch.nn.functional, 'rms_norm') else h / h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
            q = s.rope(lyr['q'](x).view(B, T, s.H, s.dh).transpose(1, 2), start)
            k = s.rope(lyr['k'](x).view(B, T, s.nkv, s.dh).transpose(1, 2), start); v = lyr['v'](x).view(B, T, s.nkv, s.dh).transpose(1, 2)
            if cache is not None and cache[i] is not None: k = torch.cat([cache[i][0], k], 2); v = torch.cat([cache[i][1], v], 2)
            new.append((k, v)); kk, vv = k.repeat_interleave(s.H // s.nkv, 1), v.repeat_interleave(s.H // s.nkv, 1)
            Sk = kk.shape[-2]; mask = torch.ones(T, Sk, dtype=torch.bool).tril(Sk - T)   # offset causal mask
            att = torch.softmax((q @ kk.transpose(-1, -2) / math.sqrt(s.dh)).masked_fill(~mask, float('-inf')), -1)
            h = h + lyr['o']((att @ vv).transpose(1, 2).reshape(B, T, -1))
            x = h / h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt(); a, b = lyr['up'](x).chunk(2, -1); h = h + lyr['down'](torch.nn.functional.silu(a) * b)
        return s.head(h), new
m = Tiny().eval(); ids = torch.randint(0, 50, (1, 12))
with torch.no_grad():
    full, _ = m(ids)
    logits, cache = m(ids[:, :5], [None, None])            # prefill 5 tokens
    outs = [logits]
    logits, cache = m(ids[:, 5:9], cache); outs.append(logits)   # chunked prefill of 4 tokens
    for t in range(9, 12):
        logits, cache = m(ids[:, t:t + 1], cache); outs.append(logits)   # single-token decoding
print("Q4 max |incremental - full| logits:", (torch.cat(outs, 1) - full).abs().max().item())

# Q7: Korthikanti activation estimate.
s, b, h, a = 4096, 1, 4096, 32
lin, quad = 34 * s * b * h, 5 * a * s * s * b
print(f"Q7 per layer: linear term {lin / 1e9:.2f} GB, attention term {quad / 1e9:.2f} GB, 32 layers {32 * (lin + quad) / 1e9:.0f} GB")

# Q8: memory-bound decode time lower bound for a 7B bf16 model at 2 TB/s.
print(f"Q8 weight bytes {6.74e9 * 2 / 1e9:.1f} GB, minimum step time {6.74e9 * 2 / 2e12 * 1e3:.1f} ms")
```


### Worked chains on 2024–2026 decoder design

**Q11 (math). "Derive the KV cache of multi-head latent attention and show how decode avoids forming keys."** MLA caches the latent $c_j=W^{DKV}h_j$ ($d_c$ numbers) and a shared rotary key ($d_h^R$ numbers), 576 per token per layer in DeepSeek-V3, against $2n_hd_h=32{,}768$ for MHA. For the content score, $(q_i^C)^\top W_i^{UK}c_j=((W_i^{UK})^\top q_i^C)^\top c_j$, so each head projects its query into the latent space and scores the cached latents directly; the value up-projection is absorbed into the output projection because the head output is $W_i^{UV}\sum_jp_jc_j$. The follow-up is why RoPE needs a separate component: a rotation applied to content keys sits between $W_i^{UQ}$ and $W_i^{UK}$ and depends on the relative position, so no fixed matrix can be absorbed; DeepSeek carries position in a 64-dimensional rotary part with one key shared by all heads.

**Q12 (depth). "Why is MLA decode attention less memory-bound than GQA decode?"** In the absorbed form every head reads the same 576-number latent per cached token, so the cache bytes are amortised over all 128 heads: about $2\cdot128\cdot(576+512)$ FLOPs per 1,152 bytes, roughly 240 FLOPs per byte, against 8 for GQA with 64 query heads per 8 KV heads and 1 for MHA. The attention kernel therefore reaches a much higher fraction of peak compute at long contexts, and the cache is also 7 to 57 times smaller. The cost is extra compute per token (each query is projected to 512 dimensions per head) and a more complex kernel.

**Q13 (debugging). "Loss spikes appear late in pretraining; the largest attention logit in a few heads climbs into the hundreds. What do you do?"** The bound $|q^\top k|\le\Vert x\Vert^2\Vert W_Q\Vert\Vert W_K\Vert$ with normalised inputs says the projections' norms are growing. Log the per-head maximum logit and the spectral norms; confirm that the spikes follow the logit growth. Options, in order of intrusiveness: lower the learning rate of the attention projections or increase their weight decay; add QK-normalisation (for GQA or MHA); for MLA, where keys are never materialised at decode, use per-head QK-Clip, rescaling only the offending heads' query and key weights after the step so that the bilinear score is multiplied by $\tau/S_{\max}$. Soft-capping hides the symptom from the softmax but lets the pre-cap logits grow. Verify the fix by re-running from a checkpoint before the spike, since an intervention after divergence confounds recovery with the change.

**Q14 (design). "What does multi-token prediction add to pretraining, and how would you test that it helps?"** DeepSeek-V3's sequential module predicts $t_{i+2}$ from the main model's state at $i$ and the true token $t_{i+1}$, adding a weighted cross-entropy term ($\lambda=0.3$, then 0.1). It densifies the training signal and pressures representations to carry information beyond the next token; it costs one extra Transformer block per depth and is removable at inference, or reusable as a speculative-decoding draft with 85–90 percent acceptance of the second token in their report. A test compares otherwise identical runs with and without the module at two scales, on the main model's next-token loss and downstream tasks, with several seeds at the small scale, and checks the effect on the *main* model only, since the MTP head's own accuracy is not the claim.

**Q15 (breadth). "Walk through what changed in decoder blocks between Llama 2 and the 2025 open models."** Attention: GQA became universal and was pushed further (4 KV heads in Qwen3-235B), or replaced by latent attention (DeepSeek-V3, Kimi K2), interleaved with sliding-window layers (gpt-oss, Gemma 3) or with linear-recurrent layers (Qwen3-Next); per-token cache fell by up to 20 times relative to Llama 3. Stability: QK-normalisation (Qwen3, OLMo 2, Gemma 3), QK-Clip for Muon with MLA (Kimi K2), learned sinks (gpt-oss), output gates on attention (Qwen3-Next), z-loss. Feed-forward: SwiGLU experts in fine-grained MoE layers with a few dense layers at the bottom. Objectives: multi-token prediction (DeepSeek-V3, Qwen3-Next). Positions: larger RoPE bases and YaRN-style extension (Chapter 17). Pre-norm RMSNorm and untied embeddings recur at large scale. Projection biases vary by model, and the experts dominate the parameter count in several of these MoE decoders.

## Exercises

**Exercise 18.1.** For a model with 80 layers, $D=8192$, 64 query heads, 8 KV heads ($d_h=128$), compute the KV cache per token and for a 32,768-token sequence in bf16.

*Solution.* Per token: $2\cdot80\cdot8\cdot128\cdot2$ bytes $=327{,}680$ bytes $=320$ KiB. For 32,768 tokens: 10 GiB. With full multi-head attention (64 KV heads), 80 GiB.

**Exercise 18.2.** Derive $F=\frac83D$ for SwiGLU to match a 4× GELU MLP, and compute $F$ for $D=5120$ rounded up to a multiple of 256.

*Solution.* $3DF=8D^2$ gives $F=\frac83D$. For $D=5120$, $13{,}653.3$, rounded up to 13,824.

**Exercise 18.3.** Why is decode memory-bound even at batch size 64, while prefill of a 2,048-token prompt is compute-bound?

*Solution.* Prefill multiplies $2048\times D$ activations by each weight matrix, so each weight is reused 2,048 times per load. Decode reuses each weight only 64 times (once per sequence), and each sequence's KV cache is read for a single query, about one FLOP per byte; GPU compute-to-bandwidth ratios exceed 100 FLOPs per byte.

**Exercise 18.4.** A model's initial loss is 0.3 with a vocabulary of 50,000. What bugs would you suspect?

*Solution.* The model can see its targets: the shift is missing (inputs and targets aligned) or the causal mask is absent or wrong. Alternatively the loss ignores most positions (mask bug) or the data are degenerate (all padding). The expected value is about $\ln50000\approx10.8$.

**Exercise 18.5.** Show that top-$`p`$ with the rule "drop a token if the cumulative mass of strictly more probable tokens already exceeds $p$" keeps the smallest set with mass at least $p$.

*Solution.* In sorted order, token $i$ is kept iff $\sum_{j< i}p_j\le p$. The kept prefix ends at the first index where the cumulative sum including it reaches or exceeds $p$, so the kept mass is at least $p$, and removing its last element would leave mass below $p$ (unless ties at the boundary).


**Exercise 18.6.** Show that any GQA layer with $g$ key–value heads of dimension $d_h$ can be written as an MLA layer with $d_c=2gd_h$ and no rotary component, ignoring RoPE.

*Solution.* Let $c_j=[K_j;V_j]$ be the stacked grouped keys and values, a linear function of $h_j$, so $W^{DKV}$ stacks $W_K$ and $W_V$. For query head $i$ in group $\gamma(i)$, let $W_i^{UK}$ select the block $K_{j,\gamma(i)}$ and $W_i^{UV}$ the block $V_{j,\gamma(i)}$. The scores and outputs are unchanged and the cache size is $2gd_h$.

**Exercise 18.7.** With QK-Clip and $\alpha=\frac12$, a head's maximum logit in a batch is 150 and $\tau=100$. By what factors are $W_Q$ and $W_K$ multiplied, and what is the new maximum logit on the same batch?

*Solution.* $\gamma=100/150=2/3$; each matrix is multiplied by $\sqrt{2/3}\approx0.816$. The score is bilinear, so every score in that head, including the maximum, is multiplied by $2/3$, giving 100.

**Exercise 18.8.** Compute the bf16 KV cache per token of a 61-layer MLA model with $d_c=512$ and $d_h^R=64$, and the GQA configuration with $d_h=128$ and the same number of layers that would match it.

*Solution.* $61\cdot576\cdot2=70{,}272$ bytes, 68.6 KiB. GQA caches $2gd_h$ per layer, so $g=576/256=2.25$ key–value heads, which is not an integer; the nearest configurations, 2 or 3 KV heads, cache 61 or 91.5 KiB.

**Exercise 18.9.** In sequential MTP with depth $D=2$ and an input of $T$ tokens, which tokens can the depth-2 prediction at position $i$ depend on, and what does it predict?

*Solution.* Module 2 combines the depth-1 representation at $i$ (which depends on tokens up to $i+1$) with $\mathrm{Emb}(t_{i+2})$, and its block is causal over positions, so the prediction depends on tokens up to $i+2$ and predicts $t_{i+3}$.

## Fundamentals and follow-up

### Residual dimensions in a decoder

**Fundamentals.** A batch contains 2 sequences of 5 tokens, and each token state has 4 features. What shape must the decoder branch return for a plain elementwise residual addition?

**Follow-up.** An MLP branch uses two bias-free matrices, one from width 4 to width 12 and one back to width 4. Count its weight parameters and explain the purpose of the second projection.

### Worked solutions

**Fundamentals.** It must return shape $(2,5,4)$, so each feature of each token in each example can be added to its corresponding input.

**Follow-up.** Each matrix has $4\cdot12=48$ entries, giving 96 parameters. The first map gives the nonlinearity 12 intermediate features per token. The second combines them into four output features per token, the width required by the residual stream.

## Further reading

Current course PDFs (verified 1 November 2026): [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Foundations of Large Language Models* ([B09](source:B09)) covers decoder architectures, KV caching, and inference. Primary sources: Shazeer, "GLU variants improve Transformer" (2020); Zhang and Sennrich (2019) for RMSNorm; Shazeer, "Fast transformer decoding: one write-head is all you need" (2019) for MQA; Ainslie et al., "GQA" (2023); Touvron et al., "Llama 2" (2023) for a complete public configuration; DeepSeek-AI, "DeepSeek-V2" (2024) for multi-head latent attention; Xiong et al., "On layer normalization in the Transformer architecture" (2020) for pre-norm; Wortsman et al., "Small-scale proxies for large-scale Transformer training instabilities" (2023) for QK-norm and z-loss. Karpathy's nanoGPT and the Llama reference implementation are useful readable codebases. For the 2024–2026 sections: DeepSeek-AI, "DeepSeek-V2" (2024) and "DeepSeek-V3 technical report" (2024) for MLA, decoupled RoPE and multi-token prediction; Meng et al., "TransMLA" (2025); Gloeckle et al., "Better & faster large language models via multi-token prediction" (2024); Dehghani et al., "Scaling vision transformers to 22 billion parameters" (2023) and Wortsman et al., "Small-scale proxies for large-scale Transformer training instabilities" (2023) on logit growth; Kimi Team, "Kimi K2" (2025) for MuonClip and QK-Clip; Gemma Team, "Gemma 2" (2024) for soft-capping; Team OLMo, "2 OLMo 2 Furious" (2024); Grattafiori et al., "The Llama 3 herd of models" (2024); Qwen Team, "Qwen3 technical report" (2025); OpenAI, "gpt-oss-120b and gpt-oss-20b model card" (2025); the Qwen3-Next model card (2025).
