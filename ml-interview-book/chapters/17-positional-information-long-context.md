# Positional information and long context

The same word can play a different role depending on where it appears. In “dog bites man” and “man bites dog”, the vocabulary is the same. The order tells us who was bitten. A layer that applies the same lookup to every token will move its outputs along with the tokens when their order is swapped, unless something in the lookup depends on the positions. If a reader sees only the unordered collection of output vectors, that collection cannot tell the two sentences apart.

## The problem

There are several ways to let position affect that lookup. A token can carry its position in its input vector. The score for comparing two tokens can depend on their distance. A causal mask can restrict a token to the prefix available at that position. For any proposed method, ask what happens to the score when both tokens move together, and what the model does at positions or distances it did not see during training.

## Absolute position embeddings

### Learned absolute embeddings

The simplest scheme learns a vector $p_i\in\mathbb{R}^D$ for each position $i< L_{\max}$ and adds it to the token embedding: $x_i=e_{t_i}+p_i$. BERT and GPT-2 used this. It is flexible and works well within the trained range, but positions beyond $L_{\max}$ have no embedding at all, and rarely seen late positions are poorly trained.

To see how adding a position vector changes the attention score, use column vectors and write $e_i$ for the embedding of the token at position $i$. Use $W_Q$ and $W_K$ for the matrices mapping an input column into a query and a key, respectively. Their outputs have the same size, so the unscaled score is $[W_Q(e_i+p_i)]^\top[W_K(e_j+p_j)]$. Define $M=W_Q^\top W_K$. Distributing the two sums gives

```math
(e_i+p_i)^\top M(e_j+p_j)=e_i^\top Me_j+e_i^\top Mp_j+p_i^\top Me_j+p_i^\top Mp_j.
```

The first term compares content. The middle two mix content with position. The last uses positions alone. The model can learn patterns related to distance from these terms, but the formula itself does not require the score to stay fixed if both tokens move together. In particular, even if the last term depends only on the offset, the mixed terms can still change with absolute position.

### Sinusoidal encodings

The original Transformer used fixed encodings, for an even embedding width $D$ and pair index $k=0,\ldots,D/2-1$,

```math
\mathrm{PE}(p,2k)=\sin(\omega_kp),\qquad\mathrm{PE}(p,2k+1)=\cos(\omega_kp),\qquad\omega_k=10000^{-2k/D}.
```

Each pair of coordinates is a point rotating on a circle at frequency $\omega_k$, and the frequencies form a geometric sequence from 1 radian per position (wavelength $2\pi$) down to $10000^{-1+2/D}$, whose wavelength approaches $2\pi\cdot 10000$ positions as the width grows. Low-index pairs change quickly and resolve nearby positions; high-index pairs change slowly and encode coarse position, like the hands of a clock running at many speeds, or a continuous analogue of a binary counter.

**Relative shifts are linear maps.** By the angle-addition formulas,

```math
\begin{bmatrix}\sin(\omega(p+k))\\\cos(\omega(p+k))\end{bmatrix}=\begin{bmatrix}\cos\omega k&\sin\omega k\\-\sin\omega k&\cos\omega k\end{bmatrix}\begin{bmatrix}\sin\omega p\\\cos\omega p\end{bmatrix},
```

so $\mathrm{PE}(p+k)=R_k\thinspace \mathrm{PE}(p)$ for a block-diagonal rotation $R_k$ that depends only on the offset $k$. Vaswani et al. argued this lets the model attend by relative position through linear operations. It also follows that $\mathrm{PE}(p)^\top\mathrm{PE}(p+\delta)=\sum_{k=0}^{D/2-1}\cos(\omega_k\delta)$ depends only on the offset $\delta$. Each sine and cosine pair contributes one term because $\sin a\sin b+\cos a\cos b=\cos(a-b)$. But the encoding is still added to content and then passed through separate projections $W_Q$ and $W_K$, so the score is not a function of $i-j$ alone; sinusoidal encodings are absolute encodings with a convenient structure, and in practice they extrapolate poorly beyond the trained length.

The rotation and dot-product identities use complete sine/cosine pairs. If a table has odd width, it can truncate the last pair and keep only its sine coordinate. That table is still a valid fixed encoding, but the unpaired coordinate contributes $\sin(\omega p)\sin(\omega(p+\delta))$ without its matching cosine term. Its contribution can depend on the absolute position. The lab tests the truncated shape and uses even width for the relative-shift check.

## Relative position methods

### Relative position representations and biases

Shaw, Uszkoreit, and Vaswani (2018) added learned vectors that depend on the clipped offset $j-i$ to the keys (and values) inside attention. Transformer-XL (below) decomposed the score into content and position terms with relative sinusoidal encodings and learned global biases. T5 adds a learned scalar bias to the score. For head $h$, let $q_i$ be the query at position $i$, $k_j$ the key at position $j$, and $d$ the width of those vectors. The head looks up its bias $b_h$ using a bucket determined by the offset $j-i$,

```math
S_{ij}=\frac{q_i^\top k_j}{\sqrt{d}}+b_{h}\big(\mathrm{bucket}(j-i)\big),
```

where the bucket assignment uses exact distances near zero and wider ranges farther away. Distances beyond a maximum share one bucket in each represented direction. With the query and key vectors held fixed, translating both position indices by the same amount leaves a relative score unchanged. The attention output has the same symmetry when the set of permitted keys translates with the indices. This matches the intuition that a phrase means the same thing wherever it appears, and helps generalization across positions, although in a causal model absolute position still leaks through the mask (the number of visible tokens) and through attention sinks.

### Trace a clipped offset through keys and values

In [Shaw et al.'s relative attention](https://aclanthology.org/N18-2074.pdf#page=2), let $q_i$ be a query at position $i$, and let $k_j$ and $v_j$ be the key and value at a permitted position $j$. For this example they all have width $d$. Choose a maximum represented distance $K$ and compute $r_{ij}=\max(-K,\min(K,j-i))$. Each offset $r$ has a learned key vector $a^K_r$ and a separate learned value vector $a^V_r$. The score $s_{ij}$, normalized attention weight $\alpha_{ij}$, and output $y_i$ are

```math
s_{ij}=\frac{q_i^\top(k_j+a^K_{r_{ij}})}{\sqrt d},\qquad
\alpha_{ij}=\frac{\exp(s_{ij})}{\sum_{t}\exp(s_{it})},\qquad
y_i=\sum_j\alpha_{ij}(v_j+a^V_{r_{ij}}).
```

Both sums run over the permitted keys. The key-side vector changes how much attention a position gets. The value-side vector changes what that position contributes after its weight has been chosen.

Take $d=1$, $K=2$, and a query of 1 at position 3. Let its permitted keys be at positions 0 and 2, both with key value 0 and with attention values 2 and 4 respectively. Their raw offsets are $-3$ and $-1$, which clip to $-2$ and $-1$. If the learned key offsets are $\ln 3$ and 0, the exponentiated scores are 3 and 1, giving weights $3/4$ and $1/4$. The weighted average of the original values is $(3/4)2+(1/4)4=2.5$. With learned value offsets of $+1$ and $-1$, the values entering the average are both 3 and the output is 3. Moving all positions forward by 10 leaves the offsets and the result unchanged. Moving only the first key one step farther back leaves its clipped offset at $-2$. In that case the positional contribution stays the same even if its content changes.

### Rotary position embeddings (RoPE)

RoPE (Su et al., 2021) is used by most current open language models. It encodes position by rotating queries and keys, so that their dot product depends only on content and relative position.

**Two dimensions.** Identify a 2D vector with a complex number, $q\leftrightarrow q_1+iq_2$. Multiplying by $e^{i\theta}$ rotates it by angle $\theta$. Define the rotated query and key at positions $m$ and $n$ as

```math
\tilde q_m=q\thinspace e^{im\omega},\qquad\tilde k_n=k\thinspace e^{in\omega}.
```

The real dot product of two 2D vectors $a,b$ is $\mathrm{Re}(a\bar b)$, where the bar denotes complex conjugation. Therefore

```math
\langle\tilde q_m,\tilde k_n\rangle=\mathrm{Re}\big(q\thinspace e^{im\omega}\thinspace \overline{k\thinspace e^{in\omega}}\big)=\mathrm{Re}\big(q\bar k\thinspace e^{i(m-n)\omega}\big),
```

which depends on positions only through $m-n$. In real coordinates, $\tilde q_m=R(m\omega)q$ with the rotation matrix $`R(\theta)=\begin{bmatrix}\cos\theta&-\sin\theta\cr \sin\theta&\cos\theta\end{bmatrix}`$, and $\tilde q_m^\top\tilde k_n=q^\top R(m\omega)^\top R(n\omega)k=q^\top R((n-m)\omega)k$, because rotations compose by adding angles and $R(\theta)^\top=R(-\theta)$.

**Example.** In one rotation plane, let both input vectors be $(1,0)^\top$ and take $\omega=\pi/2$ radians per position. Put the query at position 1 and the key at position 0. After rotation they are $(0,1)^\top$ and $(1,0)^\top$, so their dot product is zero. Move both forward by one position. They become $(-1,0)^\top$ and $(0,1)^\top$, with dot product still zero. If instead only the query moves from position 1 to 2 while the key stays at 0, the dot product becomes $-1$. Moving both together preserves the offset. Moving just one changes it. This calculation holds the unrotated query and key fixed; in a deep model those vectors can themselves depend on the surrounding tokens.

**Many dimensions.** Split the head dimension $d$ into $d/2$ pairs and rotate pair $k$ by angle $p\thinspace \theta_k$ with frequencies

```math
\theta_k=b^{-2k/d},\qquad k=0,\ldots,d/2-1,\qquad b=10{,}000\text{ by default}.
```

The full rotation $R_p$ is block-diagonal, and the score becomes

```math
\tilde q_m^\top\tilde k_n=q^\top R_{n-m}k=\sum_k\mathrm{Re}\big(q^{(k)}\overline{k^{(k)}}e^{i(m-n)\theta_k}\big),
```

a sum over frequency bands, each modulated by the relative offset. Multiple frequencies matter for the same reason as in sinusoidal encodings: a single frequency is periodic and cannot distinguish offsets differing by its period, while a geometric range of frequencies resolves both short and long offsets.

**Properties.** RoPE has no learned positional parameters. It is applied to queries and keys after their projections, in every layer, and not to values: values carry content to be aggregated, and rotating them would make the output depend on the absolute position of the attended token. Because rotations preserve norms, RoPE does not change the magnitude of queries and keys. Su et al. motivate a distance-decay tendency through a multi-frequency analysis. RoPE does not guarantee monotonic decay of every fixed-content score: a vector supported on one rotation plane produces a periodic score. RoPE works with KV caching, since each key is rotated once by its own position and stored.

**Implementation.** Two layouts exist: rotating adjacent pairs $(x_0,x_1),(x_2,x_3),\ldots$ (the original "interleaved" form), or pairing the first half of the dimensions with the second half, $(x_k,x_{k+d/2})$, as GPT-NeoX and Llama implementations do with a `rotate_half` function. They are equivalent up to a fixed permutation of the dimensions of $W_Q$ and $W_K$, but checkpoints are not interchangeable between them without permuting weights, a frequent porting bug.

**What changes beyond the trained length.** In a training sequence of length $L_{\rm train}$, the largest possible position difference is $L_{\rm train}-1$. Pair $k$ therefore sees phase differences that are integer multiples of $\theta_k$ up to that distance. A high frequency may wrap around its circle many times. The sampled angles are still discrete, and seeing many angles in each plane tells us little about new combinations across planes. A slow frequency may cover just a small arc. For $b=10{,}000$ and $d=128$, the slowest pair has wavelength $2\pi\cdot10{,}000^{126/128}\approx54{,}410$ positions. A 4,096-token training sequence spans about $4{,}095/54{,}410\approx 0.075$ turns in that plane. An offset of 16,000 spans about $0.294$ turns, far outside that training arc. This calculation describes a change in the positional inputs. To measure its effect on the model, test both next-token prediction and tasks that require retrieving or combining distant evidence.

### ALiBi

Attention with linear biases (Press, Smith, and Lewis, 2022) uses no positional embeddings and instead adds a fixed linear penalty to causal attention scores:

```math
S_{ij}=\frac{q_i^\top k_j}{\sqrt d}-m_h\thinspace (i-j),\qquad j\le i,
```

with a head-specific slope $m_h$, a geometric sequence such as $m_h=2^{-8h/H}$ for $h=1,\ldots,H$. Distant tokens are penalized linearly; different slopes give heads different effective ranges, from very local (steep slope) to nearly global (shallow slope). For a fixed query and fixed content scores, a key that is $r$ tokens farther away loses $m_h r$ points from its logit. Its relative softmax weight is multiplied by $e^{-m_h r}$. For example, with $m_h=0.1$, keys at distances 1, 10 and 100 receive penalties of $0.1$, $1$ and $10$. If all three content scores are equal, the key at distance 100 gets $e^{-9}$ times the weight of the key at distance 10: their logits differ by $-10-(-1)=-9$, and the softmax denominator cancels in the ratio. An extra nine points of content score would bring them to a tie. The same linear formula applies to offsets beyond training. The [ALiBi paper](https://arxiv.org/abs/2108.12409) reports favorable perplexity on its length-extrapolation benchmarks. Perplexity alone leaves open whether the model uses distant evidence on a specific task.

### No positional encoding

A causal mask exposes longer prefixes to later positions, even without position embeddings. That can supply a position signal if the prefix includes a recognizable beginning-of-sequence token. As a simple construction, give that token a scalar value of one and all other tokens a value of zero. If all allowed scores are zero, position $i$ (counting from zero) averages $i+1$ values and produces $1/(i+1)$. Later layers can use that changing result. With identical values everywhere, uniform attention gives the same average at every position, so merely having more visible keys is insufficient. Decoder-only models without explicit position embeddings performed competitively on some length-generalization tasks in the [NoPE comparison by Kazemnejad et al.](https://arxiv.org/abs/2305.19466).

## Extending the context window

A model trained with context $L_{\text{train}}$ often needs to handle $L>L_{\text{train}}$. Retraining from scratch at the longer length is expensive because attention cost grows quadratically and long documents are scarce. Context-extension methods modify the positional scheme and then fine-tune briefly on long sequences.

### Position interpolation

[Position interpolation](https://arxiv.org/abs/2306.15595) rescales the input coordinates used by RoPE. To extend from $L_{\text{train}}$ to $L$ tokens, set $s=L/L_{\text{train}}$ and use $p'=p/s$. Replacing $p$ by $p/s$ in the angle $p\omega$ has the same effect as replacing the frequency $\omega$ by $\omega/s$. Neighbouring tokens now have coordinates that differ by $1/s$, which reduces how much their rotations differ.

With zero-based positions the last extended coordinate maps to $(L-1)/s=L_{\text{train}}-1/s$. It lies below $L_{\text{train}}$ and can sit slightly beyond the last trained coordinate $L_{\text{train}}-1$. If both discrete endpoints must coincide, use the scale $(L-1)/(L_{\text{train}}-1)$ for $L_{\text{train}}>1$. The intermediate coordinates can still be fractional, and the longer attention rows still contain more keys. Chen et al. extended Llama models from 2,048 to 32,768 tokens using about 1,000 fine-tuning steps.

### NTK-aware and frequency-dependent scaling

The observation behind "NTK-aware" scaling is that interpolation is needed only for low-frequency pairs (whose circles were not completed in training), while high-frequency pairs should be left alone to preserve local resolution. Changing the base of the frequency sequence does this: replace $b$ by

```math
b'=b\cdot s^{d/(d-2)}.
```

The highest frequency, $\theta_0=b^0=1$, is unchanged, while the lowest, $\theta_{d/2-1}=b^{-(d-2)/d}$, becomes $b'^{-(d-2)/d}=b^{-(d-2)/d}/s$, exactly the interpolated value; frequencies in between are scaled by intermediate factors, geometrically. This works reasonably even without fine-tuning. The name refers to neural-tangent-kernel arguments about learning high-frequency components, though the method is a heuristic.

### YaRN

YaRN (Peng et al., 2023) makes the frequency treatment explicit. Each RoPE pair is classified by how many full rotations its wavelength completes within $L_{\text{train}}$: pairs with many rotations are left unscaled (extrapolated), pairs with fewer than one rotation are fully interpolated (divided by $s$), and pairs in between are blended by a linear ramp. It also multiplies attention logits by a temperature factor, approximately $(0.1\ln s+1)^2$ applied as scaling of queries and keys by $0.1\ln s+1$, compensating for the increased entropy of attention over a longer context. YaRN extends context with far fewer fine-tuning tokens than position interpolation and became a common choice. Further refinements (LongRoPE) search per-dimension scales. The precise formulas differ across implementations, so for an interview the conceptual point matters most: low frequencies need interpolation, high frequencies need preservation, and attention sharpness must be adjusted for length.

### Why fine-tuning is still needed

Even with in-distribution positions, a model trained only on 4,096-token sequences has never learned to use information 30,000 tokens away: its attention patterns, retrieval behaviour, and the statistics of long documents are all new. Context extension therefore includes continued training on long documents (often upsampled books, code repositories, and synthetic long-range tasks), progressively increasing the length, and adjusting the RoPE base during pretraining itself (several models raise $b$ to 500,000 or more for long-context training).

## The several limits on long context

"Context length" conflates distinct limits, and an interview answer should separate them.

**Positional generalization.** Can the positional scheme represent the positions and offsets? Addressed by the methods above.

**Compute.** Attention FLOPs grow as $S^2$; at 128,000 tokens attention dominates the cost of every layer (Chapter 16). Prefill of a long prompt is expensive, and training on long sequences requires context parallelism (Chapter 42).

**Memory.** The KV cache grows linearly with context: $2\cdot L_{\text{layers}}\cdot S\cdot n_{kv}\cdot d_h$ values per sequence. For a model with 80 layers, 8 KV heads of dimension 128, and 128,000 tokens in bf16, that is $2\cdot80\cdot128000\cdot8\cdot128\cdot2$ bytes $\approx42$ GB per sequence, which is why grouped-query attention, KV quantization, and paged caches matter (Chapters 18 and 44).

**Effective use.** A model may accept long inputs without using them well. Models retrieve information at the beginning and end of the context more reliably than in the middle ("lost in the middle"; Liu et al., 2024). Needle-in-a-haystack tests check simple retrieval of an inserted fact at varying depths; harder benchmarks (multi-hop retrieval, aggregation over many facts, long-document question answering) reveal that effective context is often much shorter than the advertised window.

**Data.** Long-range dependencies are rare in most training text, so learning to use them requires deliberately constructed long-context data.

## Position indices in practice

In batched inference, left padding puts the last real token of each prompt in the same column. A practical way to assign positions is to cumulatively sum the binary attention mask along each row and subtract one. For example, the mask $[0,0,1,1,1]$ assigns positions $0,1,2$ to the real tokens. Give padding positions a legal placeholder ID if the implementation still indexes a position table for them, and mask those keys out of attention. Assigning column indices to real tokens instead would shift all IDs by the padding length. That changes learned absolute position embeddings. Pure RoPE scores are unchanged by a common shift of all participating query and key positions, but will change if cached keys and new queries use different origins.

When several documents share a row, their attention mask needs to isolate the documents. Restarting positions at each document is convenient under this mask. During generation, advance each sequence's logical position as it gains tokens. Cache-slot indices can wrap or be reused, and a sliding window can retain a fixed number of keys as the sequence grows. Beam search and speculative decoding also need to track the logical position of each branch.

## Transformer-XL: recurrence across segments

Training a Transformer on a long document by cutting it into fixed-length segments and processing each independently causes context fragmentation: the first tokens of each segment have almost no context, and no information flows between segments. Transformer-XL (Dai et al., 2019) adds segment-level recurrence. When processing segment $\tau$, each layer's keys and values are computed from the concatenation of the current segment's hidden states and the cached hidden states of the previous segment, with the cache detached from the computation graph:

```math
\tilde h^{(l-1)}_\tau=\big[\mathrm{sg}(h^{(l-1)}_{\tau-1})\thinspace ;\thinspace h^{(l-1)}_\tau\big],\qquad q=h^{(l-1)}_\tau W_Q,\quad k=\tilde h^{(l-1)}_\tau W_K,\quad v=\tilde h^{(l-1)}_\tau W_V,
```

where $\mathrm{sg}$ is stop-gradient. Queries come only from the current segment. Because each layer reaches one segment further back than the layer below, the effective dependency length grows linearly with depth, about $L\cdot N$ for $L$ layers and segment length $N$, while training memory stays bounded by one segment plus one cache. The stop-gradient is what keeps training memory bounded; without it, backpropagation would extend through all previous segments.

If absolute position indices restart in each segment, token 5 in the previous segment and token 5 in the current segment have the same position label. The attention layer needs to tell how far back a cached token occurred. Transformer-XL adds relative position directly to the score. In column-vector notation, let $q_i$ be the content query at position $i$, $k_j$ the content key at position $j$, and $r_{i-j}$ a projected sinusoidal vector for their offset. Let $u$ and $v$ be learned vectors shared across query positions. Before scaling by the square root of the head dimension, the score is

```math
q_i^\top k_j+q_i^\top r_{i-j}+u^\top k_j+v^\top r_{i-j}.
```

The first term matches content. The second lets the query prefer particular distances. The third is a query-independent preference for key content, and the fourth is a query-independent preference for distances. Shifting both indices by the same amount preserves $i-j$.

For example, split a document into four-token segments with positions $0$–$`3`$ and $4$–$`7`$. In an isolated segment, the query at position 4 can see only itself. With the previous segment in memory, it can also see positions 0 through 3, at distances 4 through 1. Its attention can use those states without sending a gradient into their original computation. The current segment still produces parameter gradients for the projections applied to the cached states, because those projections run in the current graph.

For $N$ current queries and up to $M$ remembered states, a layer computes up to $N(M+N)$ query-key scores before skipping masked entries. The cached hidden states cost $M$ vectors per layer. A training batch must carry each cache forward only to the next segment of the same stream and reset it at an independent document boundary. Otherwise the first tokens of one document can use hidden states from another. At evaluation the cache is still carried forward, and there is no backward graph to detach. Once an old token leaves the cache, the layer cannot directly address it. Information from it may survive in newer contextual states that attended to it earlier. Transformer-XL caches hidden states during training and applies key and value projections to those states when they are used. Standard incremental inference caches already projected keys and values to avoid those repeated projections. Compressive Transformers also preserve an additional, compressed record of older states.

## Sparse and local attention

Restricting the attention pattern reduces cost below $O(S^2)$. Sliding-window attention lets each token attend only to the previous $w$ tokens, costing $O(Sw)$; stacking $L$ layers gives a receptive field of $Lw$, analogous to stacked convolutions. Longformer combines local windows with a few global tokens that attend to and from everything; BigBird adds random connections and proved that such sparse patterns retain universal approximation and Turing completeness. Several current models interleave sliding-window layers with full-attention layers to reduce KV-cache size while keeping some global access. StreamingLLM (Xiao et al., 2024) keeps a window of recent tokens plus the first few tokens, which act as attention sinks absorbing unneeded attention mass, allowing stable generation over unbounded streams, though without access to the evicted middle. Linear attention and state-space models replace the attention matrix with a recurrence of fixed state size (Chapter 19). Perceivers attend through a small latent array (Chapter 21).

## Positions beyond one dimension

Images and video need 2D or 3D positions. Vision Transformers use learned 2D embeddings, interpolated bicubically when the image resolution changes, or 2D RoPE, which rotates separate subsets of dimensions by the row and the column index so that scores depend on 2D offsets. Multimodal models combine temporal, height, and width positions (for example M-RoPE in Qwen2-VL). Graphs have no canonical order at all, and positional encodings for graph Transformers use Laplacian eigenvectors or random-walk statistics (Chapter 49).

## Position as an invariance requirement

A positional method should be introduced by the transformations it is supposed to preserve. For ordinary text, translating an entire isolated sequence along a position axis should ideally preserve relative relationships. Reordering its tokens should generally change those relationships. For images, changing a patch's row and column is different from changing its position in a flattened array. The representation and the attention mask jointly determine these symmetries; the positional embedding alone is not the whole architecture.

### Four terms in an absolute-position score

Suppose the input to a head is a content vector $x_i$ plus an absolute position vector $e_i$. Ignoring scaling for clarity, the score expands to

```math
(x_i+e_i)^\top W_QW_K^\top(x_j+e_j)
=x_i^\top A x_j+x_i^\top A e_j+e_i^\top A x_j+e_i^\top A e_j,
```

where $A=W_QW_K^\top$. The model obtains content-content, content-position, position-content and position-position interactions. Learned absolute embeddings can express useful patterns, but there is no architectural requirement that the last three terms depend only on $j-i$. A position index beyond the trained table is also undefined until a policy for extending that table is supplied.

Sinusoidal embeddings provide a defined vector at every integer position and a linear relation between shifts, but adding them to content still permits all four terms. Being able to compute an embedding at an unseen position is weaker than having a trained model use it well. A proof about the encoding's algebra must not be reported as a guarantee about the generalization of the complete network.

For a two-dimensional sinusoidal pair $e(p)=(\cos(p\omega),\sin(p\omega))$, the addition formulas give $e(p+\delta)=R(\delta\omega)e(p)$. The rotation is fixed for a fixed shift, independent of $p$. This explains why a linear map can detect a relative displacement, but it does not force learned weights to do so. A learned absolute table may approximate the same behavior within its observed range without sharing this exact relation outside it.

## RoPE: what is proved and what remains empirical

### Composition proves translation invariance of the score

Let $R_p$ be a block-diagonal matrix of plane rotations. The essential identity is

```math
R_m^\top R_n=R_{n-m}.
```

It follows from orthogonality and addition of rotation angles separately in every plane. The score between content vectors $q_m$ and $k_n$ is $q_m^\top R_{n-m}k_n$. If every logical position is increased by the same constant $c$, then $(n+c)-(m+c)=n-m$, so the score is unchanged. This remains true when the two content vectors differ. It is a pairwise positional identity, not a claim that moving a token to a different context leaves its contextual representation unchanged.

A whole attention layer inherits this translation invariance only if the permitted-edge pattern is translated consistently and other operations do not introduce absolute-position dependence. A decoder with an absolute position table, a position-dependent score cap or different truncation boundaries may break it. Causal prefixes can reveal sequence boundaries through the number of visible keys even when every explicit positional score uses a relative offset.

Rotating the values would create a different operator. The ordinary RoPE identity concerns query/key comparisons; it does not require values to be rotated. Some alternative architectures deliberately transform values as well, but their invariances and cache representation must then be derived again rather than assumed from the usual proof.

### A periodic counterexample to universal distance decay

Choose query and key vectors with support in one plane, both equal to $(1,0)$ within that plane. Their score at relative displacement $r$ is $\cos(r\omega)$. It decreases over part of a cycle, becomes negative, and later returns near one. Therefore neither the score nor its absolute value must decrease monotonically with distance. The general norm bound is

```math
|q^\top R_rk|\le \|q\|\thinspace \|k\|,
```

which is independent of $r$. With many frequencies and suitable content coefficients, cancellation can produce useful locality tendencies. That statistical or content-dependent behavior is different from a universal monotonic bound. On a whiteboard, the one-plane example is a quick way to check an overstrong interpretation of a paper's distance-decay discussion.

The example also explains an aliasing limitation. One plane cannot distinguish offsets separated by its period. Several frequencies greatly increase the range over which combinations are distinct, but finite precision and learned weights still limit their practical resolution. The model may suppress some frequency bands, so the nominal frequency schedule is not a complete description of the positional information it actually uses.

![A single RoPE plane preserves vector norm but produces a periodic score, not universal monotonic decay.](../diagrams/llm-rope-distance.pdf)

### The layout is part of the checkpoint contract

In an interleaved layout, adjacent coordinates form rotation planes. In a split-half layout, coordinate $i$ pairs with coordinate $i+d/2$. These representations are related by a permutation matrix $P$. If $R^{\text{split}}=P R^{\text{interleaved}}P^\top$, then the projected query and key coordinates must be permuted consistently as well. Permuting only the rotation code while keeping checkpoint projections fixed changes the model.

For a row-vector implementation, the direction of the weight permutation depends on whether the projection is written as $XW$ or $XW^\top$. Derive it from the desired projected vector rather than copying an index expression from another framework. A robust conversion test compares scores before and after conversion at several positions, with unequal queries and keys. Testing only position zero misses the positional transformation entirely because every rotation is then the identity.

## Context extension changes more than the largest position

### Wavelength accounting

The wavelength of pair $i$ is $\lambda_i=2\pi/\omega_i$. A training sequence of length $L$ spans roughly $L/\lambda_i$ rotations in that plane. Short wavelengths distinguish local positions finely and undergo many turns; long wavelengths can act as slowly varying coordinates. This is a useful diagnostic for choosing a frequency-dependent extension scheme. It does not partition planes into those with guaranteed extrapolation and those without it.

Position interpolation replaces $p$ by $p/s$. The relative phase difference becomes $(n-m)\omega_i/s$, so a distance of $sL$ is mapped into the old phase range for length $L$. The same operation shrinks the phase difference of neighboring tokens by $s$. For small angle differences, the Euclidean distance between unit positional vectors is approximately the angle difference, so local discrimination in a plane shrinks correspondingly. A model trained to use that band for local ordering may need adaptation.

Changing the RoPE base treats bands differently. For $d>2$, the base change $b'=b s^{d/(d-2)}$ leaves the highest frequency equal to one while dividing the lowest frequency by $s$. To verify the second statement, substitute the last pair index $i=d/2-1$ into $b'^{-2i/d}$. Intermediate bands receive intermediate scaling. This is an algebraic description of the heuristic; it does not establish a neural-tangent-kernel theorem for a finite pretrained language model.

Frequency-dependent schemes such as YaRN introduce a transition between bands and an attention-temperature adjustment. That temperature affects the content/position score together. It cannot be assessed merely by plotting the new position angles. The evaluation needs both local tasks and genuinely long dependencies, plus reference log-likelihood and short-context regressions under a fixed scoring protocol.

### Why more keys can dilute attention

Suppose one relevant key has score advantage $\Delta$ over each of $N$ equally scored distractors. Its probability is

```math
p_{\text{relevant}}=\frac{e^\Delta}{e^\Delta+N}.
```

To keep that probability equal to $a$, the required gap is

```math
\Delta=\log N+\log\frac{a}{1-a}.
```

When the distractor count grows by a factor of 16, the required gap grows by $\log16$, even though every relative position is mathematically representable. This is a second mechanism by which extending the context changes the problem. Actual distractors have unequal scores and may include useful corroboration, so this toy calculation is not a universal scaling law. It isolates a normalization effect that a positional-only explanation misses.

Temperature scaling may sharpen attention and partially counter such dilution, but also amplifies spurious high scores. A context extension should therefore report retrieval accuracy as a function of depth, number of distractors, evidence duplication, answer type and sequence length. A successful test that merely repeats an exact key at a random location is insufficient evidence for document synthesis or multi-hop reasoning.

## Cache semantics: logical positions survive physical rearrangement

### Retaining a key is not recomputing its meaning

A cached key usually represents $R_p k$ for its original logical position $p$. Moving it from one physical slot to another must not rotate it again merely because its storage address changed. If a sliding window evicts the oldest keys, the remaining slots can be compacted while their logical positions continue increasing. Resetting the next token's position to the current number of retained keys without changing the retained rotations gives inconsistent relative offsets.

There is a precise special case where rebasing is possible. If every retained key is multiplied by $R_{-c}$ and every subsequent query uses position reduced by the same $c$, all relative scores are preserved for fixed content vectors. This is a coordinated algebraic transformation. It is not generally correct to rotate only the query, and recomputing a retained token's hidden state after removing its old context would be a different operation again.

**Practice.** A cache holds tokens at positions 100 and 101, and the next query is at position 102. In one RoPE plane, the query and both keys have the same unrotated vector $(1,0)$ and the frequency is $\pi/2$. Find the scores relative to the two keys. Then check what happens if the query starts counting at 2 but the keys keep their cached rotations.

**Solution.** The original offsets are 2 and 1, so the scores are $\cos(2\pi/2)=-1$ and $\cos(\pi/2)=0$. This particular shift of 100 positions spans exactly 25 full rotations, so using position 2 happens to give the same result in this plane. A useful regression test must avoid that coincidence. At frequency $\pi/3$, the original scores are $\cos(2\pi/3)=-1/2$ and $\cos(\pi/3)=1/2$. With query position 2, the offsets become $-98$ and $-99$, giving $-1/2$ and $-1$. Rebasing both keys to positions 0 and 1 restores the original offsets for every frequency.

Dynamic frequency schedules require an even stronger cache contract. If a scaling rule changes the frequencies when the effective context grows, keys already rotated under the old schedule are inconsistent with queries rotated under the new one. Options include fixing the schedule before prefill, retaining unrotated information sufficient for re-encoding, or rebuilding the relevant cache. Merely updating a configuration field does not retroactively change cached tensors.

### Packed batches and padding

For left-padded sequences, position IDs based on cumulative valid-token counts make the first real token position zero. The padding mask must independently prevent access to padding keys. Using the same ID for all pad slots is acceptable if their values never influence a valid output; it does not make the pad tokens safe without the mask. The output chosen for next-token generation must also be the last valid prompt token for each request, not simply the last array column under an incompatible padding convention.

Independent packed documents require an attention predicate that includes document identity. For pure RoPE, a constant position shift *within each isolated document* preserves its scores, so resetting is convenient but not the source of isolation. For learned absolute positions, reset versus continuation can change the model even when masks isolate documents. Data loaders must define both policies and reproduce the intended training objective.

Cache sharing across requests needs matching tokenized prefixes, positions, model parameters, adapters, mask conventions and positional-scaling configuration. A text-identical prefix can produce different tokens under a different tokenizer or chat template. Matching a hash of the visible text alone therefore does not establish cache equivalence. Chapter 44 develops allocation and admission policies; the positional requirement is that a reused state must have been computed by the same relevant function.

## Local attention, recurrence and effective context

A causal window containing the current token and the previous $w-1$ tokens advances a dependency by at most $w-1$ positions per layer. With $L$ such layers and ordinary token-local MLPs, the longest reachable span is at most $1+L(w-1)$ positions. Some descriptions define window size as the number of *previous* tokens, giving $1+Lw$ instead. State the convention before multiplying window and depth. A full-attention layer or a global token can alter this bound.

Reachability is necessary for information use, not sufficient. Repeated averaging can attenuate signals across the available path; learned attention can ignore it entirely. Likewise, Transformer-XL's detached cached states can carry information across segments while preventing gradient flow through those earlier computations. A long dependency in the inference graph is not the same thing as a long backpropagation horizon in training.

For two-dimensional RoPE, allocate independent planes to row and column coordinates so that their phase differences represent separate offsets. Flattening an image into a one-dimensional sequence instead makes the same offset mean different spatial relationships near row boundaries. If an interviewer asks about resizing or changed aspect ratios, identify which coordinate system the model used and whether patch sampling, interpolation and attention masks preserve the intended geometry.

### A worked context-extension investigation

A model's advertised context grows eightfold, yet question-answering accuracy falls. First reproduce the short-context baseline with the new positional configuration; a failure there points toward a changed frequency schedule, temperature or implementation rather than a lack of long-distance training alone. Next compare full recomputation with cached generation on the same token sequence. Disagreement localizes a cache/position/mask inconsistency. Then test matched distractor counts at several evidence depths, followed by varying distractor counts at fixed depth. This distinguishes position-dependent failures from normalization and distraction effects.

Finally compare one-hop exact retrieval with evidence integration across distant passages. If the former works and the latter fails, increasing a position-table limit is unlikely to repair the reasoning task. Report accuracy by the required dependency structure and retain the exact prompt/tokenization protocol. This investigation gives a concrete answer to "Can this model really use its long context?" without confusing an accepted tensor shape with a demonstrated capability.

### Executable positional counterexamples

```python
# LLM-core derivation checks: translation, periodicity, cache rebasing, dilution.
def position_derivation_checks():
    import numpy as np
    def rot(p):
        c, s = np.cos(p), np.sin(p)
        return np.array([[c, -s], [s, c]])
    q, k = np.array([.7, -1.2]), np.array([1.1, .4])
    score = lambda a,b: (rot(a)@q) @ (rot(b)@k)
    assert abs(score(2, 7)-score(22, 27)) < 1e-12
    assert abs(score(2, 7)-q@rot(5)@k) < 1e-12
    unit = np.array([1., 0.])
    periodic = [unit @ rot(x) @ unit for x in [0, np.pi, 2*np.pi]]
    assert np.allclose(periodic, [1, -1, 1])
    cached = rot(8) @ k
    rebased = rot(-5) @ cached
    assert abs((rot(9)@q)@cached - (rot(4)@q)@rebased) < 1e-12
    assert abs((rot(4)@q)@cached - (rot(9)@q)@cached) > .1
    d, stretch = 8, 8.
    base = 10000.; scaled = base * stretch**(d/(d-2))
    omega = lambda b: b**(-2*np.arange(d//2)/d)
    assert omega(scaled)[0] == omega(base)[0]
    assert np.isclose(omega(scaled)[-1], omega(base)[-1]/stretch)
    gap = np.log(100)+np.log(9)
    assert np.isclose(np.exp(gap)/(np.exp(gap)+100), .9)
    offsets = np.clip(np.array([0, 2]) - 3, -2, 2)
    assert np.array_equal(offsets, [-2, -1])
    weights = np.exp([np.log(3), 0])
    weights /= weights.sum()
    assert np.isclose(weights @ np.array([2, 4]), 2.5)
    assert np.isclose(weights @ np.array([3, 3]), 3)
    trained, extended = 4, 8
    assert (extended - 1) / (extended / trained) == 3.5
    assert (extended - 1) / ((extended - 1) / (trained - 1)) == 3
    n = 1_000_000
    assert 1 / (1 + (n - 1) * n**(-0.5)) < 0.002
    assert np.isclose(1 / (1 + (n - 1) * n**(-1.0)), 0.5)
    assert 1 / (1 + n**(-0.5) + (n - 2) * n**(-1.5)) > 0.998
    print('Positions: translation/rebasing passed; one-plane scores', periodic,
          'gap increase for 16x distractors', np.log(16))
position_derivation_checks()
```

## Context extension, derived pair by pair

The section on extending the context window gave the three standard methods in outline. Their differences are easiest to see by asking, for each rotation pair, two questions: does the extended context produce phases the pair never saw in training, and how finely does the pair still resolve neighbouring positions?

### Wavelengths and the trained arc

Pair $k$ of a head of dimension $d$ rotates at frequency $\theta_k=b^{-2k/d}$, so its wavelength is $\lambda_k=2\pi/\theta_k$ and over a training context of $L$ tokens its phase spans $(L-1)\theta_k$ radians. Using $L$ as a convenient extent for large $L$, write $r_k=L/\lambda_k$ for the approximate turn count. When the span is at least one turn, the continuous arc covers the circle. Discrete token positions still sample particular phases, and longer sequences can produce new phases and new combinations across pairs. If $r_k<1$, training covered only an arc of length $L\theta_k$, and positions beyond $L$ push the pair off that arc. For $d=128$, $b=10{,}000$ and $L=4{,}096$, 18 of the 64 pairs have $r_k<1$.

An extension method replaces each $\theta_k$ by some $`\theta'_k`$ and is applied to a context $sL$. Pair $k$ stays on its trained arc if either $r_k\ge1$ or $`sL\theta'_k\le L\theta_k`$, that is $`\theta'_k\le\theta_k/s`$. Its resolution, the angle that separates adjacent positions, is $`\theta'_k`$ itself, and the highest-frequency pairs, which separate adjacent tokens, need it to stay near $\theta_k$.

**Position interpolation** sets $`\theta'_k=\theta_k/s`$ for every pair: every pair stays within the continuous extent used in this calculation, and the angle step shrinks by a factor $s$ even for the fastest pair. **NTK-aware scaling** changes the base to $b'=bs^{d/(d-2)}$, which leaves $\theta_0$ unchanged and divides the slowest frequency by exactly $s$, interpolating the rest geometrically; intermediate pairs are divided by less than $s$, so many of the pairs with $r_k<1$ still run past their arcs. **YaRN's "NTK-by-parts" interpolation** (Peng et al., 2023) decides per pair by its turn count. With a ramp

```math
\gamma(r)=\begin{cases}0,&r< \alpha,\\ \dfrac{r-\alpha}{\beta-\alpha},&\alpha\le r\le\beta,\\ 1,&r>\beta,\end{cases}\qquad\theta'_k=\big(1-\gamma(r_k)\big)\frac{\theta_k}{s}+\gamma(r_k)\thinspace\theta_k,
```

pairs that completed fewer than $\alpha$ turns are fully interpolated, pairs with more than $\beta$ turns are left alone, and those in between are blended; the authors found $\alpha=1$ and $\beta=32$ good for the Llama family. YaRN then rescales the attention logits by a temperature, multiplying them by $1/t$ with $\sqrt{1/t}=0.1\ln s+1$, a formula they fitted to the perplexity-minimising temperature across extension factors on LLaMA models and found to transfer to Llama 2. The laboratory evaluates all four choices for $s=8$ (4,096 to 32,768 tokens): with no change, all 18 partially trained pairs leave their arcs; with PI none do, but the fastest pair's step shrinks to 0.125 of its original; with NTK-aware scaling the fastest pair keeps full resolution but 17 of the 18 partial pairs still leave their arcs; with YaRN none leave and the fastest pair keeps full resolution. That is the precise sense in which YaRN combines the virtues of the other two.

The temperature has a theoretical counterpart. Chapter 16 showed that keeping attention focused as the number of keys grows requires the logit margin to grow like $\log n$. Multiplying logits by $\ln(sL)/\ln L$ would keep a margin calibrated at length $L$ in proportion at length $sL$; for $L=4{,}096$ and $s=8$ that factor is 1.25, against YaRN's $(0.1\ln8+1)^2=1.46$. The empirical fit and the scaling argument agree in direction and order of magnitude, not in detail.

### Scaling logits with $\log n$

The scaling argument can be made exact for bounded scores. Let $n$ count all visible keys, let $n-1$ distractor scores lie in a fixed interval $[m,M]$, let the relevant key score $M+\Delta$ for a fixed positive margin, and take $s>0$. Ordinary softmax gives the relevant key a weight at most $e^{\Delta}/(e^{\Delta}+(n-1)e^{m-M})$, which tends to zero as $n$ grows whatever the margin: the maximum of a softmax over more and more bounded scores vanishes. Multiplying all scores by $s\ln n$, which is what scalable softmax (SSMax; Nakanishi, 2025) does with a learned $s$ per head, turns the weight into

```math
\frac{n^{s(M+\Delta)}}{n^{s(M+\Delta)}+\sum_jn^{sz_j}}\ge\frac{1}{1+(n-1)n^{-s\Delta}}\longrightarrow1\qquad\text{if }s\Delta>1.
```

To see where the bound comes from, divide the numerator and denominator by $n^{s(M+\Delta)}$. Each distractor term in the denominator is at most $n^{-s\Delta}$, and there are $n-1$ such terms. The lower bound therefore tends to one when $s\Delta>1$.

The bound is attained when every distractor scores $M$. In that case $(n-1)n^{-s\Delta}$ tends to infinity if $s\Delta<1$, to one if $s\Delta=1$, and to zero if $s\Delta>1$. The relevant key's weight tends to $0$, $1/2$, and $1$ in the three cases. Now let a single distractor score $M$ while the other $n-2$ score $M-g$, for a fixed gap $g>0$. The exact denominator after division becomes $1+n^{-s\Delta}+(n-2)n^{-s(\Delta+g)}$. If $s(\Delta+g)>1$, both distractor terms vanish, even when $s\Delta<1$. The one-number margin gives a guarantee over all the bounded distractor configurations, and the individual distractor scores determine the actual weight.

The lab illustrates these effects with uniformly distributed distractors. [Nakanishi's SSMax study](https://arxiv.org/abs/2501.19399) reports gains in long-context modeling and retrieval for the models studied. Those outcomes depend on the trained model and data. For unbounded scores, such as Gaussian distractors, even the highest distractor score can increase with $n$. The fixed-interval and fixed-margin calculation then needs to be revisited for the new score distribution.

**Searched and mixed schemes.** LongRoPE (Ding et al., 2024) searches per-dimension rescaling factors, and a number of initial positions left uninterpolated, by an evolutionary search that minimises perplexity, extends progressively (to 256K with fine-tuning, then to 2,048K by a second interpolation) and readjusts the factors on short inputs to recover short-context quality. LongRoPE2 (Shang et al., 2025) attributes the remaining out-of-distribution behaviour to insufficient training of the higher RoPE dimensions, guides the search with "needle-driven" perplexity, and fine-tunes on a mixture of short contexts with the original RoPE and long contexts with the rescaled one, reporting a 128K effective context for Llama 3 8B while retaining over 98.5 percent of short-context performance with 10 billion tokens of training. Dynamic scaling, used in several inference engines, recomputes the scale factor from the current sequence length, so that short inputs run with the original frequencies.

## How large must the RoPE base be?

Raising the base slows every rotation, which keeps more pairs on their trained arcs; production models trained for long contexts use bases of 500,000 (Llama 3) or 1,000,000 (Qwen3, Gemma 3's global layers). Men et al. (2024) argued that the base is bounded from *below* by the context length for a different reason than out-of-distribution phases. They ask that attention to a token similar to the query exceed, in expectation, attention to a random token at every distance up to $L$. For a query $q$, a similar key $`k^*=q+\epsilon`$ and a random key $k$, all with independent components, they show the expected difference of scores at relative distance $m$ is proportional to

```math
B_{m,\theta}=\sum_{i=0}^{d/2-1}\cos(m\theta_i),
```

so the desired property holds up to distance $L$ only if $B_{m,\theta}\ge0$ for all $m\le L$. With $\theta_i=b^{-2i/d}$ this gives a minimum base for each context length. The function is a sum of cosines, so the condition is not monotone in $b$; the bound is the smallest base that satisfies it, found numerically. The laboratory recomputes it for $d=128$ by a fine grid search: 4,320 for 1K tokens, 28,900 for 4K and 630,000 for 32K, against 4,300, 27,000 and 640,000 in the paper's table, which continues to $7.8\times10^6$ for 128K and $5.1\times10^8$ for 1M. With base 10,000 the condition first fails at a distance of 1,707 tokens. The authors' experiments support the claim that a model trained with too small a base can show a superficially long context (low perplexity at long lengths) while failing retrieval at those lengths. The bound treats one layer with random queries and keys; stacked layers can pass information further, so it is an indicator, not a hard limit, as the authors note.

## Which frequencies carry what

The textbook story that RoPE helps because it makes attention decay with distance is not borne out in trained models. Barbero et al. (2024) analysed Gemma 7B and found that it uses the *highest* frequencies to build robust positional heads (for example, heads that attend to the previous token or along a diagonal), and that it concentrates most of its query and key norm in the *lowest* frequencies, which rotate so slowly over the context that they act almost as position-free semantic channels. They prove that RoPE allows heads to construct robust positional patterns of this kind, and that the slow channels cannot stay position-independent over long enough contexts, since even a slow rotation eventually moves. Their proposed fix, p-RoPE, leaves a fraction of the lowest frequencies unrotated, turning them into true semantic channels; in Gemma 2B models trained from scratch at 8K context, truncating the lowest frequencies kept or slightly improved validation perplexity, truncating three quarters of them hurt but still beat NoPE, and p-RoPE beat simply raising the base to 500,000. Partial rotary embeddings are also used for engineering reasons: GPT-NeoX rotated a quarter of each head, MLA rotates only a small decoupled component (Chapter 18), and Qwen3-Next's gated-attention layers apply RoPE to 64 of each head's 256 dimensions.

## How a model without positional encoding recovers position

A causal decoder with no positional encoding (NoPE) can still compute positions. If a head assigns equal scores to all visible keys, the causal mask makes it attend uniformly to the $t$ tokens up to position $t$; if the value of the beginning-of-sequence token carries an indicator and other values carry zero in that coordinate, the head outputs exactly $1/t$, a monotone code for absolute position from which later layers can build relative comparisons. Kazemnejad et al. (2023) proved constructions of this kind (NoPE can represent both absolute and relative positional encodings) and found that, in their small-scale experiments on reasoning and arithmetic tasks, decoder-only models with NoPE length-generalised better than models with absolute position embeddings, T5's relative bias, ALiBi or RoPE.

The construction also shows NoPE's weakness. The code $1/t$ separates neighbouring positions by about $1/t^2$, a relative difference of $1/t$, so it becomes indistinguishable at the precision of the activations: the laboratory finds that $1/t$ and $1/(t+1)$ round to the same number from $t=190$ in bf16 and $t=1{,}464$ in float16, while float32 separates them throughout its test range of 4,096. A NoPE layer can therefore tell early positions apart sharply but late positions only coarsely, which argues for combining NoPE layers with positional layers rather than relying on them alone.

## Local and global layers

A sliding window of $w$ tokens bounds a layer's cache, so a model whose fraction $f$ of layers are global and the rest local with window $w$ has, at context $S$, a cache of $f+(1-f)\min(w,S)/S$ times that of an all-global model. Gemma 3 interleaves five local layers with window 1,024 per global layer, uses a RoPE base of 10,000 locally and 1,000,000 globally, and extends the global layers to 128K by interpolation with factor 8; at 128K its cache is 0.173 of an all-global model's, in the laboratory's arithmetic, and the report measures the KV cache's share of total inference memory falling from about 60 percent for global-only attention to under 15 percent with one global per three local layers and window 1,024. The gpt-oss models alternate dense layers with 128-token banded layers, halving the long-context cache (0.500 at 128K). Gemma 3's report also states that the change of ratio and window had little effect on perplexity in their ablations; the general cost of local layers is that information from beyond the window must pass through the global layers, so their number and capacity bound how much long-range retrieval the model can do at once.

## Measuring effective context: beyond needle in a haystack

Retrieving one inserted sentence from filler text is the easiest long-context task: a single sharp attention head suffices. RULER (Hsieh et al., 2024) builds synthetic tasks with configurable length and difficulty in four categories: retrieval with multiple keys, multiple values or multiple queries and distracting needles; multi-hop tracing, such as following chains of variable assignments; aggregation, such as finding the most frequent words; and question answering with distractor documents. Evaluating 17 long-context models on 13 tasks, the authors found that nearly all models with near-perfect vanilla needle accuracy degraded sharply as length increased, and that only about half of the models claiming 32K tokens or more performed satisfactorily at 32K. The tasks separate the limits listed earlier: positional generalisation (failures that begin abruptly past the training length), dilution (gradual decline with the number of distractors), and capacity of the long-range pathway (failures on aggregation and multi-hop tasks that need many facts at once).

## Implementation laboratory

```python
import math, torch
torch.manual_seed(0)

# With even width, shifting all positions acts as a rotation of each channel pair.
def sinusoidal(P, D):
    if P < 0 or D <= 0:
        raise ValueError("use a nonnegative position count and positive width")
    pos = torch.arange(P, dtype=torch.float32)[:, None]
    k = torch.arange((D + 1) // 2, dtype=torch.float32)
    w = 10000 ** (-2 * k / D)
    pe = torch.zeros(P, D)
    pe[:, 0::2] = torch.sin(pos * w)
    pe[:, 1::2] = torch.cos(pos * w[:D // 2])
    return pe, w

odd_pe, odd_w = sinusoidal(4, 5)
assert odd_pe.shape == (4, 5) and odd_w.shape == (3,)
assert torch.equal(odd_pe[0], torch.tensor([0., 1., 0., 1., 0.]))
assert torch.allclose(odd_pe[:, -1], torch.sin(torch.arange(4) * odd_w[-1]))
pe, w = sinusoidal(256, 64)
dots = pe @ pe.T
print("PE(p).PE(p+k) depends only on k:", torch.allclose(dots[10, 15], dots[100, 105]), torch.allclose(dots[3, 40], dots[50, 87]))

# RoPE (rotate-half layout): scores depend only on the relative offset.
def rope(x, pos, base=10000.0):
    d = x.shape[-1]
    inv_freq = base ** (-torch.arange(0, d, 2).float() / d)            # theta_k
    ang = pos[:, None].float() * inv_freq[None]                          # (P, d/2)
    cos, sin = torch.cat([ang.cos(), ang.cos()], -1), torch.cat([ang.sin(), ang.sin()], -1)
    rot = torch.cat([-x[..., d // 2:], x[..., :d // 2]], -1)            # rotate_half
    return x * cos + rot * sin

d = 64; q = torch.randn(d); k = torch.randn(d)
def score(m, n): return (rope(q[None], torch.tensor([m])) @ rope(k[None], torch.tensor([n])).T).item()
print("RoPE relative:", round(score(5, 2), 5), round(score(105, 102), 5), round(score(1005, 1002), 5))
print("norm preserved:", torch.allclose(rope(q[None], torch.tensor([777])).norm(), q.norm()))

# Long-term decay: average |score| for identical random content at growing offsets.
qs = torch.randn(2000, d)
for off in [0, 4, 16, 64, 256, 1024]:
    s = (rope(qs, torch.zeros(2000, dtype=torch.long)) * rope(qs, torch.full((2000,), off))).sum(-1)
    print("offset", off, "mean score", round(s.mean().item(), 2))

# Which RoPE pairs complete a full rotation within the training length?
L_train, base = 4096, 10000.0
inv_freq = base ** (-torch.arange(0, d, 2).float() / d)
rotations = L_train * inv_freq / (2 * math.pi)
print("pairs with < 1 full turn in training:", int((rotations < 1).sum()), "of", d // 2)

# Position interpolation versus NTK-aware base scaling for s = 8.
s = 8.0
pi_freq = inv_freq / s
ntk_freq = (base * s ** (d / (d - 2))) ** (-torch.arange(0, d, 2).float() / d)
print("highest freq  (orig, PI, NTK):", inv_freq[0].item(), pi_freq[0].item(), ntk_freq[0].item())
print("lowest  freq  (orig, PI, NTK):", inv_freq[-1].item(), pi_freq[-1].item(), ntk_freq[-1].item())

# ALiBi slopes and bias matrix for 8 heads.
H, S = 8, 6
slopes = torch.tensor([2 ** (-8 * (h + 1) / H) for h in range(H)])
i = torch.arange(S)[:, None]; j = torch.arange(S)[None]
bias = -slopes[:, None, None] * (i - j).clamp(min=0)
print("slopes:", [round(x, 4) for x in slopes.tolist()])
print(bias[0])

# Position ids under left padding: cumulative sum of the attention mask.
mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])
pos_ids = (mask.cumsum(-1) - 1).clamp(min=0)
print(pos_ids)
```

### Laboratory: extension rules, the base bound, temperature and layouts

The block below classifies every RoPE pair of a Llama-2-like head under no change, position interpolation, NTK-aware scaling and YaRN for an eightfold extension; recomputes the lower bound on the RoPE base of Men et al. by grid search; compares a needle's attention weight under plain softmax and $s\log n$ logit scaling as the number of keys grows; finds where a NoPE head's $1/t$ position code stops resolving neighbours in bf16, float16 and float32; and computes the cache of interleaved local and global layouts. Every number quoted in the sections above is printed here. Each check uses its own seed; the block takes about 5 seconds on a CPU.

```python
# Positional-theory checks: phase coverage under PI, NTK-aware scaling and YaRN; the RoPE-base lower
# bound of Men et al.; log-n logit scaling against dilution; NoPE's 1/t signal in low precision;
# and the KV cache of interleaved local and global layers.
import math
import numpy as np
import torch


def p17_lab_extension_coverage():
    d, b, L, s = 128, 10000.0, 4096, 8
    k = np.arange(d // 2); theta = b ** (-2 * k / d); lam = 2 * np.pi / theta
    def yarn(theta, alpha=1.0, beta=32.0):
        r = L / (2 * np.pi / theta)
        gamma = np.clip((r - alpha) / (beta - alpha), 0, 1)
        return (1 - gamma) * theta / s + gamma * theta
    schemes = {"no change": theta, "PI": theta / s,
               "NTK-aware": (b * s ** (d / (d - 2))) ** (-2 * k / d), "YaRN (alpha=1, beta=32)": yarn(theta)}
    partial = L * theta < 2 * np.pi                           # pairs that never completed a turn in training
    for name, th in schemes.items():
        ood = int(np.sum(partial & (s * L * th > L * theta + 1e-9)))
        print(f"A {name:24s}: pairs whose phases at {s * L} tokens leave the trained arc: {ood:2d} of {int(partial.sum())}; "
              f"highest-frequency step {th[0] / theta[0]:.3f} of original; lowest {th[-1] / theta[-1]:.3f}")
    print(f"A YaRN logit scale (0.1 ln s + 1)^2 = {(0.1 * math.log(s) + 1) ** 2:.3f}; "
          f"ln(sL)/ln L = {math.log(s * L) / math.log(L):.3f}")


def p17_lab_base_bound():
    # Men et al. (2024): B_m = sum_i cos(m * base^(-2i/d)) must stay >= 0 for all m <= L. The condition
    # is not monotone in the base, so search a fine grid for the smallest base that satisfies it.
    d = 128
    i = np.arange(d // 2)
    def ok(base, L):
        m = np.arange(L + 1, dtype=float)[:, None]
        return np.cos(m * base ** (-2 * i[None, :] / d)).sum(1).min() >= 0
    paper = {1024: 4.3e3, 4096: 2.7e4, 32768: 6.4e5}
    for L, lo, hi in ((1024, 1e3, 1e5), (4096, 5e3, 5e5), (32768, 2e5, 2e6)):
        grid = np.exp(np.linspace(math.log(lo), math.log(hi), 300))
        first = next(b for b in grid if ok(b, L))
        print(f"B context {L:6d}: smallest base with B_m >= 0 for all m <= L: {first:.2e} (paper's table {paper[L]:.1e})")
    print(f"B base 10,000 keeps B_m >= 0 up to m = "
          f"{next(m for m in range(1, 20000) if np.cos(m * 1e4 ** (-2 * i / d)).sum() < 0) - 1}")


def p17_lab_log_n_scaling():
    rng = np.random.default_rng(1703)
    for n in (1_000, 10_000, 100_000, 1_000_000):
        z = rng.uniform(-1, 1, size=n); z[0] = 1.5               # one needle with margin 0.5 over the maximum
        out = []
        for scale in ("plain", 1.0, 3.0):
            beta = 1.0 if scale == "plain" else scale * math.log(n)
            w = np.exp(beta * (z - z.max())); out.append(w[0] / w.sum())
        print(f"C n = {n:9,d}: needle weight plain {out[0]:.4f}, s log n with s = 1 {out[1]:.4f}, s = 3 {out[2]:.4f}")


def p17_lab_nope_precision():
    # A NoPE head attending uniformly to all visible tokens reads 1/t from a BOS indicator.
    t = torch.arange(1, 4097, dtype=torch.float64)
    signal = 1 / t
    for dtype in (torch.bfloat16, torch.float16, torch.float32):
        q = signal.to(dtype).to(torch.float64)
        same = (q[1:] == q[:-1]).nonzero()
        first = int(t[same[0, 0]].item()) if len(same) else None
        print(f"D {str(dtype):15s}: first position t whose 1/t equals that of t+1: {first}")


def p17_lab_local_global():
    S = 131072
    for name, frac_global, window in (("all global", 1.0, S), ("Gemma 3 (5 local : 1 global, window 1024)", 1 / 6, 1024),
                                      ("gpt-oss (1 : 1, band 128)", 0.5, 128), ("1 local : 3 global, window 1024", 0.75, 1024)):
        rel = frac_global + (1 - frac_global) * min(window, S) / S
        print(f"E {name:42s}: KV cache relative to all-global at 128K tokens {rel:.3f}")


for p17_lab in (p17_lab_extension_coverage, p17_lab_base_bound, p17_lab_log_n_scaling, p17_lab_nope_precision, p17_lab_local_global):
    p17_lab()
```

## Interview questions with model answers

**"Why does a Transformer need positional encodings?"** Self-attention is permutation-equivariant, so without them the model treats the input as a set; positional information breaks the symmetry. A causal mask breaks it only partially.

**"Derive why RoPE gives relative position."** Rotating a 2D query by $m\theta$ and key by $n\theta$ makes their dot product $\mathrm{Re}(q\bar ke^{i(m-n)\theta})$, depending only on $m-n$; with several frequency pairs, the score is a sum of such terms.

**"Why are values not rotated?"** Values carry content to be averaged; rotating them would make the output depend on the absolute positions of attended tokens.

**"Why does RoPE fail to extrapolate, and how do PI, NTK scaling, and YaRN help?"** Low-frequency pairs never complete a rotation during training, so longer offsets produce unseen phases. PI divides all positions by the scale, keeping phases in range but blurring local resolution; NTK-aware scaling changes the base so high frequencies are preserved and low ones interpolated; YaRN interpolates per frequency band with a ramp and adjusts attention temperature. All benefit from fine-tuning on long data.

**"Does ALiBi solve long context?"** It avoids perplexity blow-up beyond the training length, but its linear recency penalty means distant tokens get negligible attention, so it does not by itself make long-range information usable.

**"What limits long-context performance?"** Positional generalization, quadratic attention compute, linear KV-cache memory, effective use of the middle of the context, and scarcity of long-range training data.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. Long-context work is an active area at every large-model lab, and interviewers use positional encodings to test whether a candidate can reason about frequencies, extrapolation, and memory at the same time.

**Q1 (math). "With RoPE base $10{,}000$ and head dimension 128, what range of wavelengths do the rotation frequencies cover?"** RoPE rotates the $i$-th pair of query and key coordinates by the angle $m\theta_i$ at position $m$, with $\theta_i=b^{-2i/d}$ for $i=0,\dots,d/2-1$. The wavelength of pair $i$, the number of positions for a full turn, is $2\pi/\theta_i=2\pi b^{2i/d}$. For $b=10{,}000$ and $d=128$, the fastest pair has wavelength $2\pi\approx6.3$ tokens and the slowest $2\pi\times10{,}000^{126/128}\approx54{,}000$ tokens. Pairs whose wavelength is much longer than the training context never complete a turn during training, so at longer test contexts they produce angles the model has never seen, which is the core of the extrapolation problem. This motivates raising the base (to $500{,}000$ in LLaMA 3, giving a slowest wavelength of about 2.6 million tokens), and the frequency-dependent schemes of NTK-aware scaling and YaRN, which interpolate the slow pairs and leave the fast ones, which encode local order, untouched.

**Q2 (math). "Show that for sinusoidal position encodings, the encoding of position $p+k$ is a linear function of the encoding of $p$."** For each frequency $\omega$, the encoding contains $(\sin\omega p,\cos\omega p)$. By the angle-addition formulas, $\sin\omega(p+k)=\sin\omega p\cos\omega k+\cos\omega p\sin\omega k$ and $\cos\omega(p+k)=\cos\omega p\cos\omega k-\sin\omega p\sin\omega k$, so the pair at $p+k$ is the pair at $p$ multiplied by a rotation matrix that depends only on $k$. Stacking the frequencies gives a block-diagonal matrix $M_k$ with $\mathrm{PE}(p+k)=M_k\thinspace\mathrm{PE}(p)$ for every $p$. Vaswani et al. offered this as the reason a model could learn to attend by relative position. RoPE builds the same rotation directly into the attention scores, so that $q_m^\top k_n$ depends on positions only through $m-n$, rather than adding the encoding to the input and hoping the network learns to use the rotation.

**Q3 (depth). "Can a causal decoder learn positions with no positional encoding at all?"** Yes. Kazemnejad et al. (2023) found that decoder-only Transformers without positional encodings (NoPE) train well and on some tasks generalize to longer lengths better than models with learned or rotary encodings. The causal mask leaks position: a query at position $t$ attends to exactly $t$ tokens, so a head that attends uniformly to all visible tokens computes an average whose properties depend on $t$; for example, attending uniformly and reading a value that is nonzero only for the first token gives $1/t$, from which later layers can recover the absolute position. An encoder with bidirectional attention has no such signal and is fully permutation-equivariant (Chapter 1, the section on invariance), so it needs explicit position information. In practice NoPE is used in some layers of hybrid designs, for instance interleaved with RoPE layers, rather than everywhere.

**Q4 (math). "How large is the KV cache for a 128K-token context with a LLaMA-2-70B-like model, and what follows from that?"** The cache stores $2Ln_{\text{kv}}d_h$ elements per token: $2\times80\times8\times128=163{,}840$ elements, or 320 KiB in bfloat16. For $131{,}072$ tokens that is 40 GiB per sequence, half the memory of an 80 GB accelerator for one user, beyond the 140 GB needed for the weights in bfloat16. The consequences: long contexts limit batch size and therefore throughput, since decoding is memory-bound and each step must read the whole cache; prefill of a long prompt is compute-bound with cost quadratic in length for attention; and serving long contexts requires either many devices (tensor or context parallelism), cache compression (quantized KV, multi-head latent attention, sliding-window layers, token eviction), or prefix sharing when many requests share a long document (Chapter 44).

**Q5 (depth). "Mistral 7B uses sliding-window attention with a window of 4,096 and 32 layers. What is its effective context?"** In one layer, each token attends to the previous 4,096 positions. Information propagates further through depth: a token at layer $\ell$ has a receptive field of about $\ell\times4{,}096$ positions, because each layer can move information one window further back, so after 32 layers the theoretical reach is about $131{,}000$ tokens. The KV cache only needs to hold the last 4,096 positions per layer, implemented as a rolling buffer, so memory stays constant with sequence length. The theoretical receptive field overstates what the model can use, in the same way that a CNN's effective receptive field is smaller than its nominal one (Chapter 14, Q5): information several windows back must survive repeated mixing, so precise retrieval of a detail 100,000 tokens back is unlikely. Many recent models therefore interleave sliding-window layers with a few full-attention layers.

**Q6 (depth). "Your model passes a needle-in-a-haystack test at 128K tokens. Does that mean it handles long contexts?"** Not necessarily. The basic needle test inserts a single distinctive sentence into irrelevant filler and asks for it verbatim, which tests retrieval of a lexically salient item, a task that an attention head can solve by matching tokens. Real long-context tasks require retrieving several items, combining them, reasoning over them, tracking state across a document, or noticing that the answer is absent. Benchmarks such as RULER (multi-needle, variable tracking, aggregation) show that many models with nominal context lengths of 128K degrade well before that. Liu et al. (2023) also documented a "lost in the middle" effect: retrieval accuracy for relevant passages is highest at the start and end of the context and lowest in the middle. A strong answer proposes evaluations on the actual task with controlled positions of the relevant information, distractors that resemble the target, and a comparison with retrieval-augmented baselines.

**Q7 (math). "Why do learned absolute position embeddings not extrapolate, and why does RoPE extrapolate somewhat better but still poorly?"** Learned absolute embeddings have a separate vector for each position up to the training length; positions beyond it have no embedding at all, so the model cannot even be run without inventing one. RoPE has a formula for any position, and the scores depend only on relative offsets, but offsets larger than any seen in training produce combinations of angles, in the slow-rotating pairs, that never occurred during training (Q1), and attention logits for such offsets behave unpredictably. Experiments show perplexity rising sharply just beyond the training length for RoPE models. Position interpolation scales positions by $L_{\text{train}}/L_{\text{test}}$, which places angles within the scaled context extent at the cost of compressing local resolution, and requires a short fine-tuning; NTK-aware scaling raises the base so that slow pairs are interpolated more than fast ones; YaRN interpolates per frequency band and also rescales attention temperature. ALiBi's linear distance penalty extrapolates in perplexity but effectively limits attention to a local window (main text).

**Q8 (debugging). "After extending context, a RoPE model degrades on long inputs only when the position computations run in bfloat16. Why?"** The rotation angle is $m\theta_i$, which for the fastest pair at position $m=50{,}000$ is $50{,}000$ radians. Bfloat16 has 8 significant bits, so a number near $50{,}000$ has spacing $256$, and even float16 has spacing $32$ at that magnitude; the angle modulo $2\pi$, which is all that matters, is then completely lost, and the rotation becomes noise. Even the position index itself is not representable exactly above 256 in bfloat16 (Chapter 6, Q8). In the laboratory, the angle $50{,}000.7$ is stored as $49{,}920$ in bfloat16 and $50{,}016$ in float16, giving cosine errors of $0.37$ and $0.90$; in float32 the error is about $10^{-3}$, small but growing with position. The fix is to compute positions, angles, and the sine and cosine tables in float32, or in float64 for the table at very long contexts, and cast only the final rotated queries and keys to bfloat16. This kind of bug passes all short-context tests and appears only at long context, which is why long-context evaluation must exercise the real numerical path.

**Q9 (breadth). "Compare T5's relative position bias, ALiBi, and RoPE."** T5 adds a learned scalar bias to each attention score that depends on the relative distance, bucketed logarithmically beyond a threshold, with one set of biases per head shared across layers; it handles relative position directly and extends to longer lengths through the last bucket, but the bias must be added to the score matrix, which is awkward for fused attention kernels. ALiBi adds a fixed, non-learned linear penalty $-m_h\vert i-j\vert$ with a head-specific slope, requiring no parameters and extrapolating in perplexity, but biasing heads towards local attention. RoPE multiplies queries and keys by rotations, so the relative dependence emerges inside the dot product, requires no extra term in the score matrix, works with any attention kernel, and became the default for decoder language models, with the extension methods of Q7 for longer contexts.

```python
# Checks for the interview answers of this section.
import numpy as np, torch, math

# Q1: RoPE wavelengths.
d = 128
for base in (10_000, 500_000):
    theta = base ** (-np.arange(0, d, 2) / d); wl = 2 * np.pi / theta
    print(f"Q1 base {base}: shortest wavelength {wl.min():.2f}, longest {wl.max():,.0f} tokens")

# Q2: sinusoidal encodings shift by a fixed linear map.
def pe(p, dm=16):
    w = 1 / 10000 ** (np.arange(0, dm, 2) / dm); out = np.empty(dm); out[0::2] = np.sin(w * p); out[1::2] = np.cos(w * p); return out
k = 7; w = 1 / 10000 ** (np.arange(0, 16, 2) / 16); M = np.zeros((16, 16))
for i, wi in enumerate(w):
    c, s = np.cos(wi * k), np.sin(wi * k); M[2 * i:2 * i + 2, 2 * i:2 * i + 2] = [[c, s], [-s, c]]
print("Q2 max |PE(p+k) - M_k PE(p)| over p:", max(np.abs(pe(p + k) - M @ pe(p)).max() for p in range(0, 500, 37)))

# Q3: causal uniform attention reading a first-token indicator recovers 1/t.
T = 10; v = torch.zeros(T); v[0] = 1.0; A = torch.tril(torch.ones(T, T)); A = A / A.sum(-1, keepdim=True)
print("Q3 uniform causal attention output:", [round(x, 3) for x in (A @ v).tolist()])

# Q4: KV cache size at 128K.
per_tok = 2 * 80 * 8 * 128 * 2; print(f"Q4 {per_tok / 1024:.0f} KiB per token, {per_tok * 131072 / 2 ** 30:.1f} GiB per 128K sequence")

# Q5: receptive field of stacked sliding windows (small example: window 4, 5 layers).
def reach(window, layers, S=64):
    x = torch.zeros(S, requires_grad=True); h = x
    mask = torch.zeros(S, S, dtype=torch.bool)
    for i in range(S): mask[i, max(0, i - window + 1):i + 1] = True
    for _ in range(layers): h = (mask.float() / mask.sum(-1, keepdim=True)) @ h
    h[-1].backward(); return int((x.grad != 0).sum())
print("Q5 positions reaching the last token, window 4, 1 vs 5 layers:", reach(4, 1), reach(4, 5), "(5 x 3 + 1 =", 5 * 3 + 1, ")")
print("Q5 theoretical reach of Mistral 7B:", 32 * 4096)

# Q8: bfloat16 and float16 cannot represent large RoPE angles.
m = 50_000.0
for dt in (torch.bfloat16, torch.float16, torch.float32):
    a = torch.tensor(m + 0.7, dtype=dt).item()
    print(f"Q8 {str(dt):15s}: angle {m + 0.7} stored as {a}, cos error {abs(math.cos(a) - math.cos(m + 0.7)):.3f}")
pos = torch.arange(250, 262, dtype=torch.bfloat16); print("Q8 bfloat16 positions 250..261:", pos.tolist())
```


### Worked chains on context extension and long-context theory

**Q10 (math). "How does YaRN rescale a rotary frequency, and what trade-off does it make?"** Write $\theta_k$ for the angle step of pair $k$, $\lambda_k=2\pi/\theta_k$ for its wavelength in tokens, and $s>1$ for the context-length multiplier. The approximate number of training turns is $r_k=L/\lambda_k$ for training length $L$. If $r_k<1$, the observed angles lie within a single arc. Even for $r_k\ge1$, the training offsets are discrete and may leave gaps. YaRN sets

```math
\theta'_k=(1-\gamma(r_k))\theta_k/s+\gamma(r_k)\theta_k,
```

where $\gamma$ increases from zero to one between the lower and upper turn thresholds. Below the lower threshold, interpolation keeps the angles close to the training extent. Above the upper one, the angle step remains $\theta_k$, so neighboring positions retain their original phase difference. Uniform position interpolation shrinks that local difference even for the fastest pair, while changing only the RoPE base to preserve that pair can let some intermediate pairs run beyond their training arcs. The laboratory illustrates the trade-off at $s=8$ for one frequency layout. YaRN also multiplies attention logits by $(0.1\ln s+1)^2$, a calibration rule fitted to the models in the original experiments.

**Q11 (depth). "Why do long-context models use RoPE bases of 500,000 or more?"** Two arguments. Slower rotations keep more pairs on their trained arcs during extension. And Men et al. (2024) showed that the expected advantage of a similar key over a random key at distance $m$ is proportional to $B_m=\sum_i\cos(m\theta_i)$, which must stay nonnegative up to the desired context; that requires a minimum base growing with length, about $2.7\times10^4$ for 4K, $6.4\times10^5$ for 32K and $7.8\times10^6$ for 128K at head dimension 128 (the laboratory reproduces the first values to within 7 percent). With base 10,000, $B_m$ turns negative at distance 1,707. A model trained with too small a base can have low long-range perplexity yet fail retrieval at those ranges; the bound is per layer and heuristic, so verify with retrieval tests rather than perplexity.

**Q12 (depth). "Does RoPE help because attention decays with distance?"** Probably not. Fixed-content scores under RoPE do not decay monotonically (this chapter's periodic counterexample), and Barbero et al. (2024) found that Gemma 7B uses its highest frequencies to build positional heads (previous-token, diagonal) and puts most of its query–key norm into the lowest, slowly rotating frequencies, which act as approximately position-free semantic channels that drift over long contexts. Removing rotation from the lowest frequencies (p-RoPE) kept or improved perplexity in their from-scratch experiments. Partial rotation is also common for engineering reasons (MLA's decoupled component, Qwen3-Next rotating 64 of 256 dimensions).

**Q13 (depth). "A NoPE model generalises well on short algorithmic tasks but degrades on long documents. Why?"** A causal NoPE layer can recover position by uniform attention to an indicator, producing $1/t$; neighbouring positions differ by a relative $1/t$, which falls below activation precision quickly ($t=190$ in bf16 and 1,464 in float16 in the laboratory). Late positions are therefore only coarsely ordered, and uniform-attention signals are also subject to dilution. Use NoPE alongside positional layers, for example local RoPE layers that handle fine order, and evaluate ordering-sensitive tasks at the target length.

**Q14 (design). "Design the attention layout of a model that must serve 128K contexts within a fixed memory budget."** Start from the cache formula: with a fraction $f$ of global layers and window $w$, the cache is $f+(1-f)w/S$ of an all-global model, 0.17 for Gemma 3's five local layers of window 1,024 per global layer at 128K. Choose GQA or MLA for the global layers (Chapter 18), a large RoPE base for global layers and a small one for local layers (Gemma 3 uses 1,000,000 and 10,000), YaRN or interpolation for the final extension, and continued training on long documents. Validate on RULER-type tasks that separate retrieval, multi-hop tracing and aggregation, because a single needle test passes even when the long-range pathway is too narrow for aggregation.

**Q15 (debugging). "Your 128K model scores 100 percent on needle-in-a-haystack and 40 percent on a multi-key retrieval task at the same length. What do you conclude?"** The model can retrieve the single needle in the test as run. The two scores alone cannot say whether the harder task fails because of position, competing keys, limited global attention, or limited practice during training. Hold the evidence depth fixed while adding distractors. Then hold the number of keys fixed and move the evidence across positions. A drop in the first experiment suggests competition among keys, while a drop in the second points to a position or attention-window effect. Several mechanisms can occur together. Compare a model or attention setting that changes one suspected cause at a time.

## Exercises

**Exercise 17.1.** Show that $\mathrm{PE}(p)^\top\mathrm{PE}(p+k)=\sum_j\cos(\omega_jk)$.

*Solution.* Each pair contributes $\sin(\omega p)\sin(\omega(p+k))+\cos(\omega p)\cos(\omega(p+k))=\cos(\omega k)$ by the cosine difference formula.

**Exercise 17.2.** For RoPE with head dimension 128 and base 10,000, how many frequency pairs complete at least one rotation within 8,192 positions?

*Solution.* Pair $k$ completes $8192\cdot10000^{-2k/128}/(2\pi)$ turns; this is at least 1 when $10000^{2k/128}\le8192/2\pi\approx1304$, i.e. $k\le\frac{128}{2}\cdot\frac{\ln1304}{\ln10000}\approx49.9$, so pairs $0$ to $49$: 50 of 64.

**Exercise 17.3.** Verify that the NTK-aware base $b'=bs^{d/(d-2)}$ leaves the highest frequency unchanged and divides the lowest by $s$.

*Solution.* $\theta_0=b'^0=1$. $\theta_{d/2-1}=b'^{-(d-2)/d}=b^{-(d-2)/d}s^{-1}$.

**Exercise 17.4.** A batched generation server left-pads prompts and uses column indices as positions. Two identical prompts in different batches give different outputs. Explain and fix.

*Solution.* The prompts receive different absolute positions depending on padding, which changes RoPE rotations or absolute embeddings. Compute positions from the attention mask (cumulative sum minus one) and pass them explicitly.

**Exercise 17.5.** Transformer-XL with 16 layers and segment length 512: what is the maximum dependency length, and what memory does the cache add per sequence for width 1,024 in fp16?

*Solution.* About $16\cdot512=8192$ tokens. The cache stores one segment of hidden states per layer: $16\cdot512\cdot1024\cdot2$ bytes $=16$ MiB.


**Exercise 17.6.** For $d=128$, $b=10{,}000$ and $L=4{,}096$, which pair index is the first whose wavelength exceeds the training length?

*Solution.* $\lambda_k=2\pi\cdot10^{4\cdot2k/128}>4096$ gives $2k/128>\log_{10}(4096/2\pi)/4\approx0.7036$, so $k>45.0$: pairs 46 to 63, which are the 18 partially trained pairs.

**Exercise 17.7.** Under YaRN with $\alpha=1$, $\beta=32$, a pair completes 8 turns in training. By what factor is its frequency divided for $s=8$?

*Solution.* $\gamma=(8-1)/31=0.226$, so $\theta'=(0.774/8+0.226)\theta=0.323\theta$, a division by about 3.1.

**Exercise 17.8.** Compute YaRN's logit multiplier for $s=4$ and $s=32$.

*Solution.* $(0.1\ln4+1)^2=1.296$ and $(0.1\ln32+1)^2=1.813$.

**Exercise 17.9.** A model has 48 layers, of which every fourth is global, and the rest use a 4,096-token window. What fraction of an all-global cache does it need at 32K and at 1M tokens?

*Solution.* $f=0.25$: at 32,768 tokens $0.25+0.75\cdot4096/32768=0.344$; at 1,048,576 tokens $0.25+0.75\cdot4096/1048576\approx0.253$. The global layers dominate at long lengths.

## Fundamentals and follow-up

### Position and order

**Fundamentals.** The tokens A and B have identical content embeddings. If attention sees those embeddings and no position-dependent input or mask, can a query distinguish them by their keys?

**Follow-up.** A rotary position encoding in two dimensions uses a rotation $R_i$ through angle $i\theta$ at position $i$. Show that the dot product of $R_iq$ and $R_jk$ depends on $j-i$.

### Worked solutions

**Fundamentals.** Both keys are the same because the same projection is applied to equal inputs. Their scores and weights are equal in the row.

**Follow-up.** Here $q$ and $k$ are the unrotated query and key. Moving the first rotation through the transpose gives $q^\top R_i^\top R_j k$. Transposing a rotation reverses its angle, and multiplying rotations adds angles. The middle matrix therefore rotates through $(j-i)\theta$.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Deep Learning (Fall 2026)](source:C02); [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Foundations of Large Language Models* ([B09](source:B09)) discusses positional encodings and long-context modelling; *Dive into Deep Learning* ([B02](source:B02)) implements sinusoidal encodings. Primary sources: Vaswani et al. (2017); Shaw, Uszkoreit, and Vaswani (2018); Dai et al., "Transformer-XL" (2019); Raffel et al. (2020) for T5 relative buckets; Su et al., "RoFormer" (2021); Press, Smith, and Lewis, "Train short, test long" (2022) for ALiBi; Chen et al., "Extending context window of large language models via positional interpolation" (2023); Peng et al., "YaRN" (2023); Kazemnejad et al. (2023) on NoPE; Liu et al., "Lost in the middle" (TACL 2024); Xiao et al., "Efficient streaming language models with attention sinks" (2024); Beltagy, Peters, and Cohan, "Longformer" (2020); Zaheer et al., "Big Bird" (2020). For the later sections: Peng et al., "YaRN" (2023); Ding et al., "LongRoPE" (2024) and Shang et al., "LongRoPE2" (2025); Men et al., "Base of RoPE bounds context length" (2024); Barbero et al., "Round and round we go! What makes rotary positional encodings useful?" (2024); Kazemnejad et al., "The impact of positional encoding on length generalization in transformers" (2023); Nakanishi, "Scalable-softmax is superior for attention" (2025); Gemma Team, "Gemma 3 technical report" (2025); OpenAI, gpt-oss model card (2025); Hsieh et al., "RULER" (2024).
