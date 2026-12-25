# Attention and the Transformer

Suppose you see the fragment “the keys on the table” and need to work out what is on the table. The word “keys” gives a more useful clue than “the”. Attention gives a model a way to assign different weights to those clues. Each position asks its own question, scores the available positions, and combines what they contribute.

The scores depend on the input. The rules about which positions are available depend on the task. A model predicting the next word, for instance, must work from what has appeared so far. We will build one weighted lookup first and then apply it to a whole sequence.

## Why attention

Before attention, a translation model typically read the source sentence with a recurrent network, which updates one fixed-size state vector token by token, and handed the final state to a second network that wrote the translation. Everything the decoder knew about a 40-word sentence had to fit in that one vector, and information from early words had to survive dozens of updates. Quality fell as sentences grew. The attention mechanism of Bahdanau et al. (2015) removed this bottleneck: at every output step the decoder computed a weighted average of *all* encoder states, with weights that depended on what it was currently generating. When translating a verb, it could put most of its weight on the source verb, wherever that verb sat in the sentence. The Transformer applied the same idea within a sequence (self-attention) and dropped recurrence altogether. Three properties made this decisive: any two positions interact in one step, so the path length between them is constant; the computation over all positions is a few large matrix multiplications, so training parallelizes across the sequence; and the mixing weights depend on the content, so the same layer can route information differently for every input.

## Scaled dot-product attention

### Queries, keys, and values

Given a query $q\in\mathbb{R}^{d_k}$ and a set of key-value pairs $(k_j,v_j)$ with $k_j\in\mathbb{R}^{d_k}$ and $v_j\in\mathbb{R}^{d_v}$, attention returns

```math
\mathrm{Attn}(q,K,V)=\sum_j\alpha_jv_j,\qquad\alpha_j=\frac{\exp(q^\top k_j/\sqrt{d_k})}{\sum_{j'}\exp(q^\top k_{j'}/\sqrt{d_k})}.
```

It is a soft dictionary lookup: the query is compared with every key, the comparison scores are turned into a probability distribution by softmax, and the output is the corresponding average of values. In matrix form, for $n$ queries and $m$ keys,

```math
\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\Big(\frac{QK^\top}{\sqrt{d_k}}\Big)V,\qquad Q\in\mathbb{R}^{n\times d_k},\ K\in\mathbb{R}^{m\times d_k},\ V\in\mathbb{R}^{m\times d_v},
```

with the softmax applied to each row of the $n\times m$ score matrix.

**Why separate queries, keys, and values.** In self-attention all three come from the same tokens, $Q=XW_Q$, $K=XW_K$, $V=XW_V$, but they play different roles. The query encodes what a token is looking for, the key what a token offers for matching, and the value what it contributes if selected. Using one representation for all three would force "what I match on" to equal "what I transmit" and make the score matrix symmetric, $XX^\top$, but its row-normalized attention weights need not be symmetric: the two rows can have different normalization constants. Separate projections let attention be asymmetric and let the matching criterion differ from the content passed on: a pronoun's query can look for nouns, while the noun's value carries its meaning.

**Attention as weighted averaging.** Each output row is a convex combination of value vectors: the weights are positive and sum to one. Attention can therefore only interpolate among the values it sees; it cannot amplify or negate them, which is one reason it is paired with MLPs, residual connections, and output projections. The softmax creates competition: increasing one score decreases every other weight. Identical copies receive equal individual weights, but duplicating a key also increases their combined softmax mass relative to other keys, and a token cannot be attended to "more than fully", so a head that has nothing useful to attend to must still put its weight somewhere, often on a first or delimiter token (an "attention sink"; Xiao et al., 2024).

**A first example with numbers.** Take $d_k=2$, the query $q=(1,1)$, three keys $k_1=(1,0)$, $k_2=(0,1)$, $k_3=(1,1)$, and scalar values $v=(1,2,3)$. The dot products are $1,1,2$, and dividing by $\sqrt2$ gives scores $0.707,0.707,1.414$. Exponentiating gives $2.028,2.028,4.113$, which sum to $8.169$, so the weights are $0.248,0.248,0.503$. The output is $0.248\cdot1+0.248\cdot2+0.503\cdot3\approx2.255$. The third key matches the query best, so it gets about half the weight, but the other two still contribute. Replace the query by $(10,10)$ and the scores become $7.07,7.07,14.1$: almost all the weight moves to the third key and the output approaches 3. The length of the query acts as an inverse temperature, which is why the scale of the scores matters so much in what follows.

### Why scale by $\sqrt{d_k}$

Take one query vector and one key vector. Let $q_j$ and $k_j$ be their coordinates at position $j$, for $j=1,\ldots,d_k$, where $d_k$ is the key width. To estimate the score scale at initialization, suppose all these coordinates are independent, with mean zero and variance one. The product $q_jk_j$ then has mean zero. Its second moment is $\mathbb E[q_j^2]\mathbb E[k_j^2]=1$ by independence, so its variance is one. The symbol $\mathbb E$ denotes average over the initialization draws.

The dot product $\sum_{j=1}^{d_k}q_jk_j$ adds $d_k$ independent terms, so its variance is $d_k$ and its standard deviation is $\sqrt{d_k}$. Dividing by $\sqrt{d_k}$ gives a score with variance one under this model. For width 64, the unscaled score has standard deviation eight. Where the differences between scores are large, exponentiation in the softmax can make one key take almost all the weight, and the gradient through the corresponding near-saturated probabilities becomes small. The scaling sets an initial reference scale. Learned queries and keys can be correlated and can have different variances, so the resulting logit distribution still depends on the trained projections.

### When key length changes the ranking

A dot product measures direction and length together. For nonzero vectors, write it as

```math
q^\top k=\lVert q\rVert_2\lVert k\rVert_2\cos\vartheta ,
```

where $\vartheta$ is the angle between the two vectors. A scaled dot product divides by the same positive $\sqrt{d_k}$ for every key, so it leaves their order unchanged. Cosine similarity divides by the product of their lengths, so it ranks keys by direction alone.

Let $q=(1,0)$ and compare $k_1=(1,0)$ with $k_2=(2,2)$. Their scaled dot products are $1/\sqrt2$ and $2/\sqrt2$, so the second key gets the larger softmax probability. Yet the first key points exactly in the query's direction and has cosine 1. The second key's cosine is $2/\sqrt{2^2+2^2}=1/\sqrt2$, so normalization reverses the order. Replacing the query with $3q$ leaves the dot-product ranking unchanged and triples the logit difference, making the distribution more concentrated. It leaves cosine scores unchanged. A learned multiplier on cosine scores can control concentration without recovering the original vector lengths.

For a zero vector the cosine formula is undefined. If a system may produce zero queries or keys, specify its policy before implementing normalization, such as assigning the zero vector a zero normalized representation with an epsilon-clamped denominator. This assigns a calculation to an input that has no direction.

### Gradients of attention

For one attention head, $S=QK^\top/\sqrt{d_k}$ contains the scores, $P$ contains their row-wise softmax probabilities and $O=PV$ contains the output vectors. Let $L$ be the scalar loss. For an intermediate array $X$, write $\bar X$ for its array of partial derivatives of $L$, with the same shape as $X$.

To see how a single row is differentiated, let $s_j$ be its score at key $j$ and let $p_j=e^{s_j}/\sum_k e^{s_k}$ be the corresponding probability. Changing $s_j$ changes one exponential in the denominator and only the numerator for key $j$. The quotient rule gives $`\partial p_k/\partial s_j=p_k(\mathbf{1}_{k=j}-p_j)`$, where $`\mathbf{1}_{k=j}`$ is one when the indices agree and zero otherwise. The chain rule sums over key index $k$. The resulting score derivative is $p_j(\bar p_j-\sum_k p_k\bar p_k)$.

The remaining matrix derivatives follow by applying the chain rule to a dot product. For example, $O_{ia}=\sum_j P_{ij}V_{ja}$, where $i$ is the query index, $j$ the key index and $a$ the value-feature index. A change to $V_{ja}$ affects output coordinate $a$ at every query $i$, weighted by $P_{ij}$. Thus $\bar V_{ja}=\sum_iP_{ij}\bar O_{ia}$, or $\bar V=P^\top\bar O$. Following the same dot-product rule through both factors of each multiplication gives

```math
\bar V=P^\top\bar O,\qquad\bar P=\bar OV^\top,\qquad\bar S_{ij}=P_{ij}\Big(\bar P_{ij}-\sum_kP_{ik}\bar P_{ik}\Big),\qquad\bar Q=\frac{\bar SK}{\sqrt{d_k}},\qquad\bar K=\frac{\bar S^\top Q}{\sqrt{d_k}}.
```

The third formula applies the softmax derivative to each row. Substitute $\bar P_{ij}=\sum_a\bar O_{ia}V_{ja}$ into its weighted row sum and swap the two finite sums. The inner sum $\sum_j P_{ij}V_{ja}$ is $O_{ia}$. The row sum is therefore $\sum_a\bar O_{ia}O_{ia}$, which can be computed without storing the probability row. The backward pass costs about twice the forward pass, and a naive implementation must store $P$, which is $n\times m$ per head.

## Self-attention on a sequence

### Shapes

For a batch of $B$ sequences of length $S$ and width $D$, with $H$ heads of dimension $d_h=D/H$:

```math
X\in\mathbb{R}^{B\times S\times D}\xrightarrow{W_Q,W_K,W_V}Q,K,V\in\mathbb{R}^{B\times H\times S\times d_h}\xrightarrow{QK^\top}\text{scores}\in\mathbb{R}^{B\times H\times S\times S}\xrightarrow{\text{softmax}\cdot V}\mathbb{R}^{B\times H\times S\times d_h}\xrightarrow{\text{concat},W_O}\mathbb{R}^{B\times S\times D}.
```

The projections are ordinary linear layers producing $(B,S,D)$, reshaped to $(B,S,H,d_h)$ and transposed to $(B,H,S,d_h)$ so that heads become a batch dimension. In practice the three projections are fused into one matrix of shape $D\times3D$, one larger matrix multiplication instead of three.

### Permutation equivariance and the need for position

Consider self-attention without positional information or a fixed attention mask. Let $P$ be a permutation matrix, which rearranges the rows of a sequence $X$. Since the same projection is applied separately to each row, rearranging $X$ rearranges queries, keys, and values in the same way: $Q'=PQ$, $K'=PK$, and $V'=PV$. If the original score matrix is $S=QK^\top/\sqrt{d_k}$, the new one is $S'=PSP^\top$. Its rows and columns are both rearranged. Row-wise softmax commutes with these rearrangements: moving a column within a row moves its numerator, while the sum in the denominator is unchanged. Therefore, if the original attention weights are $A$, the new weights are $PAP^\top$. The new output is $(PAP^\top)(PV)=PAV$ because $P^\top P=I$. So output rows move with input rows. This is permutation equivariance.

With global averaging, these two arrangements would yield the same result. A model that needs to distinguish “dog bites man” from “man bites dog” must use order somewhere. A causal mask already makes each position's visible prefix depend on its place in the sequence. Explicit position representations can provide additional information about order and distance.

### Giving attention a sense of order

There are two common ways to tell attention where each token sits.

**Absolute position vectors.** Add a vector $e_i$ that depends only on the position $i$ to each token's embedding before the first layer. The original Transformer used fixed sinusoids: coordinate pair $(2c,2c+1)$ of $e_i$ is $(\sin(i\omega_c),\cos(i\omega_c))$ with frequencies $\omega_c=10000^{-2c/D}$, from fast to very slow. Other models learn one vector per position. Learned vectors cannot represent positions beyond the longest one seen in training, and both methods mix "what" and "where" into the same vector, so the model must learn to separate them.

**Rotary position embedding (RoPE).** Most current decoders instead rotate the query and key of each token by an angle proportional to its position. It is easiest to see in two dimensions. Write $R(\phi)$ for the rotation of the plane by angle $\phi$,

```math
R(\phi)=\begin{pmatrix}\cos\phi&-\sin\phi\\ \sin\phi&\cos\phi\end{pmatrix}.
```

A query at position $m$ becomes $R(m\theta)q$ and a key at position $n$ becomes $R(n\theta)k$, for a fixed frequency $\theta$. Their dot product is

```math
\big(R(m\theta)q\big)^\top R(n\theta)k=q^\top R(m\theta)^\top R(n\theta)k=q^\top R\big((n-m)\theta\big)k ,
```

because the transpose of a rotation is the rotation by the opposite angle, and rotations by two angles compose into a rotation by their sum. The score depends on the positions only through the offset $n-m$. Shifting the whole sequence by any amount leaves every score unchanged, so the model sees relative positions without having to learn them. For example, with $q=k=(1,0)$, $\theta=0.1$, $m=3$ and $n=5$, the score is $\cos(0.2)\approx0.980$; with $m=13$ and $n=15$ it is again $0.980$.

In $d_h$ dimensions, RoPE splits the query and key into $d_h/2$ coordinate pairs and rotates pair $c$ at its own frequency $\theta_c=b^{-2c/d_h}$, with base $b$ commonly 10,000 or larger. Fast pairs distinguish nearby positions, and slow pairs vary over long distances. Values are not rotated, so position changes which tokens are attended to but not what they contribute. Chapter 17 develops RoPE further, including why its frequencies are rescaled to extend the context length.

```python
import math
import numpy as np

def p16_rotate(vector, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]]) @ vector

p16_q = p16_k = np.array([1.0, 0.0])
p16_scores = [p16_rotate(p16_q, m * 0.1) @ p16_rotate(p16_k, n * 0.1) for m, n in [(3, 5), (13, 15), (103, 105)]]
assert np.allclose(p16_scores, math.cos(0.2)) and round(p16_scores[0], 3) == 0.980
p16_rng = np.random.default_rng(1602)
p16_qr, p16_kr = p16_rng.normal(size=2), p16_rng.normal(size=2)
for p16_shift in (0, 7, 1000):                      # a random pair: only the offset matters
    p16_value = p16_rotate(p16_qr, (2 + p16_shift) * 0.3) @ p16_rotate(p16_kr, (9 + p16_shift) * 0.3)
    assert math.isclose(p16_value, p16_qr @ p16_rotate(p16_kr, 7 * 0.3))
print("RoPE score depends only on the offset:", round(p16_scores[0], 4))
```

### Causal masking

An autoregressive model must not let position $i$ see positions $j>i$. The causal mask adds $-\infty$ to scores above the diagonal before the softmax:

```math
S_{ij}\leftarrow\begin{cases}S_{ij}&j\le i,\\-\infty&j>i,\end{cases}
```

so $e^{-\infty}=0$ and those weights vanish exactly. For $S=4$ the allowed pattern is lower triangular: position 1 sees itself, position 4 sees all four. Masking happens before the softmax; masking after it, by zeroing weights, would leave rows that no longer sum to one. A finite negative sentinel only approximates exclusion. If some entries have ordinary scores, the masked exponentials may round to zero, depending on the format and the score differences. If a row is entirely filled with the same finite sentinel, softmax gives a uniform row: subtracting the row maximum produces zeros, and their exponentials are all one. Filling the row with $-\infty$ can instead give an undefined result because normalization divides by zero, or because a stable implementation computes $-\infty-(-\infty)$. Decide how to handle an empty row explicitly. One choice is to skip it and return a zero output for it, then exclude any corresponding padded query from the loss. Another is to ensure that each query which contributes to the loss has at least one valid key. Include an all-masked row in tests of the implementation.

Causal attention still trains in parallel. Every position's prediction is computed in one pass, with the mask preventing information from the future, and teacher forcing supplies the true prefix for all positions at once. A sequence of $S$ tokens supplies $S-1$ adjacent next-token targets within that sequence. A setup can supply an additional target by including another token, such as an end-of-sequence token, or by reading the next token from a longer stream.

### Padding masks and their combination

Batches pad sequences to a common length. Padded keys must receive no attention, so a key-padding mask adds $-\infty$ to the scores of columns corresponding to padding. Its shape is $(B,1,1,S)$, broadcast over heads and queries; the causal mask has shape $(1,1,S,S)$, broadcast over batch and heads; combining them is an elementwise logical AND of "allowed" masks, or a sum of additive masks. Outputs at padded query positions are garbage and must be excluded from the loss. Left padding is convenient for batched generation in decoder-only models, because all sequences then end at the same position, but position indices must then start at each sequence's first real token (Chapter 44). Sequence packing places several documents in one row without padding and uses a block-diagonal causal mask so documents do not attend to each other. Resetting position IDs alone does not isolate documents.

### Cross-attention

In an encoder-decoder model, decoder queries attend to encoder keys and values: $Q=X_{\text{dec}}W_Q$, $K=X_{\text{enc}}W_K$, $V=X_{\text{enc}}W_V$. The score matrix is $S_{\text{dec}}\times S_{\text{enc}}$ and needs no causal mask over the encoder. Cross-attention also connects text to images in diffusion models, queries to latent arrays in Perceivers (Chapter 21), and language models to retrieved passages.

## Multi-head attention

### Definition

Multi-head attention runs $H$ attention operations in parallel on different learned projections and concatenates the results:

```math
\mathrm{head}_h=\mathrm{Attn}(XW_Q^{(h)},XW_K^{(h)},XW_V^{(h)}),\qquad\mathrm{MHA}(X)=\mathrm{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_H)\thinspace W_O,
```

with $W_Q^{(h)},W_K^{(h)},W_V^{(h)}\in\mathbb{R}^{D\times d_h}$ and $W_O\in\mathbb{R}^{D\times D}$. One head produces one attention distribution per query, a single weighted average; with several heads, a token can simultaneously attend to its syntactic head, to a coreferent noun, and to the previous token. Each head works in a $d_h$-dimensional subspace, so the total cost is about the same as one full-width head.

**Why an output projection.** Concatenating heads places each head's output in its own block of coordinates. $W_O$ mixes them back into the residual stream's basis, and it can be read as a sum of per-head projections, $`\mathrm{MHA}(X)=\sum_h\mathrm{head}_hW_O^{(h)}`$, each head writing its own update into the stream. The combination $W_V^{(h)}W_O^{(h)}$ is the head's "OV circuit" and $W_Q^{(h)}W_K^{(h)\top}$ its "QK circuit" in mechanistic interpretability (Chapter 59).

**Head dimension and count.** With $D$ fixed, more heads means smaller $d_h$. Too small a $d_h$ limits each head's rank: a head's score matrix $QK^\top$ has rank at most $d_h$, so very small heads cannot express rich attention patterns (Bhojanapalli et al., 2020). Too few heads limits the number of independent patterns. Common choices keep $d_h$ at 64 or 128. Studies of trained models found many heads can be pruned with little loss (Michel et al., 2019), but heads are not individually interpretable in general.

### Parameters, compute, and memory

**Parameters.** $W_Q$, $W_K$, $W_V$, and $W_O$ are each $D\times D$, so standard multi-head attention has $4D^2$ weights (plus $4D$ biases if used), independent of $H$ and $S$. With the $8D^2$ of the MLP, a Transformer layer has about $12D^2$ parameters, so a model with $L$ layers has about $12LD^2$ non-embedding parameters: for $L=32$ and $D=4096$, about 6.4 billion.

**FLOPs.** For one sequence of length $S$, the projections cost $2\cdot4SD^2=8SD^2$ FLOPs. The scores $QK^\top$ cost $2S^2D$ (summed over heads, $H\cdot2S^2d_h$), and $PV$ another $2S^2D$, so the attention core costs $4S^2D$. The ratio of core to projection cost is $S/(2D)$: for $S=2048$ and $D=4096$ the core is about 25% of the projections, for $S=32{,}768$ it is four times larger. With a causal mask, efficient kernels skip the upper triangle and do about half the core work.

**Memory.** Naively materializing the scores and probabilities takes $B\cdot H\cdot S^2$ elements each. For $B=8$, $H=32$, $S=4096$ in 16-bit precision, that is $8\cdot32\cdot4096^2\cdot2$ bytes $=8$ GiB per layer for the scores alone, which motivates kernels that never store them (FlashAttention, Chapter 39). At inference, keys and values of past tokens are cached, $2\cdot S\cdot D$ values per layer per sequence (Chapter 18).

### Sharing keys and values: the KV cache, MQA and GQA

A decoder generates one token at a time. At step $t$, the new token needs its own query and the keys and values of all earlier tokens. The earlier keys and values do not change, because a causal model never lets an earlier token see a later one. Recomputing them at every step would waste work, so they are stored: this is the **KV cache**. Earlier queries are never needed again, which is why queries are not cached.

The cache is often the largest memory cost of serving. Per token it holds a key and a value of width $d_h$ for every key-value head in every layer:

```math
\text{cache bytes per token}=2\cdot L\cdot n_{\mathrm{kv}}\cdot d_h\cdot b ,
```

where $L$ is the number of layers, $n_{\mathrm{kv}}$ the number of key-value heads and $b$ the bytes per number. In standard multi-head attention $n_{\mathrm{kv}}=H$. For a model with 80 layers, 64 heads of width 128 and 16-bit numbers, that is $2\cdot80\cdot64\cdot128\cdot2\approx2.6$ MB per token, or 10 GiB for one 4,096-token sequence.

**Multi-query attention (MQA)** keeps $H$ query heads but only one shared key head and one shared value head, so $n_{\mathrm{kv}}=1$. **Grouped-query attention (GQA)** is the compromise used by most current models: the $H$ query heads are split into $n_{\mathrm{kv}}$ groups, and each group shares one key and one value head. With 8 groups in the example above, the cache shrinks by $64/8=8$, to about 0.33 MB per token or 1.25 GiB per 4,096-token sequence. Decoding one token is usually limited by memory bandwidth, because every step must read the entire cache, so a smaller cache also means faster generation and larger batches. The cost is some quality, since queries in one group must share what they can retrieve. Ainslie et al. (2023) showed that GQA keeps quality close to full multi-head attention, and that a trained multi-head checkpoint can be converted by averaging the key and value heads within each group and training briefly.

```python
p16_mha_bytes = 2 * 80 * 64 * 128 * 2
p16_gqa_bytes = 2 * 80 * 8 * 128 * 2
assert p16_mha_bytes == 2_621_440 and p16_gqa_bytes == 327_680
assert p16_mha_bytes * 4096 / 2**30 == 10.0 and p16_gqa_bytes * 4096 / 2**30 == 1.25
print("KV cache per token: MHA", p16_mha_bytes, "bytes, GQA with 8 groups", p16_gqa_bytes, "bytes")
```

### Attention as a dynamic graph

Attention defines, for each input, a weighted directed graph over tokens whose edge weights are the attention probabilities. A graph neural network passes messages along a fixed graph; self-attention is message passing on a complete graph whose edge weights are computed from node features, and Transformers are graph networks on fully connected graphs (Chapter 49). Masks restrict the graph: causal, sliding-window, block-sparse, or a given adjacency.

### Attention weights are not explanations

Attention weights show where information was gathered from in one layer and head, not why the model produced its output. Weights do not account for value norms (a heavily attended token with a small value vector contributes little), for the subsequent output projection and MLPs, or for the mixing across layers, which makes the identity of "token $j$" at later layers ambiguous. Jain and Wallace (2019) showed that very different attention distributions can produce the same prediction. Attention rollout, attention-times-gradient methods, and causal interventions are better tools (Chapter 59).

### Attention dropout and regularization

Some models apply dropout to the attention probabilities, randomly removing edges of the attention graph, and to the residual branches. Large pretrained language models usually disable both during pretraining; fine-tuning on small data may use them.

## The Transformer block

Attention alone is not a complete layer. Each Transformer block combines a token-mixing sublayer (multi-head attention, which moves information between positions) with a channel-mixing sublayer (a position-wise MLP, which transforms each token's representation independently), each wrapped with a residual connection and a normalization. The original post-norm block is

```math
U=\mathrm{LN}\big(X+\mathrm{MHA}(X)\big),\qquad Y=\mathrm{LN}\big(U+\mathrm{MLP}(U)\big),
```

and the now-standard pre-norm block is

```math
U=X+\mathrm{MHA}(\mathrm{LN}(X)),\qquad Y=U+\mathrm{MLP}(\mathrm{LN}(U)),
```

whose identity paths make deep stacks easier to train, for reasons derived below. The residual stream carries a $D$-dimensional representation per token through the network; each sublayer reads from it and adds to it. Without the MLP, a stack of attention layers would be a stack of input-dependent averaging operations; without attention, the MLPs would never exchange information between tokens. Without residual connections, deep stacks are hard to optimize, and attention's averaging tends to make token representations increasingly similar with depth ("rank collapse"; Dong et al., 2021), which residual connections and MLPs counteract.

The original Transformer was an encoder-decoder for translation: a bidirectional encoder (self-attention without a causal mask), and a decoder with causal self-attention, cross-attention to the encoder, and an MLP in each block. BERT uses only the encoder, trained by masked-token prediction; GPT-style models use only the decoder with causal self-attention, trained by next-token prediction; T5 keeps the encoder-decoder. Chapter 33 discusses their training objectives, and Chapter 18 builds a complete modern decoder.

### Layer normalization and RMSNorm

The block above uses a normalization $\mathrm{LN}$ applied to each token's vector separately. For one token $x\in\mathbb{R}^D$, **layer normalization** subtracts the mean of its coordinates, divides by their standard deviation, and then applies a learned scale $\gamma$ and shift $\beta$, one of each per coordinate:

```math
\mathrm{LN}(x)_c=\gamma_c\,\frac{x_c-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_c,\qquad
\mu=\frac1D\sum_{c=1}^{D}x_c,\qquad
\sigma^2=\frac1D\sum_{c=1}^{D}(x_c-\mu)^2 .
```

The small constant $\epsilon$ avoids division by zero. For $x=(1,2,3,6)$, the mean is 3 and the variance $(4+1+0+9)/4=3.5$, so with $\gamma=1$ and $\beta=0$ the output is $(-1.069,-0.535,0,1.604)$. Whatever the scale of its input, the output has mean zero and unit spread before $\gamma$ and $\beta$ act. **RMSNorm**, used by most current decoders, skips the mean subtraction and the shift: it divides by the root mean square $\sqrt{\frac1D\sum_cx_c^2+\epsilon}$ and multiplies by $\gamma$. For the same $x$ the root mean square is $\sqrt{12.5}\approx3.536$, giving $(0.283,0.566,0.849,1.697)$. It is slightly cheaper and works as well in practice.

Transformers normalize over the features of one token, not over the batch as batch normalization does. Batch statistics would couple unrelated sequences, behave differently at training and inference time, and depend on padding. Over the features of one token, the computation is identical for every token in every batch, including the single token processed at each step of generation.

### The position-wise MLP

The other sublayer applies the same two-layer network to every token separately:

```math
\mathrm{MLP}(x)=W_2\,\phi(W_1x+b_1)+b_2,\qquad W_1\in\mathbb{R}^{4D\times D},\quad W_2\in\mathbb{R}^{D\times4D},
```

with a nonlinearity $\phi$, originally ReLU and now usually GELU, a smooth version of it. The hidden width $4D$ gives $8D^2$ weights, twice those of the attention projections. Many current models use a gated variant, SwiGLU: $\mathrm{MLP}(x)=W_2\big(\mathrm{SiLU}(W_1x)\odot W_3x\big)$, where $\odot$ is elementwise multiplication and $\mathrm{SiLU}(z)=z\thinspace\sigma(z)$. It has three matrices instead of two, so the hidden width is usually reduced to about $\frac83D$ to keep the count near $8D^2$: $3\cdot D\cdot\frac83D=8D^2$.

### Why pre-norm trains more easily

Write one pre-norm sublayer as $y=x+F(\mathrm{LN}(x))$, where $F$ is attention or the MLP. Its Jacobian is

```math
\frac{\partial y}{\partial x}=I+\frac{\partial F(\mathrm{LN}(x))}{\partial x}.
```

Stacking $L$ such sublayers multiplies $L$ Jacobians of the form $I+A_\ell$. Expanding the product, one term is the identity itself: the gradient of the loss reaches the first layer unchanged along the residual path, however deep the network is, and the sublayers only add corrections to it. A post-norm sublayer is $y=\mathrm{LN}(x+F(x))$. Its Jacobian is the Jacobian of the normalization times $(I+\partial F/\partial x)$, so every layer multiplies the gradient by a normalization Jacobian, and there is no path that bypasses all of them. Xiong et al. (2020) analyzed this at initialization and found that post-norm gives large gradients for the parameters near the output, which is why the original post-norm Transformer needed a learning-rate warmup, while pre-norm could train with little or none. In the random-weight illustration below, with MLP sublayers of width 256, the norm of the gradient reaching the input stays between about 134 and 146 for pre-norm stacks of 6, 24 and 96 sublayers, and grows from 139 to 368 for post-norm. This is one random initialization, not a theorem; it shows the depth dependence that the identity path removes. Pre-norm has its own cost: the residual stream is never normalized, so its scale can grow with depth, which is why pre-norm models end with a final normalization before the output layer.

```python
import math
import torch
import torch.nn.functional as F

p16_x4 = torch.tensor([1., 2., 3., 6.])
p16_ln = F.layer_norm(p16_x4, (4,), eps=0.0)
torch.testing.assert_close(p16_ln, torch.tensor([-1.0690, -0.5345, 0.0, 1.6036]), atol=1e-4, rtol=0)
p16_rms = p16_x4 / p16_x4.square().mean().sqrt()
torch.testing.assert_close(p16_rms, torch.tensor([0.2828, 0.5657, 0.8485, 1.6971]), atol=1e-4, rtol=0)
assert 3 * 4096 * (8 * 4096 // 3) <= 8 * 4096**2          # SwiGLU at width 8D/3 keeps about 8 D^2 weights

def p16_input_gradient(pre_norm, depth, width=256, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(64, width, requires_grad=True)
    h = x
    for _ in range(depth):
        w1 = torch.randn(width, 4 * width) / math.sqrt(width)
        w2 = torch.randn(4 * width, width) / math.sqrt(4 * width)
        mlp = lambda z: F.gelu(z @ w1) @ w2
        h = h + mlp(F.layer_norm(h, (width,))) if pre_norm else F.layer_norm(h + mlp(h), (width,))
    out = F.layer_norm(h, (width,)) if pre_norm else h
    (out * torch.randn_like(out)).sum().backward()
    return x.grad.norm().item()

p16_pre = [p16_input_gradient(True, d) for d in (6, 24, 96)]
p16_post = [p16_input_gradient(False, d) for d in (6, 24, 96)]
assert max(p16_pre) / min(p16_pre) < 1.2 and p16_post[-1] / p16_post[0] > 2
print("input-gradient norms, depth 6/24/96: pre-norm", [round(v) for v in p16_pre],
      "post-norm", [round(v) for v in p16_post])
```

## Deriving attention from one row to an implementation

The compact matrix formula hides three distinct operations: comparing representations, normalizing over the allowed keys, and aggregating values. An interview explanation becomes much stronger when each operation can be perturbed independently. Begin with one query and two keys, then add the batch and head axes only after the scalar example is understood. All arguments in this section concern ordinary softmax attention without dropout unless a different convention is stated.

### A complete numerical forward and backward example

Take head dimension two, query $q=(1,0)$, keys $k_1=(\sqrt2,0)$ and $k_2=(0,\sqrt2)$, and scalar values $v_1=2$, $v_2=-1$. Scaling by $\sqrt2$ produces scores $(1,0)$. Write $a=e/(e+1)$. The probabilities are $(a,1-a)$ and the output is

```math
o=2a-(1-a)=3a-1.
```

For the scalar loss $L=o$, the upstream derivative is one. Changing the first score moves probability toward the larger value; changing the second does the opposite. Applying the row-softmax derivative gives

```math
\frac{\partial L}{\partial s_1}=3a(1-a),\qquad
\frac{\partial L}{\partial s_2}=-3a(1-a).
```

Consequently the query gradient is $(3a(1-a),-3a(1-a))$. The value gradients are just the attention probabilities. These are different gradient paths: saturating the softmax can reduce the score derivatives while leaving a substantial gradient into the selected value. This is why saying that unscaled attention makes *all* attention gradients vanish is wrong. The executable check below verifies the analytic query derivative using finite differences rather than reusing the backward formula as its reference.

Now mask the second key. The output becomes exactly 2, independent of the first score, and the score derivative is zero. With only one allowed key there is no probability competition. The derivative with respect to that key's value is still one. A surprising zero query gradient in a one-token causal prefix is therefore not automatically a software bug.

### What the score scale actually controls

For independent zero-mean coordinates, the variance calculation earlier is an initialization argument. If query and key coordinates have variances $\sigma_q^2$ and $\sigma_k^2$, the scaled score variance is $\sigma_q^2\sigma_k^2$, not necessarily one. Correlation within the representations, learned norm growth, shared projections and layer-dependent normalization can change this result. A useful diagnosis measures the score distribution and the gaps between leading scores, rather than merely checking that a division by $\sqrt{d_h}$ appears in source code.

For two keys with score difference $\Delta$, the first probability is the sigmoid of $\Delta$. Its derivative with respect to that difference is $p(1-p)$, at most one quarter. If the logits are multiplied by a large constant, rows with a well-separated winner usually saturate, while rows near a tie behave differently. A scale also changes the explicit derivative from the scores to queries. The resulting parameter-gradient distribution depends on both effects, so there is no universal theorem that removing the scale decreases every realized gradient norm.

Normalization of queries and keys changes the interpretation again. Unit-norm vectors have dot products in $[-1,1]$. A learned inverse temperature can restore a wider score range, but then its growth becomes part of the stability problem. Query/key normalization, a fixed score scale and score clipping are different interventions. Clipping can have zero derivative outside its active interval; a smooth soft cap has a derivative that becomes small gradually. These changes should be evaluated separately from the exact attention algorithm used to compute the same scores.

### Symmetry, duplication and the meaning of a probability weight

Even if $Q=K$, the score matrix is symmetric but the probability matrix need not be. The denominator of row $i$ sums over scores from query $i$, and row $j$ generally has a different denominator. The symmetric score matrix with rows $(0,1)$ and $(1,2)$ produces identical probability rows, whose off-diagonal entries differ. A tied query/key representation restricts the score function; it does not make attention an undirected stochastic graph.

Duplicating evidence has another easily missed effect. Suppose one key has score $s$ and all other keys have total exponential mass $Z$. Its original mass is $e^s/(e^s+Z)$. After making $r$ identical copies, their *combined* mass is

```math
\frac{r e^s}{r e^s+Z}.
```

Their individual weights are equal, but their combined influence increases. Repeating a retrieved passage or a prompt instruction can therefore change a model's result even without adding new information. This calculation explains a mechanism, not a guarantee about the behavior of a complete trained model. Values, downstream nonlinearities and position information still matter.

An attention probability is a mixing coefficient, not a measure of factual support or causal importance. For a head output $\sum_jp_jv_j$, the direct contribution also depends on $v_j$ and the output projection. Two values can cancel. A low-probability value with large norm can matter more than a high-probability value. To ask whether a particular source matters, remove or replace it while controlling the rest of the computation, and distinguish this intervention from simply inspecting a heatmap.

## Masks as an information-flow contract

### Token positions and document identity are separate coordinates

Let each token have a logical position $p_i$, document identifier $d_i$ and validity flag $u_i$. Independent-document causal training permits a query-key edge only when

```math
A_{ij}=u_i u_j\thinspace \mathbf{1}\lbrace d_i=d_j\rbrace\thinspace \mathbf{1}\lbrace p_j\le p_i\rbrace.
```

Here the small multiplication separates three predicates; no numeric score has yet been computed. Position equality across two documents is perfectly possible. Resetting positions changes the positional representation, but without the document-identity predicate the second document can still read the first. Conversely, adding a constant to every position in an isolated pure-RoPE document does not change its relative scores. This is an architectural statement about the graph, not a formatting convention in the data loader.

For cached chunks, the query array may have length $C$ while the key array has length $P+C$, with $P$ cached tokens. Query row $i$ has absolute position $P+i$, so its causal rule is $j\le P+i$. A triangular mask with its diagonal at $j=i$ blocks most of the valid prefix. Chapter 44 gives a picture and an end-to-end cache test. The important habit is to write down positions before asking an API to infer the mask from array sizes.

With prefix language modelling, the prefix tokens may attend bidirectionally within the prefix, while response tokens attend to the whole prefix and to preceding response tokens. This is a different graph from ordinary causal attention. A target loss mask says which outputs contribute to training; it does not determine which edges attention may use. Confusing these two masks can allow an answer token into its own input context while still producing a numerically valid cross-entropy loss.

### Test packing and caching with zero scores

When every allowed score is zero, attention averages the allowed values uniformly. That makes it possible to reason about the return value by inspecting just the mask. Consider a packed row with two documents. The documents have values $(2,6)$ and $(100,200)$, and each restarts its positions at $(0,1)$. The position-1 query in the second document can read values 100 and 200, so its output is 150. A mask that checks only positions also admits both values from the first document and gives 77. Adding a different delimiter to the input would not change the mask's mistake.

For a cache with two old keys and a chunk with two new keys, use key positions $(0,1,2,3)$ and query positions $(2,3)$. Set the values to $(2,4,8,16)$. The first query may read the first three keys, so its output is $14/3$. The second may read all four and returns $30/4$. A lower-triangular mask built from the row indices of the $2\times4$ array instead admits one key in the first row and two in the second, giving outputs 2 and 3. That mask uses row numbers as if the queries began the sequence.

```python
import torch

def causal_edges(q_position, k_position, q_document, k_document):
    within_document = q_document[:, None] == k_document[None, :]
    at_or_before = k_position[None, :] <= q_position[:, None]
    return within_document & at_or_before

def zero_score_attention(values, allowed):
    # All rows in these fixtures have at least one key.
    probabilities = allowed / allowed.sum(dim=-1, keepdim=True)
    return probabilities @ values

position = torch.tensor([0, 1, 0, 1])
document = torch.tensor([0, 0, 1, 1])
edges = causal_edges(position, position, document, document)
values = torch.tensor([2., 6., 100., 200.], requires_grad=True)
packed = zero_score_attention(values, edges)
torch.testing.assert_close(packed, torch.tensor([2., 4., 100., 150.]))
torch.testing.assert_close(zero_score_attention(values, position[:, None] >= position)[-1],
                           torch.tensor(77.))
packed[-1].backward()
torch.testing.assert_close(values.grad, torch.tensor([0., 0., .5, .5]))

q = torch.tensor([2, 3])
k = torch.arange(4)
edges = causal_edges(q, k, torch.zeros_like(q), torch.zeros_like(k))
values = torch.tensor([2., 4., 8., 16.])
torch.testing.assert_close(zero_score_attention(values, edges), torch.tensor([14/3, 30/4]))
torch.testing.assert_close(zero_score_attention(values, torch.ones((2, 4), dtype=torch.bool).tril()),
                           torch.tensor([2., 3.]))
```

### Empty rows need an explicit semantic choice

A row with no allowed keys has no normalized probability distribution. Replacing forbidden logits by a finite negative number does not solve this: if every logit is equal, softmax returns a uniform distribution over forbidden keys. Using negative infinity can instead produce an undefined infinity subtraction in a naive implementation. Neither outcome is the desired zero contribution from padding.

A reference implementation can first identify rows with at least one allowed key, perform softmax only for those rows, and define zero output for invalid query rows. It should also define their gradients as zero. This is an explicit extension of the operator to padded inputs, rather than a property of the usual softmax definition. Production fused kernels may have their own conventions, so tests should compare the intended valid rows and verify that invalid rows cannot affect a later loss or a residual update.

The same distinction matters for attention dropout. Dropping entries *after* softmax and rescaling by the keep probability does not preserve a row sum of one on each realization. It preserves the pre-dropout output in expectation under independent dropout, conditional on the original probabilities and values. Renormalizing the surviving entries would define a different random operator. Exact-kernel comparisons require consistent dropout state and conventions, or dropout disabled.

![The attention calculation separates logical edges, probabilities and value aggregation.](../diagrams/llm-attention-contract.svg)

## Exact attention without the quadratic probability array

### Deriving the online normalization state

Consider one query and a block of allowed scores $s_j$ with values $v_j$. Store the maximum $m$, exponential mass $\ell$, and unnormalized weighted sum $u$:

```math
m=\max_j s_j,\qquad
\ell=\sum_j e^{s_j-m},\qquad
u=\sum_j e^{s_j-m}v_j.
```

The output is $u/\ell$. To incorporate a second block with state $(m_b,\ell_b,u_b)$, use the common scale $m'=\max(m,m_b)$ and update

```math
\ell'=e^{m-m'}\ell+e^{m_b-m'}\ell_b,
\qquad
u'=e^{m-m'}u+e^{m_b-m'}u_b.
```

This follows by multiplying each block's numerator and denominator by the factor that changes its reference maximum. It is an exact real-arithmetic identity. Associativity follows because every merged state represents the same sum over its union of keys. Floating-point results can still vary with the reduction order. An empty state needs a branch: its mass and weighted sum are zero, and merging two empty states must not evaluate negative infinity minus negative infinity.

For a worked scalar-value example, scores $(0,\log2,\log3)$ have exponential masses $(1,2,3)$. Values $(1,4,-1)$ give numerator $1+8-3=6$ and denominator 6, hence output 1. Process the first key separately. Its maximum is 0, its mass is 1, and its weighted sum is 1. The second block has maximum $\log3$. Its mass at that scale is $2/3+1=5/3$, and its weighted sum is $(2/3)4+1(-1)=5/3$. Merge at scale $\log3$. The first block's mass and weighted sum must both be multiplied by $e^{0-\log3}=1/3$. The merged mass is thus $1/3+5/3=2$, and the weighted sum is also 2. Dividing gives 1.

In this particular example the two block averages happen to agree. Change the final value from $-1$ to 0 and the second block's weighted sum becomes $8/3$, while its mass stays $5/3$. Its local output is $8/5$. The simple average of block outputs is $(1+8/5)/2=13/10$. The merged output is $(1/3+8/3)/2=3/2$. Weight block outputs by their mass on the **same scale** if you merge outputs rather than numerators. This is the same reason that averaging partial softmax answers across ranks is not a correct context-parallel reduction.

FlashAttention uses this type of online reduction while tiling query/key/value blocks through fast memory. It avoids writing a full probability matrix to device memory. It still computes the specified dense interactions and therefore does not turn quadratic attention FLOPs into linear FLOPs. The gain comes from data movement and execution scheduling. Sparse attention, kernel-feature approximations and recurrent-state models change a different part of the problem: the interaction graph or the operator itself.

### Recomputing the backward pass

Storing the final output and row log-normalizer can be cheaper than storing every probability. Given $\log Z_i$, recompute a tile of probabilities as $P_{ij}=\exp(S_{ij}-\log Z_i)$ for allowed entries. If the upstream row gradient is $g_i$, define

```math
D_i=g_i^\top O_i.
```

The score derivative on a tile is $P_{ij}(g_i^\top V_j-D_i)$. Accumulate the resulting query, key and value derivatives over tiles. The identity $D_i=\sum_jP_{ij}g_i^\top V_j$ is what removes the need for a stored full-row probability vector. The extra score computation is deliberate recomputation to save memory traffic, not an approximation to the gradient.

Backward correctness also requires matching masks and any positional transformation used in forward. A kernel with a correct unmasked formula can still be wrong on non-square causal inputs, ragged batches or an empty prefix. A strong test suite uses small dimensions and a slow float64 reference, including adversarial positions and masks. Large random matrices alone rarely exercise these cases reliably.

## Cost accounting and an interview design exercise

For dense attention, distinguish projection matrices from sequence mixing. In ordinary multi-head attention, four width-$`D`$ projections cost $8BSD^2$ forward FLOPs under the two-FLOPs-per-multiply-add convention. Full square mixing costs $4BS^2D$. A standard two-matrix width-$`4D`$ MLP costs another $16BSD^2$. The attention core equals *the entire linear-projection plus MLP cost* near $S=6D$ under these simplified noncausal counts, whereas it equals only the attention projections near $S=2D$. A causal implementation that skips the upper triangle changes the crossover. Naming the denominator prevents an apparently precise but incompatible comparison.

The score array costs $BHS^2b$ bytes at $b$ bytes per element. The same width with twice as many heads has the same leading projection parameters and attention FLOPs, but twice as many stored score elements if each head's dimension is halved. A memory-saving kernel changes this storage comparison. Head-count decisions cannot therefore be reduced to one parameter-count formula.

Suppose an engineer wants to double the context length without exceeding the current memory budget. First identify whether the measured peak is an attention matrix, saved activations, model/optimizer state or a KV cache. Removing a quadratic score buffer can solve the first case but not the others. Then distinguish training from prefill and one-token decode. During training gradients and recomputation matter; during decode the query length is one and the relevant cache bytes grow linearly with history. Finally check quality: a memory optimization that computes the same operator is conceptually different from dropping half the context or sharing KV heads in a newly trained architecture.

The follow-up is often, "Why did the theoretically cheaper kernel become slower?" Short sequences may not amortize setup or launch overhead. An unusual head dimension can create padding and register pressure. A mask may force a less optimized path. A transposed view may cause a materializing copy. The correct response is to predict which measurement separates these explanations—kernel count, allocation trace, occupancy, effective memory bandwidth or supported tile shapes—before changing the architecture again.

### Executable derivation checks

```python
# LLM-core derivation checks: independent finite differences and counterexamples.
def attention_derivation_checks():
    import numpy as np
    def softmax(x):
        z = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return z / z.sum(axis=-1, keepdims=True)
    q = np.array([1., 0.]); keys = np.sqrt(2) * np.eye(2)
    values = np.array([2., -1.])
    def objective(x): return softmax(x @ keys.T / np.sqrt(2)) @ values
    a = np.e / (np.e + 1)
    analytic = np.array([3*a*(1-a), -3*a*(1-a)])
    h = 1e-6
    numeric = np.array([(objective(q+h*e)-objective(q-h*e))/(2*h) for e in np.eye(2)])
    assert np.max(np.abs(numeric-analytic)) < 1e-9
    symmetric = np.array([[0., 1.], [1., 2.]])
    assert not np.allclose(softmax(symmetric), softmax(symmetric).T)
    scores = np.log(np.array([1., 2., 3.])); vals = np.array([1., 4., -1.])
    def state(s, v):
        m = s.max(); w = np.exp(s-m)
        return m, w.sum(), w @ v
    x, y = state(scores[:1], vals[:1]), state(scores[1:], vals[1:])
    m = max(x[0], y[0]); rx, ry = np.exp(x[0]-m), np.exp(y[0]-m)
    merged = (rx*x[2]+ry*y[2])/(rx*x[1]+ry*y[1])
    assert abs(merged - softmax(scores) @ vals) < 1e-12
    assert abs(merged-1) < 1e-12
    print('Attention: finite-difference error', np.max(np.abs(numeric-analytic)),
          'online result', merged, 'symmetric-score counterexample passed')
attention_derivation_checks()
```

The finite-difference test checks one differentiable scalar function. The mask arguments and the online-normalization identity are justified separately above. Passing this test does not certify every implementation of a fused attention kernel.

## The geometry of softmax attention

The sections above treat attention as an operation to be implemented correctly. A researcher who changes the operation, or diagnoses a model that misuses it, also needs its mathematical properties: how sharp it can be, how it behaves as the number of keys grows, how sensitive it is to its inputs, and what happens when many attention layers are composed. This section derives those properties for a single head and states the conditions under which each holds.

### Softmax is the gradient of a smoothed maximum

For scores $s\in\mathbb{R}^n$ and an inverse temperature $\beta>0$, define the log-sum-exp $`\mathrm{lse}_\beta(s)=\beta^{-1}\log\sum_je^{\beta s_j}`$. Its gradient is the softmax, $`\partial\thinspace\mathrm{lse}_\beta/\partial s_j=e^{\beta s_j}/\sum_ke^{\beta s_k}=p_j`$, and it is squeezed between the maximum and the maximum plus a constant:

```math
\max_js_j\le\mathrm{lse}_\beta(s)\le\max_js_j+\frac{\log n}{\beta}.
```

The left inequality keeps only the largest term of the sum; the right one replaces every term by the largest. Attention is therefore a smoothed "argmax lookup" whose smoothing scale is $1/\beta$; the factor $1/\sqrt{d_k}$ and the learned norms of $W_Q$ and $W_K$ together set $\beta$.

The entropy of the attention row, $H(p)=-\sum_jp_j\log p_j$, lies between 0 (one key) and $\log n$ (uniform). Its dependence on temperature is exact. Writing $Z=\sum_je^{\beta s_j}$, one has $`H=\log Z-\beta\thinspace\mathbb{E}_p[s]`$, $`\mathrm{d}\log Z/\mathrm{d}\beta=\mathbb{E}_p[s]`$ and $`\mathrm{d}\thinspace\mathbb{E}_p[s]/\mathrm{d}\beta=\mathrm{Var}_p(s)`$, so

```math
\frac{\mathrm{d}H}{\mathrm{d}\beta}=-\beta\thinspace\mathrm{Var}_p(s)\le0.
```

Sharpening is fastest when the scores under the current distribution are spread out, and stops when the distribution has collapsed onto keys of equal score. This is the quantitative content of "entropy collapse" (Q8): growth of query and key norms is growth of $\beta$, and it drives the entropy down at a rate set by the score variance under the attention distribution itself.

### Dilution: the margin needed for focus grows like $\log n$

Suppose one relevant key has score $\Delta$ above a baseline and $n-1$ distractors have independent scores with $m=\mathbb{E}[e^{s}]$. For large $n$ the weight on the relevant key is close to

```math
p_\star=\frac{e^\Delta}{e^\Delta+(n-1)m},
```

and keeping $p_\star\ge\frac12$ requires $\Delta\ge\log\big((n-1)m\big)$. A head whose learned margin is fixed therefore loses focus as the context grows, even though nothing about the relevant key changed. Two consequences follow. A model trained at one length and run at a much longer one sees its attention diluted unless the margin or the temperature grows with $\log n$, which is the motivation for the attention-temperature correction of YaRN and for scaling logits by $\log n$ (Chapter 17 derives both). And a single-head argument already shows why long-context retrieval is harder than short-context retrieval for the same model: the competition term grows linearly in $n$ while the score enters exponentially.

### Dot-product self-attention is not Lipschitz

A function $f$ is $L$-Lipschitz if $\Vert f(x)-f(y)\Vert\le L\Vert x-y\Vert$ for all inputs. Lipschitz bounds control how far a small perturbation can move the output, and so they enter robustness certificates, invertible networks and stability arguments. Kim, Papamakarios and Mnih (2021) proved that ordinary dot-product self-attention has no global Lipschitz constant. The smallest example shows why.

Take scalar tokens $x_1,\ldots,x_n$ with $W_Q=W_K=W_V=1$, so $f_i(x)=\sum_jP_{ij}x_j$ with $`P_{ij}=\mathrm{softmax}_j(x_ix_j)`$. Differentiating $f_i$ with respect to its own token, using $\partial s_{ik}/\partial x_i=x_k$ for $k\ne i$ and $2x_i$ for $k=i$,

```math
\frac{\partial f_i}{\partial x_i}=P_{ii}+\mathrm{Var}_{P_i}(x)+P_{ii}\thinspace x_i(x_i-f_i).
```

The middle term is the variance of the token values under row $i$'s attention distribution. Now put $x_i=0$: every score in row $i$ is zero, the row is uniform, the last term vanishes, and $`\partial f_i/\partial x_i=1/n+\mathrm{Var}_{\mathrm{unif}}(x)`$. Scaling all other tokens by $t$ multiplies the variance by $t^2$, so the derivative, and hence any Lipschitz constant, grows without bound. The laboratory checks the formula against automatic differentiation to $10^{-9}$ and measures the entry rising from 0.56 to 25.2 as the scale goes from 1 to 8, quadratically, with the spectral norm of the whole Jacobian following it.

The proof uses unbounded inputs. In a pre-norm Transformer the input to attention is normalised, so the *local* Lipschitz constant is bounded, but by a quantity that grows with $\Vert W_QW_K^\top\Vert$ times the squared input radius. Growth of the query and key weights during training therefore raises the sensitivity of the layer quadratically, which is one mechanistic reading of attention-logit growth and of why QK-normalisation, which bounds the score scale directly, stabilises training (Chapter 18). Kim et al. also show that replacing the dot product by a negative squared distance, with tied query and key projections ("L2 attention"), gives a layer that is Lipschitz on all of $\mathbb{R}^{n\times d}$, with an explicit constant; it is used where a certificate matters more than matching standard practice.

## Depth: why pure attention collapses and what prevents it

### Attention is an averaging operator, and averages contract

Each row of $P$ is a probability vector, so $P$ is row-stochastic, and applying it replaces each token by a weighted mean of tokens. The contraction this causes can be measured by the Dobrushin coefficient

```math
\tau(P)=\tfrac12\max_{i,i'}\Vert P_{i:}-P_{i':}\Vert_1\in[0,1].
```

For one feature column $v$, define its spread as $\mathrm{osc}(v)=\max_jv_j-\min_jv_j$. Then $\mathrm{osc}(Pv)\le\tau(P)\thinspace\mathrm{osc}(v)$. For two rows, the difference $\delta=P_{i:}-P_{i':}$ has zero sum, and its positive and negative parts each have mass $\Vert\delta\Vert_1/2$. Thus $\delta v$ is at most that mass times the spread. If all $n$ keys are visible and every score lies in $[-B,B]$, each probability is at least $e^{-2B}/n$, giving $\tau(P)\le1-e^{-2B}$. A full single-head layer also applies its value/output map $W$. The maximum feature spread in $PXW$ is at most $\tau(P)\Vert W\Vert_1$ times the maximum spread in $X$, where $\Vert W\Vert_1$ is the maximum absolute column sum. Token differences shrink geometrically if this product is uniformly below one across layers.

**Why bounded weights alone are insufficient.** Take scalar tokens $(x,-x)$ with $x=\sqrt{\log(3)/2}$, identity query and key maps, and $W=2$. Each attention row puts mass $3/4$ on its own token. Averaging halves the token spread and the value projection doubles it, so both tokens are fixed points of the layer. In the collapse regime, a stronger mechanism appears. Once the tokens are close, the row-dependent part of the scores is quadratic in the residual around a common token. Applying attention to that residual contributes another factor. [Dong, Cordonnier and Loukas (2021)](https://proceedings.mlr.press/v139/dong21a.html) bound the resulting cubic recurrence by a weight-dependent constant times the cube of the residual norm. Iterating the bound gives doubly exponential decay when the initial residual is small enough relative to that constant. In the laboratory, the Dobrushin coefficient falls from 0.92 to 0.098, $3\times10^{-4}$ and $1.3\times10^{-11}$ across four random layers, and the maximum token spread falls from 5.5 to the floating-point floor.

Three components of the real block break this collapse. The residual connection replaces $P$ by $I+PW$-type maps, which are not averaging operators and preserve the token differences already present. The MLP acts on each token separately and can amplify differences. Normalisation rescales the stream so that the collapse is not merely a shrinking of everything. Noci et al. (2022) showed that rank collapse at initialisation also makes the gradients of the query and key weights vanish, which connects the phenomenon to trainability and is one theoretical reason for scaling residual branches by $1/\sqrt{L}$ at initialisation (Chapter 13).

## What a fixed Transformer can and cannot compute

Interviews for research roles increasingly ask what a Transformer can represent in principle, because the answers explain observed failures (parity, state tracking, long multiplication) and the value of chain-of-thought. The results below are proofs about idealised models; each one has assumptions about precision, depth and how the weights may depend on the input length, and those assumptions decide whether it applies.

### Under bounded scores, one token's influence is $O(1/n)$

Consider a single output with a fixed query that attends to $n$ visible keys. Assume the scores satisfy $|s_j|\le B$ independently of $n$ and the value vectors have norm at most $R$. Changing token $i$ changes only its key and value for this output. Write $o=(1-\lambda)\bar m+\lambda x_i$, where $\lambda=p_i$ and $\bar m$ is the attention-weighted mean of the other values after renormalizing their weights. Their scores, and hence $\bar m$, remain fixed. Since $\lambda$ and the new weight $\lambda'$ are at most $e^{2B}/(n-1)$ for $n\ge 2$, and all values and $\bar m$ lie in the radius-$`R`$ ball,

```math
\Vert o-o'\Vert\le\lambda\Vert x_i-\bar m\Vert+\lambda'\Vert x_i'-\bar m\Vert\le\frac{4Re^{2B}}{n-1}.
```

If the changed token also supplies the output query, it can change every score in that row. The fixed-query calculation alone therefore bounds a single cross-token effect. Hahn (2020) controls the propagation of such changes through a fixed-depth self-attention stack with bounded parameters and Lipschitz maps. For readouts distinct from the modified token, the resulting sensitivity bound limits the confidence with which such models can compute tasks like parity across unbounded lengths. Flipping one relevant bit must flip the answer while changing the readout by only $O(1/n)$ in the bounded setting. The laboratory illustrates the single-layer effect with scores clipped to $[-2,2]$. The largest output change from flipping one token is 0.072, 0.018, 0.0045 and 0.0011 for $n=16$, 64, 256 and 1,024.

The escape route is to let the scores grow with the length. Chiang and Cholak (2022) constructed a soft-attention Transformer that computes parity exactly but with confidence decreasing in $n$, and restored confidence by multiplying attention logits by $\log n$, the same $\log n$ that appeared in the dilution argument above. Real models have a maximum length, so the theorem constrains behaviour at extrapolated lengths and explains why parity-like tasks fail to length-generalise, not why a trained model fails at a fixed length it was trained on.

### Circuit complexity: fixed-depth Transformers are highly parallel and therefore limited

Some tasks can be done all at once, and others seem to need one step after another. Two small tasks show the difference.

**Counting is easy to do in parallel.** Is the number of ones in three bits odd? Use three gates that all look at the input together: gate A fires if at least one bit is 1, gate B if at least two are, and gate C if all three are. Then compute A − B + C. For the input 1, 0, 1, gates A and B fire and C does not, so the result is $1-1+0=0$, and the count is even. For 1, 1, 1 the result is $1-1+1=1$, and the count is odd. A gate that fires when at least $k$ of its inputs are 1 is called a **threshold gate**. For $n$ bits we need $n$ such gates, but still only two rounds of work: count, then combine. The number of rounds is the **depth** of the circuit, and the number of gates is its **size**. Here the size grows with $n$ and the depth does not.

**Tracking an ordered state looks harder.** Three cups stand in positions 1, 2 and 3, with a ball under the cup in position 1. The input is a list of swaps. Swapping positions 1 and 2 and then 2 and 3 leaves the ball in position 3. The same swaps in the other order leave it in position 2. Counting how often each swap occurs is therefore not enough, because the order matters. The direct method follows the list one swap at a time. A faster method combines neighbours in pairs: two swaps make one rearrangement, two rearrangements make another, and so on. Eight swaps then take three rounds and $n$ swaps take about $\log_2n$. The number of rounds now grows with the length.

Can some cleverer circuit finish in a fixed number of rounds? For three cups, yes, with a construction that uses the special structure of rearrangements of three objects. For five cups with arbitrary rearrangements nobody knows a way, and it is widely believed that none exists. This is the question behind the results below. A Transformer has a fixed number of layers, so its rounds do not grow with the length of the input.

Here are the formal terms. A circuit family computes a function with one Boolean circuit per input length. The class $\mathsf{TC}^0$ contains functions computed by circuits of constant depth and polynomial size built from unbounded fan-in AND, OR, NOT and *threshold* (majority) gates. It contains integer addition, multiplication and the summation of $n$ numbers, which is exactly what attention needs. Merrill and Sabharwal (2023) proved that a Transformer of fixed depth whose arithmetic uses $O(\log n)$ bits of precision, and whose feed-forward networks are computable in linear space, can be simulated by log-space-uniform $\mathsf{TC}^0$ circuits. "Log-space-uniform" means that one simple program, using very little memory, can write down the circuit for every input length. The intuition is that every layer is a constant number of iterated sums and pointwise functions of $O(\log n)$-bit numbers, each of which a constant-depth threshold circuit can perform.

The class $\mathsf{NC}^1$ contains functions computed by circuits of depth proportional to $\log n$ whose gates have two inputs, like the pairing method for the cups. The class $\mathsf{L}$ contains problems solvable with memory proportional to $\log n$, and $\mathsf{P}$ those solvable in polynomial time. A problem is complete for a class if every problem in the class reduces to it, so it is among the hardest there. It is known that $`\mathsf{TC}^0\subseteq\mathsf{NC}^1\subseteq\mathsf{L}\subseteq\mathsf{P}`$. Whether any of these inclusions is strict is open.

The consequence is conditional on standard complexity conjectures. If $\mathsf{TC}^0\ne\mathsf{NC}^1$, such Transformers cannot solve $\mathsf{NC}^1$-complete problems: composing a sequence of permutations of five elements (the word problem for $S_5$), evaluating Boolean formulas, or tracking the state of a general finite automaton over the whole input. If $\mathsf{L}\ne\mathsf{P}$, they cannot solve linear equalities or decide membership in arbitrary context-free grammars with empty productions. Chapter 19 shows that diagonal linear recurrences and selective state-space models with nonnegative eigenvalues sit in the same class, which is why "replace attention by a recurrence" does not by itself buy state tracking.

Depth that grows with the input changes the picture. Liu et al. (2023) proved that any finite automaton run on a sequence of length $T$ can be simulated exactly by a Transformer of depth $O(\log T)$ and polynomial size, by computing prefix compositions of the transition maps in a parallel-scan pattern, and that for a large family (the solvable automata, analysed with Krohn–Rhodes theory) constant depth suffices; they also found that trained Transformers learn such shortcuts, which are brittle out of distribution.

### Chain of thought adds serial computation

A decoder that writes $t(n)$ intermediate tokens before its answer performs $t(n)$ sequential passes, each with access to everything written so far. Merrill and Sabharwal (2024) characterised the gain under their precision and normalisation assumptions: a logarithmic number of steps adds little beyond $\mathsf{TC}^0$; a linear number lets the decoder recognise every regular language, which is exactly the state tracking that the fixed-depth model lacks (under the conjectures above), while staying within the context-sensitive languages; and a polynomial number with their generalised pre-norm gives exactly the class $\mathsf{P}$. The result explains why scratchpads help on arithmetic and state-tracking tasks: they convert depth, which is fixed, into length, which is not. It does not say that a trained model will find the algorithm; it says that, without intermediate tokens, no setting of the weights can.

## Attention as associative memory

### Modern Hopfield networks: attention is one step of energy descent

A classical Hopfield network stores binary patterns $x_1,\ldots,x_N\in\lbrace-1,1\rbrace^d$ in a weight matrix $W=\sum_ix_ix_i^\top$ and retrieves by iterating $\xi\leftarrow\mathrm{sign}(W\xi)$. Its capacity is linear in the dimension, about $0.14d$ patterns for small corruption, because the crosstalk between stored patterns grows with $N$ (the same interference that limits linear attention, Chapters 19 and 21).

Ramsauer et al. (2020) defined, for a continuous state $\xi\in\mathbb{R}^d$ and stored patterns as the columns of $X$, the energy

```math
E(\xi)=-\mathrm{lse}_\beta(X^\top\xi)+\tfrac12\xi^\top\xi+\mathrm{const}.
```

The first term is concave in $\xi$ and the second convex. The concave–convex procedure minimises such a sum by setting the gradient of the convex part at the new point equal to minus the gradient of the concave part at the old point: $`\xi^{\mathrm{new}}=\nabla_\xi\thinspace\mathrm{lse}_\beta(X^\top\xi)=X\thinspace\mathrm{softmax}(\beta X^\top\xi)`$. The procedure never increases the energy. This update *is* attention: the state is a query, the stored patterns are both keys and values, and $\beta$ is the inverse temperature. Ramsauer et al. prove that the energy has three kinds of fixed points (a global average of all patterns, metastable averages over subsets, and single stored patterns), that a single update retrieves a well-separated pattern with exponentially small error, and that the number of patterns that can be stored in this sense grows exponentially with $d$ under their separation conditions.

The role of the temperature follows from the dilution calculation. If the query is closest to pattern $i$ with score gap $\Delta_i=x_i^\top\xi-\max_{j\ne i}x_j^\top\xi$, the mass on all other patterns is at most $(N-1)e^{-\beta\Delta_i}$, so one-step retrieval needs $\beta\Delta_i$ to exceed about $\log N$. The laboratory stores random $\pm1$ patterns in $d=64$ dimensions and queries with 20 percent of the signs flipped. With $\beta=1$ a single attention step recovers the exact pattern in 99, 97 and 91 percent of trials for $N=16$, 256 and 4,096 patterns, far beyond the classical network, which recovers 100, 62 and 14 percent for $N=4$, 8 and 16 after five iterations. With $\beta=1/\sqrt d$, the scale of standard attention at initialisation, recovery falls to 56 percent at $N=256$ and to 0 at $N=4{,}096$, because $\beta\Delta$ no longer exceeds $\log N$. A trained Transformer sets its effective $\beta$ through the learned $W_QW_K^\top$; heads that retrieve sharply must have learned large norms, which links this view to the logit-growth and stability discussion above.

### In-context learning as an algorithm run by attention

In-context learning is the ability of a trained model to perform a task specified only by examples in its prompt. Two mechanistic accounts have strong support. The first is the **induction head** (Olsson et al., 2022): a circuit of two heads in different layers in which the first copies, into each position, information about the previous token, and the second uses that information to attend from the current token to the position *after* an earlier occurrence of the same token and copy what followed. It implements the rule "if A was followed by B before, predict B after A", and its formation coincides with a sudden drop in loss on later tokens of the context during training. Chapter 59 discusses the interpretability evidence.

The second account is that attention can implement learning algorithms on the examples. The cleanest case is linear regression with a linear self-attention layer (no softmax), shown by von Oswald et al. (2023). Place each example as a token $z_i=(x_i,y_i)\in\mathbb{R}^{d+1}$ and the query as $(x_q,0)$. Gradient descent on $\frac12\sum_i(w^\top x_i-y_i)^2$ from $w_0=0$ with step $\eta$ updates $w_{t+1}=w_t+\eta\sum_ix_i(y_i-w_t^\top x_i)$. Define the residual of every token, query included, as $r_j^{(t)}=y_j-w_t^\top x_j$ (with $y_q=0$, so $r_q^{(t)}=-w_t^\top x_q$ is minus the current prediction). Substituting the update,

```math
r_j^{(t+1)}=r_j^{(t)}-\eta\sum_{i\ne q}(x_i^\top x_j)\thinspace r_i^{(t)}.
```

This is one linear self-attention layer that leaves the $x$ part of every token unchanged and adds to the $y$ slot an attention-weighted sum: the scores are $x_i^\top x_j$ (so $W_Q^\top W_K$ is the identity on the $x$ block), the values are $-\eta$ times the $y$ slot, and the query is excluded as a key. Stacking $K$ such layers runs $K$ steps of gradient descent, and the prediction is read out as minus the query's $y$ slot. The laboratory builds these weights explicitly and finds that the four layer outputs equal the four gradient-descent predictions to $10^{-12}$ (they are $-0.092$, $0.254$, $0.415$ and $0.494$, approaching the least-squares prediction $0.578$).

The construction is an existence proof, and its scope matters. Garg et al. (2022) trained Transformers on prompts of random linear functions and found predictions close to least squares; Akyürek et al. (2023) found trained models' predictions matching gradient descent, ridge regression or exact least squares depending on depth and noise; von Oswald et al. found that trained linear self-attention converges to their construction or to a preconditioned version. These are controlled small-scale results. Whether large language models perform anything like gradient descent on natural prompts is not established; the honest interview answer says what the construction proves (attention *can* run a learning algorithm on the context) and what remains a hypothesis.

## Attention variants of 2024–2026

Several modifications of the softmax head were proposed between 2024 and 2026, and some are in released models. Each targets a specific defect of the standard head, and each is best explained by the defect it removes.

### Sinks: softmax always spends its whole budget

A softmax row must sum to one, so a head that should do nothing for a given query must still put its mass somewhere. Trained models solve this by sending the mass to a token whose value vector is small, usually the first token (an "attention sink"). Gu et al. (2024) found that sinks emerge during pretraining once optimisation is effective on enough data, that the sink acts more like a key bias than a carrier of information, and that replacing softmax by sigmoid attention without normalisation prevented sinks in models up to 1 billion parameters. Sun et al. (2024) linked sinks to "massive activations", a few residual-stream coordinates with values up to thousands of times the typical size that stay nearly constant across inputs and act as fixed biases; they concentrate attention on their tokens. Sinks matter in practice because evicting the sink token from a key-value cache breaks streaming inference (Q11) and because massive activations complicate quantisation (Chapter 45).

The direct remedy gives the softmax a way to put mass on nothing. A learned sink logit $b$ per head adds a term to the denominator:

```math
p_j=\frac{e^{s_j}}{e^{b}+\sum_ke^{s_k}},\qquad\sum_jp_j=1-p_{\mathrm{sink}},\qquad p_{\mathrm{sink}}=\frac{e^{b}}{e^{b}+\sum_ke^{s_k}}.
```

This is exactly a virtual extra key with score $b$ and value zero, and its gradient is $\partial o/\partial b=-p_{\mathrm{sink}}\thinspace o$: raising $b$ shrinks the head's output toward zero in proportion to how much of it the sink already absorbs. The gpt-oss models (OpenAI, 2025) use this design, a learned bias in the denominator of each head's softmax; the laboratory confirms the equivalence with a zero-value virtual key and finds 0.784 of the mass left on real keys for $b=1.5$ in its example.

### Gated attention: a query-dependent output gate

Qiu et al. (2025) compared about 30 variants of gating in softmax attention, in 15-billion-parameter mixture-of-experts models and 1.7-billion-parameter dense models trained on 3.5 trillion tokens, and found that one simple change helped consistently: multiply each head's attention output elementwise by a sigmoid gate computed from the current token, $`o_h=\mathrm{SDPA}_h(x)\odot\sigma(xW^{g}_h)`$, before the output projection. They attribute the gain to two mechanisms. First, without the gate, the value and output projections of a head compose into one linear map of rank at most $d_h$ applied to an average of tokens; the gate puts a nonlinearity between them. Second, the gate is sparse and query-dependent, so a head can switch itself off for a token, which removes the need for a sink. They report better training stability, tolerance of larger learning rates, mitigation of attention sinks and better long-context extrapolation. The Qwen3-Next models use gated attention in their full-attention layers (Chapter 19 describes their hybrid layout).

### Differential attention: cancelling common-mode attention

Ye et al. (2024) argued that standard heads spread a small amount of attention over many irrelevant tokens and that this "attention noise" hurts retrieval. Differential attention splits queries and keys into two halves, computes two softmax maps, and subtracts:

```math
\mathrm{DiffAttn}(X)=\Big(\mathrm{softmax}\Big(\frac{Q_1K_1^\top}{\sqrt d}\Big)-\lambda\thinspace\mathrm{softmax}\Big(\frac{Q_2K_2^\top}{\sqrt d}\Big)\Big)V,
```

with a learned scalar $\lambda=\exp(\lambda_{q_1}\cdot\lambda_{k_1})-\exp(\lambda_{q_2}\cdot\lambda_{k_2})+\lambda_{\mathrm{init}}$, each head's output normalised independently and scaled by $1-\lambda_{\mathrm{init}}$. The mechanism is the differential amplifier's: a pattern present in both maps cancels, while a pattern present in only one survives. The laboratory constructs two maps that share a random distraction pattern and differ by one relevant key; with $\lambda=0$, 0.83 of the absolute weight is on irrelevant keys, with $\lambda=0.8$ only 0.035, while the weight on the relevant key barely moves (0.173 to 0.165). The authors report better language modelling at scale, better long-context retrieval, fewer activation outliers and less hallucination; the weights are no longer a probability distribution (they can be negative), and the head costs two score computations.

### Sigmoid attention: no competition, but a length-dependent bias

Replacing the softmax by an elementwise sigmoid removes the competition between keys and the row-sum constraint. The output then scales with the number of keys, because $n$ independent weights each near $\frac12$ sum to about $n/2$. Ramapuram et al. (2024) showed that adding a bias $-\log n$ to the scores fixes this at initialisation: when $e^{s}\ll n$, $\sigma(s-\log n)\approx e^{s}/n$, so the total weight approaches $\mathbb{E}[e^{s}]$, which is $e^{1/2}\approx1.65$ for standard normal scores, independent of $n$. The laboratory measures totals of 30, 510 and 8,166 without the bias and 1.27, 1.62 and 1.64 with it for $n=64$, 1,024 and 16,384. The authors prove that sigmoid-attention Transformers are universal approximators with better regularity than softmax attention, identify large initial attention norms as the obstacle that earlier attempts had not controlled, and report a hardware-aware kernel 17 percent faster than FlashAttention-2 at inference on H100 GPUs.

### What released models use, as of this writing

Among the 2024–2025 open-weight reports checked for this chapter, the stabilising changes that reached production are QK-normalisation (Qwen3, OLMo 2, and Gemma 3, which replaced Gemma 2's logit soft-capping with it), learned per-head sinks (gpt-oss), output-gated attention (Qwen3-Next), multi-head latent attention (DeepSeek-V3 and Kimi K2; Chapter 18), interleaved local and global layers (Gemma 3 and gpt-oss; Chapter 17), and trained sparse attention (DeepSeek-V3.2; Chapter 21). Differential and sigmoid attention were not found in these reports; their published evidence comes from the authors' own training runs.

## Implementation laboratory

```python
import math, torch, torch.nn as nn, torch.nn.functional as F
torch.manual_seed(0)

class MultiHeadAttention(nn.Module):
    def __init__(self, D, H):
        super().__init__()
        assert D % H == 0
        self.H, self.dh = H, D // H
        self.qkv = nn.Linear(D, 3 * D, bias=False)      # fused Q, K, V projections
        self.out = nn.Linear(D, D, bias=False)
    def forward(self, x, causal=True, key_padding=None):
        B, S, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q, k, v = (t.view(B, S, self.H, self.dh).transpose(1, 2) for t in (q, k, v))   # B,H,S,dh
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)                          # B,H,S,S
        allowed = torch.ones(S, S, dtype=torch.bool, device=x.device)
        if causal: allowed = allowed.tril()
        allowed = allowed[None, None]
        if key_padding is not None:                    # True where the key is a real token
            allowed = allowed & key_padding[:, None, None, :]
        row_has_key = allowed.any(dim=-1, keepdim=True)
        scores = scores.masked_fill(~allowed, float("-inf"))
        safe_scores = torch.where(row_has_key, scores, torch.zeros_like(scores))
        p = torch.softmax(safe_scores, dim=-1).masked_fill(~allowed, 0)
        y = (p @ v).transpose(1, 2).reshape(B, S, D)
        return self.out(y), p

B, S, D, H = 2, 6, 32, 4
mha = MultiHeadAttention(D, H)
x = torch.randn(B, S, D)
y, p = mha(x)
print(y.shape, p.shape, torch.allclose(p.sum(-1), torch.ones(B, H, S)))
print("future weights are zero:", p[0, 0].triu(1).abs().max().item())

# Left padding creates causal rows with no available keys. Check backward too.
left_padded = x[:1].detach().clone().requires_grad_()
real_keys = torch.tensor([[False, False, True, True, True, True]])
padded_y, padded_p = mha(left_padded, key_padding=real_keys)
assert torch.isfinite(padded_y).all()
assert torch.count_nonzero(padded_p[:, :, :2]) == 0
assert torch.count_nonzero(padded_y[:, :2]) == 0
torch.testing.assert_close(padded_p[:, :, 2:].sum(-1), torch.ones(1, H, 4))
unpadded_y, _ = mha(left_padded[:, 2:])
torch.testing.assert_close(padded_y[:, 2:], unpadded_y)
zero_grad, = torch.autograd.grad(padded_y[:, :2].sum(), left_padded, retain_graph=True)
assert torch.count_nonzero(zero_grad) == 0
valid_grad, = torch.autograd.grad(padded_y[:, 2:].square().sum(), left_padded)
assert torch.isfinite(valid_grad).all()
assert torch.count_nonzero(valid_grad[:, :2]) == 0

# Agreement with PyTorch's fused kernel.
q, k, v = (t.view(B, S, H, D // H).transpose(1, 2) for t in mha.qkv(x).split(D, -1))
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, S, D)
print("matches SDPA:", torch.allclose(mha.out(ref), y, atol=1e-6))

# Permutation equivariance without a causal mask and without positions.
perm = torch.randperm(S)
y1, _ = mha(x, causal=False); y2, _ = mha(x[:, perm], causal=False)
print("equivariant:", torch.allclose(y1[:, perm], y2, atol=1e-5))

# Why scale by sqrt(d_k): score variance grows with d_k; softmax saturates without scaling.
for dk in [16, 64, 256, 1024]:
    qq, kk = torch.randn(10000, dk), torch.randn(10000, dk)
    s = (qq * kk).sum(-1)
    unscaled = torch.softmax(torch.randn(1000, 16, dk) @ torch.randn(1000, dk, 1), dim=1).max(1).values.mean()
    print(dk, "score var", round(s.var().item(), 1), " mean max softmax prob (unscaled, 16 keys):", round(unscaled.item(), 3))

# Manual backward of single-head attention against autograd.
n, m, dk = 5, 7, 8
Q = torch.randn(n, dk, dtype=torch.float64, requires_grad=True)
K = torch.randn(m, dk, dtype=torch.float64, requires_grad=True)
V = torch.randn(m, 4, dtype=torch.float64, requires_grad=True)
P = torch.softmax(Q @ K.T / math.sqrt(dk), -1); O = P @ V
gO = torch.randn_like(O); O.backward(gO)
with torch.no_grad():
    gV = P.T @ gO; gP = gO @ V.T
    gS = P * (gP - (P * gP).sum(-1, keepdim=True))
    gQ = gS @ K / math.sqrt(dk); gK = gS.T @ Q / math.sqrt(dk)
    rowdot = (O * gO).sum(-1, keepdim=True)            # equals (P * gP).sum(-1): used by FlashAttention
print(torch.allclose(gQ, Q.grad), torch.allclose(gK, K.grad), torch.allclose(gV, V.grad),
      torch.allclose(rowdot, (P * gP).sum(-1, keepdim=True)))

# Parameter count: 4 D^2 for attention, 8 D^2 for a 4x MLP, about 12 D^2 per layer.
D = 4096
attn = 4 * D * D; mlp = 2 * D * 4 * D
print("per layer:", (attn + mlp) / 1e6, "M; 32 layers:", 32 * (attn + mlp) / 1e9, "B")
```

The mask test uses left padding with causal attention and checks two different paths. The two early queries have no allowed keys, so their outputs and their input gradients are zero. The four real queries give the same outputs as when the padding is removed. In this example the output projection has no bias. If you add a bias and want the entire attention block to be zero at empty rows, apply the row mask after the output projection as well.

### Laboratory: the theory of attention, checked

The block below checks the derivations of the theory sections: the Jacobian of scalar self-attention against the formula $1/n+\mathrm{Var}$, the Dobrushin bound layer by layer, the $O(1/n)$ influence of one token under bounded scores, one-step modern Hopfield retrieval against the classical network, the gradient-descent construction for in-context regression, and the learned-sink, sigmoid-bias and differential-attention identities. Every number quoted in those sections is printed here. Each check uses its own seeded generator.

```python
# Attention theory checks: Lipschitz blow-up, Dobrushin contraction, one-token sensitivity,
# Hopfield retrieval, in-context gradient descent, sinks, sigmoid bias and differential attention.
import math
import numpy as np
import torch


def p16_lab_lipschitz():
    rng = np.random.default_rng(1601)
    base = torch.tensor(rng.normal(size=6), dtype=torch.float64)

    def attn(x):                                   # scalar tokens, W_Q = W_K = W_V = 1
        return torch.softmax(x[:, None] * x[None, :], dim=-1) @ x
    for t in (1., 2., 4., 8.):
        x = base.clone(); x[0] = 0.; x[1:] = x[1:] / x[1:].abs().max() * t
        J = torch.autograd.functional.jacobian(attn, x)
        predicted = 1 / 6 + x.var(unbiased=False)  # dJ_00 for a token at the origin
        assert abs(J[0, 0].item() - predicted.item()) < 1e-9
        print(f"A scale {t:3.0f}: J00 = {J[0, 0].item():8.4f} (1/n + Var = {predicted.item():8.4f}), "
              f"spectral norm {torch.linalg.matrix_norm(J, 2).item():7.3f}")


def p16_lab_dobrushin():
    rng = np.random.default_rng(1602)
    X = rng.normal(size=(24, 16))
    for layer in range(4):
        Wq, Wk = (rng.normal(size=(16, 16)) / 4 for _ in range(2))
        S = (X @ Wq) @ (X @ Wk).T / 4
        P = np.exp(S - S.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
        tau = 0.5 * np.abs(P[:, None, :] - P[None, :, :]).sum(-1).max()
        spread_in = np.ptp(X, axis=0).max(); X = P @ X; spread_out = np.ptp(X, axis=0).max()
        assert spread_out <= tau * spread_in + 1e-14
        print(f"B layer {layer}: tau(P) = {tau:.2e}, spread {spread_in:.2e} -> {spread_out:.2e}")


def p16_lab_sensitivity():
    rng = np.random.default_rng(1603)
    d, B = 8, 2.0
    Wq, Wk = rng.normal(size=(d, d)), rng.normal(size=(d, d))
    emb = rng.normal(size=(2, d)); emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    q = rng.normal(size=d) @ Wq

    def out(bits):
        X = emb[bits]; s = B * np.tanh((X @ Wk) @ q)        # every score lies in [-B, B]
        w = np.exp(s - s.max()); w /= w.sum(); return w @ X
    for n in (16, 64, 256, 1024):
        bits = rng.integers(0, 2, size=n); base = out(bits); worst = 0.
        for i in range(n):
            flipped = bits.copy(); flipped[i] ^= 1
            worst = max(worst, np.linalg.norm(out(flipped) - base))
        bound = 4 * math.exp(2 * B) / (n - 1)
        assert worst <= bound
        print(f"C n = {n:5d}: largest change from one flipped token {worst:.5f}, n x change {n * worst:.3f}, bound {bound:.4f}")


def p16_lab_hopfield():
    rng = np.random.default_rng(1604)
    d = 64

    def modern(N, beta, trials=200):
        X = rng.choice([-1., 1.], size=(N, d)); ok = 0
        for _ in range(trials):
            i = rng.integers(N); xi = np.where(rng.random(d) < 0.2, -X[i], X[i])
            s = beta * X @ xi; w = np.exp(s - s.max()); w /= w.sum()
            ok += np.array_equal(np.sign(w @ X), X[i])     # one attention step
        return ok / trials

    def classical(N, trials=200):
        X = rng.choice([-1., 1.], size=(N, d)); W = X.T @ X; np.fill_diagonal(W, 0); ok = 0
        for _ in range(trials):
            i = rng.integers(N); xi = np.where(rng.random(d) < 0.2, -X[i], X[i])
            for _ in range(5):
                xi = np.sign(W @ xi + 1e-12)
            ok += np.array_equal(xi, X[i])
        return ok / trials
    for N in (16, 256, 4096):
        print(f"D modern Hopfield, N = {N:4d}: beta = 1/sqrt(d) {modern(N, d ** -0.5):.2f}, beta = 1 {modern(N, 1.0):.2f}")
    for N in (4, 8, 16):
        print(f"D classical Hopfield, N = {N:2d}: {classical(N):.2f}")


def p16_lab_icl_gd():
    rng = np.random.default_rng(1605)
    n, dx, eta, K = 32, 5, 0.02, 4
    Xc = rng.normal(size=(n, dx)); w_true = rng.normal(size=dx)
    yc = Xc @ w_true + 0.1 * rng.normal(size=n); xq = rng.normal(size=dx)
    Z = np.zeros((n + 1, dx + 1)); Z[:n, :dx] = Xc; Z[:n, dx] = yc; Z[n, :dx] = xq
    WKQ = np.zeros((dx + 1, dx + 1)); WKQ[:dx, :dx] = np.eye(dx)      # score = x_i . x_j
    WV = np.zeros((dx + 1, dx + 1)); WV[dx, dx] = -eta                # value = -eta * y-slot
    key_mask = np.ones(n + 1); key_mask[n] = 0.                       # the query is not a key
    w = np.zeros(dx); gd, attn = [], []
    for _ in range(K):
        Z = Z + ((Z @ WKQ @ Z.T) * key_mask[None, :]) @ Z @ WV         # linear self-attention layer
        w = w + eta * Xc.T @ (yc - Xc @ w)                             # one GD step from w = 0
        gd.append(w @ xq); attn.append(-Z[n, dx])
    assert np.allclose(gd, attn, atol=1e-12)
    print("E GD predictions:       ", np.round(gd, 4))
    print("E attention predictions:", np.round(attn, 4), " least squares:", round(float(np.linalg.lstsq(Xc, yc, rcond=None)[0] @ xq), 4))


def p16_lab_variants():
    rng = np.random.default_rng(1606)
    s = rng.normal(size=10); V = rng.normal(size=(10, 4)); b = 1.5
    w = np.exp(s) / (np.exp(b) + np.exp(s).sum())                    # learned sink in the denominator
    s_aug = np.append(s, b); V_aug = np.vstack([V, np.zeros(4)])       # same as a virtual zero-value key
    assert np.allclose(w @ V, (np.exp(s_aug) / np.exp(s_aug).sum()) @ V_aug)
    print(f"F sink: mass on real keys {w.sum():.3f}")
    for n in (64, 1024, 16384):
        sc = rng.normal(size=n)
        print(f"F sigmoid, n = {n:5d}: total weight without bias {(1 / (1 + np.exp(-sc))).sum():7.1f}, "
              f"with -log n bias {(1 / (1 + np.exp(-(sc - np.log(n))))).sum():.3f}")
    n, rel = 32, 7
    common = 0.5 * rng.normal(size=n)
    s1 = common.copy(); s1[rel] += 3.0                                 # signal plus a shared distraction
    sm = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    for lam in (0.0, 0.5, 0.8):
        a = sm(s1) - lam * sm(common)
        print(f"F differential, lambda = {lam}: weight on relevant key {a[rel]:.3f}, "
              f"absolute weight elsewhere {np.abs(np.delete(a, rel)).sum():.3f}")


for p16_lab in (p16_lab_lipschitz, p16_lab_dobrushin, p16_lab_sensitivity, p16_lab_hopfield, p16_lab_icl_gd, p16_lab_variants):
    p16_lab()
```

## Interview questions with model answers

**"Why divide by $\sqrt{d_k}$?"** With unit-variance query and key components, the dot product has variance $d_k$; large scores saturate the softmax, whose Jacobian then nearly vanishes. Dividing by $\sqrt{d_k}$ restores unit variance at initialization, independent of head size.

**"Why separate query, key, and value projections?"** They let what a token searches for, what it is matched on, and what it transmits differ, and make attention asymmetric; a single shared projection would give symmetric scores $XX^\top$.

**"How does causal masking work, and why is training still parallel?"** Scores for future keys are set to $-\infty$ before the softmax, so their weights are exactly zero; with teacher forcing all positions are predicted in one pass, giving $S-1$ within-sequence next-token targets unless the data supply an additional target.

**"What is the complexity of self-attention?"** Projections cost $8SD^2$ FLOPs and the core $4S^2D$ per sequence per layer; naive memory for scores is $O(BHS^2)$. Parameters are $4D^2$, independent of sequence length.

**"Why multiple heads?"** Each head computes one attention distribution per query; multiple heads in lower-dimensional subspaces let a token gather different kinds of information at once at roughly the same total cost.

**"Can you read attention weights as an explanation?"** Not reliably: they ignore value norms, later layers, and the output projection, and different weight patterns can yield the same output.

## Hard interview questions with worked answers

These questions follow the conventions of Chapter 1's question section. The Transformer is the architecture most interviewers probe in depth, and candidate reports from research labs describe both whiteboard derivations and live implementation of attention. The questions below go past the definitions in the short list above.

**Q1 (math). "Count the parameters of GPT-2 small from its configuration: 12 layers, $d=768$, vocabulary 50,257, context 1,024."** Each layer has attention projections $W_Q,W_K,W_V,W_O$ of size $d\times d$, so $4d^2$, and an MLP with hidden size $4d$, so $8d^2$; that is $12d^2$ per layer, plus biases and two LayerNorms ($13d$ for attention and MLP biases plus $4d$ for norms, which is small). For $d=768$, $12d^2=7.08$ million per layer and $84.9$ million for 12 layers. The token embedding has $50{,}257\times768=38.6$ million parameters and the learned position embedding $1{,}024\times768=0.79$ million. With the output layer tied to the token embedding, the total is about $124$ million, the published figure. The rule $N\approx12Ld^2$ for the non-embedding parameters is worth memorizing; for models with gated MLPs and grouped-query attention, the per-layer count is $2d^2+2dn_{\text{kv}}d_h+3dh_{\text{ff}}$ (Chapter 18).

**Q2 (math). "How many FLOPs does the forward pass of a decoder cost per token, including attention?"** The weight matrix multiplications cost about $2N$ FLOPs per token, where $N$ is the non-embedding parameter count. Attention adds, per layer, the score computation $QK^\top$ and the weighted sum with $V$: for a token attending to $n$ previous positions, $2nd$ for the scores and $2nd$ for the values, so $4nd$ per layer. Averaged over a training sequence of length $n_{\text{ctx}}$ with causal masking, each token attends to about $n_{\text{ctx}}/2$ positions, giving $2Ln_{\text{ctx}}d$ per token, the term in Kaplan et al.'s estimate $C_{\text{forward}}\approx2N+2Ln_{\text{ctx}}d$ (without the causal saving many references write $4Ln_{\text{ctx}}d$, which counts the masked half). For GPT-2 small at $n_{\text{ctx}}=1024$, the attention term is $2\times12\times1024\times768\approx1.9\times10^7$ against $2N\approx1.7\times10^8$, about 11%. The attention fraction is $n_{\text{ctx}}/(12d)$ for $N=12Ld^2$, which exceeds one half when the context is longer than about $12d$: for $d=4096$, beyond roughly 49,000 tokens.

**Q3 (depth). "Write multi-head attention from memory. Where do people make shape mistakes?"** For input $X\in\mathbb{R}^{B\times S\times d}$, compute $Q=XW_Q$ and similarly $K$ and $V$, reshape each to $B\times S\times h\times d_h$ with $d_h=d/h$, transpose to $B\times h\times S\times d_h$, compute scores $QK^\top/\sqrt{d_h}$ of shape $B\times h\times S\times S$, add the mask, apply softmax over the last dimension (the keys), multiply by $V$, transpose back to $B\times S\times h\times d_h$, reshape to $B\times S\times d$, and apply $W_O$. The common mistakes are: reshaping to $(B,h,S,d_h)$ directly instead of reshaping to $(B,S,h,d_h)$ and then transposing, which scrambles tokens and heads silently because the shapes still match; calling `view` on a non-contiguous tensor after the transpose (it raises an error, and `reshape` or `contiguous()` is needed); applying softmax over the wrong axis; scaling by $\sqrt d$ instead of $\sqrt{d_h}$; and broadcasting a padding mask of shape $(B,S)$ against the query axis instead of the key axis. The laboratory below checks a from-scratch implementation against PyTorch's.

**Q4 (depth). "Why does attention use a softmax? Could you use a sigmoid or no normalization?"** The softmax turns scores into a convex combination of values, so the output stays in the convex hull of the values and its scale does not depend on the number of keys. It also creates competition between keys, which makes sharp retrieval possible: increasing one score decreases the others' weights. Without normalization, outputs would grow with sequence length, and the model would have to learn to compensate for the length. A sigmoid, applied independently to each score, lets a query attend fully to several keys or to none, and recent work (Ramapuram et al., 2024) shows that sigmoid attention works if a bias of about $-\log n$ is added to the scores so that the total weight starts near one; without it, the output norm at initialization scales with $n$. Linear attention replaces the softmax by a kernel feature map to obtain linear cost (Chapter 1, Q10), at some loss of retrieval precision. The softmax's main costs are the nonlinearity that prevents reordering the matrix product and a need for numerically stable computation.

**Q5 (math). "What happens to attention without the $1/\sqrt{d_k}$ scaling, quantitatively?"** With independent unit-variance components, the score $q^\top k$ has variance $d_k$. For $d_k=128$, scores have a standard deviation of about $11.3$, and the softmax over 512 keys becomes very peaked: in the laboratory the mean entropy of the attention distribution is $0.57$ nats without scaling against $5.73$ with it (the uniform distribution has $6.24$), and the largest weight averages $0.80$ against $0.03$. The gradient of the softmax with respect to the score of key $j$ is proportional to $p_j$ (Chapter 2, Q9), so keys with negligible weight receive negligible gradient: without scaling, almost all of the learning signal for the keys goes to one or two of them per query, and the model cannot easily learn to move attention to keys it currently ignores. Aggregated over 64 queries, only 28% of the keys receive more than 1% of the largest key gradient without scaling, against all of them with scaling. The gradient with respect to the queries is not small in norm, because it is multiplied by the large unscaled scores, which is a second problem: the effective learning rate of the attention projections grows with $\sqrt{d_k}$. As norms grow further during training, the distribution approaches one-hot and the Jacobian $\mathrm{diag}(p)-pp^\top$ approaches zero, which is the saturation that Vaswani et al. gave as the reason for the scaling. With the scaling, scores start with unit variance and the attention distribution starts diffuse. Some models replace the fixed scaling by a learned temperature or by normalizing queries and keys (QK-norm, Q8), which keeps the scores controlled during training as well.

**Q6 (debugging). “Your attention becomes NaN in float16. Where do you start?”** First check whether the scores are finite before masking. Moving the softmax to FP32 cannot repair a product that already overflowed. Then count the valid keys per query. In FP16, converting a mask value of $-10^9$ can overflow to negative infinity or raise a conversion error, depending on how the value is constructed. For a row filled with negative infinity, a naive stable softmax subtracts its maximum and computes $-\infty-(-\infty)$. A finite sentinel avoids that subtraction but assigns a uniform distribution if it fills the row. Use a Boolean allowed mask and choose what an empty row means. The reference lab returns zero with zero gradient and tests that convention in both passes. If you switch to a fused implementation, run the same mask fixture on the target backend.

**Q7 (depth). "Self-attention without residual connections and MLPs: what happens with depth?"** Dong, Cordonnier, and Loukas (2021) showed that a stack of pure self-attention layers loses rank doubly exponentially with depth: the token representations converge to a rank-one matrix, in which every token has the same representation. The intuition is that each attention layer averages tokens with positive weights, a smoothing operator that pulls all rows towards a common vector, and composing such averages contracts differences quickly. In the laboratory, after 12 random attention layers without residual connections, the centred token matrix has relative norm $0.0$ (all tokens identical up to rounding), while with residual connections it keeps a relative spread of $0.09$. Skip connections counteract this decisively, by adding back each token's own representation, and MLPs help further, while layer normalization alone does not. This is a theoretical reason the residual stream is essential in Transformers, beyond the optimization argument of Chapter 13, Q6, and it relates to over-smoothing in graph neural networks (Chapter 49), which are attention-like averaging over neighbourhoods.

**Q8 (depth). "What are attention-logit growth and entropy collapse, and how are they prevented?"** During training, the norms of queries and keys can grow, which increases the scale of the scores and makes attention distributions very sharp. Zhai et al. (2023) linked low attention entropy to training instability, and Dehghani et al. (2023), training a 22-billion-parameter ViT, observed attention logits growing without bound, causing loss divergence. The remedies are QK-normalization, applying LayerNorm or RMSNorm to queries and keys before the dot product so that score magnitude is controlled by a learned scale; capping logits with a soft bound such as $c\tanh(s/c)$ (used in some Gemma models); reparametrizing weights with spectral normalization (Zhai et al.'s σReparam); and smaller learning rates for the attention projections. These are now standard parts of large-scale recipes.

**Q9 (breadth). "Encoder-only, decoder-only, encoder–decoder: when do you choose each?"** Encoder-only models (BERT) use bidirectional attention and are trained with masked-token prediction; they produce contextual representations for classification, retrieval, and tagging, but do not generate text naturally. Decoder-only models (GPT, LLaMA) use causal attention and next-token prediction; every token yields a training signal, generation and in-context learning are natural, and one architecture handles all tasks as text continuation, which together with scaling made them dominant. Encoder–decoder models (T5, original Transformer) encode an input bidirectionally and decode with cross-attention to it; they are efficient when the input is long and the output short (summarization, translation, speech recognition with Whisper), since the input is processed once without causal restrictions. At equal compute, decoder-only models are simpler to scale and serve, which is the main reason they prevailed for general-purpose language models.

**Q10 (depth). "Why does the KV cache store keys and values but not queries?"** In autoregressive decoding, the new token's query must be compared with the keys of all previous tokens and used to weight their values; previous tokens' queries are never needed again, because their outputs have already been computed and causal masking means they never attend to the new token. So each step computes one query, one key, and one value for the new token, appends the key and value to the cache, and attends over the cache. The cache size per token is $2Ln_{\text{kv}}d_h$ elements, which grouped-query attention reduces by sharing each key–value head among several query heads (a factor $h/n_{\text{kv}}$, eight for LLaMA-2-70B). Without the cache, each step would recompute keys and values for the entire prefix, turning generation of $n$ tokens into $O(n^2)$ projection work in addition to the $O(n^2)$ attention (Chapter 44).

**Q11 (depth). "What is an attention sink?"** Xiao et al. (2023) observed that many attention heads in trained language models put a large share of their attention on the first token of the sequence, whatever it is, especially in later layers. Because softmax weights must sum to one, a head that has nothing relevant to attend to needs somewhere to put its probability mass, and the first token, visible to every query, becomes that place; its value vectors often have small norm, so attending there is a near no-op. A practical consequence is that sliding-window inference that evicts the first tokens from the KV cache breaks down catastrophically, while keeping a few initial "sink" tokens plus the recent window (StreamingLLM) restores stable perplexity on very long streams. Related fixes add a learnable sink token or allow the softmax denominator an extra constant term ("softmax plus one"), and gated attention variants reduce the phenomenon.

**Q12 (depth). "What does the MLP block do that attention cannot?"** Attention moves information between positions: each output is a data-dependent weighted average of value vectors, which is linear in the values for fixed weights. The MLP processes each position independently with a wide nonlinear map, and holds about two thirds of the parameters of a standard block. Interpretability work suggests that MLPs act as key–value memories (Geva et al., 2021): the first layer's rows detect input patterns and the second layer's columns write associated outputs into the residual stream, and factual associations can be located in and edited through specific MLP layers (Meng et al., 2022). A useful one-sentence answer is that attention routes information and the MLP transforms and stores it; removing MLPs leads to the rank collapse of Q7 and to much worse models at equal parameter counts.

**Q13 (math). "What is the memory cost of naive attention at training time for a 7B-parameter model with sequence length 8,192, and how does FlashAttention change it?"** For a model with 32 layers and 32 heads, the score matrix per layer is $B\times32\times8192\times8192$ elements. Per sequence and layer in bfloat16 this is $32\times8192^2\times2$ bytes $=4.3$ GB, and storing the attention probabilities for the backward pass for all 32 layers needs about 137 GB per sequence, which does not fit on any single accelerator. FlashAttention never stores the full matrix: it computes attention in tiles with the online softmax and saves only the output and the per-row log-sum-exp statistics, $O(S)$ per head, recomputing the tiles during the backward pass (Chapter 2, Q9; Chapter 39). The memory becomes linear in $S$, and because the computation is memory-bound in the naive implementation, the reduced memory traffic also makes it several times faster despite the recomputation.

```python
# Checks for the interview answers of this section.
import numpy as np, torch, math
torch.manual_seed(0)

# Q1: GPT-2 small parameter count from its configuration.
L, d, V, ctx = 12, 768, 50257, 1024
per_layer = 12 * d * d + 13 * d + 4 * d; total = L * per_layer + V * d + ctx * d + 2 * d
print(f"Q1 per layer {per_layer:,}, total {total:,}")

# Q2: attention share of forward FLOPs.
N = 12 * L * d * d
print(f"Q2 2N = {2 * N:.3e}, 2 L ctx d = {2 * L * ctx * d:.3e}, ratio {2 * L * ctx * d / (2 * N):.3f}, crossover ctx for d=4096: {12 * 4096}")

# Q3: from-scratch multi-head attention equals torch's implementation.
B, S, h = 2, 7, 4; X = torch.randn(B, S, d // 8)
mha = torch.nn.MultiheadAttention(d // 8, h, batch_first=True, bias=False)
Wq, Wk, Wv = mha.in_proj_weight.chunk(3); Wo = mha.out_proj.weight; dm = d // 8; dh = dm // h
def mine(X, causal=True):
    q, k, v = (X @ W.T for W in (Wq, Wk, Wv))
    q, k, v = (t.view(B, S, h, dh).transpose(1, 2) for t in (q, k, v))
    s = q @ k.transpose(-1, -2) / math.sqrt(dh)
    if causal: s = s.masked_fill(torch.triu(torch.ones(S, S, dtype=torch.bool), 1), float('-inf'))
    o = torch.softmax(s, -1) @ v
    return o.transpose(1, 2).reshape(B, S, dm) @ Wo.T
ref = mha(X, X, X, attn_mask=torch.triu(torch.ones(S, S, dtype=torch.bool), 1), need_weights=False)[0]
print("Q3 from-scratch vs torch MHA:", (mine(X) - ref).abs().max().item())
wrong = (X @ Wq.T).view(B, h, S, dh)   # the wrong reshape: same shape, scrambled content
print("Q3 wrong reshape differs from correct one:", (wrong - (X @ Wq.T).view(B, S, h, dh).transpose(1, 2)).abs().max().item() > 0)

# Q5: attention entropy, top weight, and how many keys receive gradient, with and without 1/sqrt(dk).
dk, n = 128, 512
for scaled in (True, False):
    q = torch.randn(64, dk); k = torch.randn(n, dk, requires_grad=True)
    s = q @ k.T / (math.sqrt(dk) if scaled else 1.0); p = torch.softmax(s, -1)
    ent = -(p * torch.log(p + 1e-30)).sum(-1).mean().item()
    (p @ torch.randn(n, 1)).sum().backward()
    gk = k.grad.norm(dim=-1); share = (gk > 0.01 * gk.max()).float().mean().item()
    print(f"Q5 scaled={scaled}: mean entropy {ent:.2f} nats (uniform {math.log(n):.2f}), top weight {p.max(-1).values.mean().item():.3f}, keys with >1% of the max key-gradient {share:.3f}")

# Q6: masking in float16.
print("Q6 float16(-1e9):", torch.tensor(-1e9).half().item())
row = torch.full((4,), torch.finfo(torch.float16).min, dtype=torch.float16)
print("Q6 softmax of a fully masked row with finfo.min:", torch.softmax(row.float(), 0).tolist(), " with -inf:", torch.softmax(torch.full((4,), float('-inf')), 0).tolist())

# Q7: rank collapse of pure attention vs attention with residual connections.
def stack(residual, depth=12, S=32, dm=64):
    torch.manual_seed(3); Xs = torch.randn(S, dm)
    for _ in range(depth):
        Wq_, Wk_, Wv_ = (torch.randn(dm, dm) / math.sqrt(dm) for _ in range(3))
        A = torch.softmax((Xs @ Wq_) @ (Xs @ Wk_).T / math.sqrt(dm), -1); out = A @ Xs @ Wv_
        Xs = Xs + out if residual else out
        Xs = Xs / Xs.norm(dim=-1, keepdim=True).mean()
    sv = torch.linalg.svdvals(Xs - Xs.mean(0)); return (sv[0] ** 2 / (sv ** 2).sum()).item(), (Xs - Xs.mean(0)).norm().item() / Xs.norm().item()
print("Q7 (top singular share of centred tokens, relative spread) pure attention:", [round(v, 4) for v in stack(False)], " with residuals:", [round(v, 4) for v in stack(True)])

# Q10: GQA cache reduction for a Llama-2-70B-like model.
print("Q10 KV bytes/token MHA vs GQA (L=80, d_h=128, bf16):", 2 * 80 * 64 * 128 * 2, 2 * 80 * 8 * 128 * 2, " ratio", 64 // 8)

# Q13: naive attention probability memory for a 7B-like model at S = 8192.
S13 = 8192; per_layer = 32 * S13 * S13 * 2; print(f"Q13 per layer {per_layer / 1e9:.2f} GB, 32 layers {32 * per_layer / 1e9:.1f} GB per sequence")
```


### Worked chains on attention theory

These questions follow up the theory sections above. Each answer states the result, the assumption it rests on, and the experiment that would test it.

**Q14 (math). "Is self-attention Lipschitz? Why would anyone care in a pre-norm model?"** Not globally. With scalar tokens and identity projections, the derivative of a token's output with respect to itself is $`P_{ii}+\mathrm{Var}_{P_i}(x)+P_{ii}x_i(x_i-f_i)`$; a token at the origin attends uniformly, and the derivative becomes $1/n$ plus the variance of the other tokens, which grows quadratically with their scale (Kim, Papamakarios and Mnih, 2021, prove the general statement). In a pre-norm model the inputs are normalised, so the local constant is finite, but it scales with $\Vert W_QW_K^\top\Vert$ times the squared input radius. When the query and key weights grow during training, the layer's sensitivity grows with them, which is one reading of attention-logit growth. The follow-up "how would you get a certified Lipschitz layer?" has the answer L2 attention with tied query and key projections, or bounding the score scale with QK-normalisation and a fixed temperature; the first gives a proof, the second only a bound on this particular source of growth.

**Q15 (depth). "Why do Transformers fail at parity on longer strings, and does chain-of-thought fix it?"** With scores bounded independently of length, one token can move a head's output by at most $4Re^{2B}/(n-1)$, so flipping one bit moves the output by $O(1/n)$, while parity requires the answer to flip (Hahn, 2020). A model can compute parity at the lengths it was trained on by growing its scores, but the solution does not extrapolate; scaling logits by $\log n$ is the known theoretical repair (Chiang and Cholak, 2022). More generally, fixed-depth log-precision Transformers lie in $\mathsf{TC}^0$, so under $\mathsf{TC}^0\ne\mathsf{NC}^1$ they cannot track the state of arbitrary automata. Chain of thought adds serial steps: with a number of steps linear in the input, a decoder can recognise all regular languages, which includes parity, by writing the running state (Merrill and Sabharwal, 2024). The experiment that separates "cannot represent" from "did not learn" trains at lengths up to 40 and tests at 80, with and without a scratchpad that writes the running parity, and checks whether the scratchpad model's errors are local (a wrong bit propagated) rather than chance-level.

**Q16 (math). "Show that attention can implement one step of gradient descent on the examples in the prompt."** Put examples as tokens $(x_i,y_i)$ and the query as $(x_q,0)$. A linear self-attention layer with scores $x_i^\top x_j$, values equal to $-\eta$ times the $y$ slot, and the query excluded as a key, adds $-\eta\sum_i(x_i^\top x_j)y_i$ to each token's $y$ slot. For the query this is $-\eta\thinspace x_q^\top\sum_ix_iy_i=-w_1^\top x_q$, minus the prediction after one gradient step from zero; for the examples it turns targets into residuals, so $K$ layers run $K$ steps (the laboratory checks four layers to $10^{-12}$). The interviewer's follow-up is usually whether large models really do this. The fair answer separates the existence proof, the small-scale evidence that trained models on synthetic regression match least squares or gradient descent (Garg et al., 2022; Akyürek et al., 2023; von Oswald et al., 2023), and the open question for natural language, where induction-head circuits are the better-documented mechanism.

**Q17 (debugging). "Retrieval accuracy of a long-context model falls as the haystack grows, although every position is inside the trained range. Explain and propose fixes."** A head that must pick one key out of $n$ needs its score margin $\Delta$ to exceed about $\log((n-1)\mathbb{E}[e^s])$; a margin learned at shorter lengths therefore buys less focus at longer ones, independently of positional encoding. Measure it directly: log the attention weight on the needle and the entropy of the retrieving heads as functions of $n$. If the weight falls like $1/n$ with stable scores, the cause is dilution. Fixes are a length-dependent temperature (the YaRN factor or scalable softmax, Chapter 17), training on longer contexts so the margin grows, sparse or top-$`k`$ attention that removes most distractors (Chapter 21), or a differential head that cancels common-mode attention. If the scores themselves degrade at long range, look instead at the positional scheme.

**Q18 (design). "Some heads should output nothing for most tokens. Compare the ways to let them."** Standard softmax forces the row to sum to one, so heads learn sinks: they park mass on a token with a small value vector, usually the first, which breaks cache eviction and creates massive activations. A learned sink logit adds $e^{b}$ to the denominator, equivalent to a virtual zero-value key; it costs one parameter per head and keeps softmax kernels (gpt-oss). An output gate $\sigma(xW^g)$ multiplies the head output and can switch the head off per token, and it also adds a nonlinearity between the value and output projections (Qiu et al., 2025; Qwen3-Next). Sigmoid attention removes the row constraint altogether but needs a $-\log n$ bias to keep the output scale independent of length, and changes kernels. The choice depends on what must be preserved: compatibility with existing softmax kernels and checkpoints favours the sink logit; a measured quality gain at scale is reported for the gate.

**Q19 (math). "Prove that a stack of attention layers without residual connections drives tokens together."** Each row of $P$ is a probability vector. For two rows the difference $\delta$ sums to zero, so $`(Pv)_i-(Pv)_{i'}=\sum_j\delta_jv_j\le\frac12\Vert\delta\Vert_1(\max v-\min v)`$, and the spread of any feature contracts by the Dobrushin coefficient $\tau(P)\le1-e^{-2B}$ when scores lie in $[-B,B]$. Repeated layers contract geometrically; because the scores depend on the tokens, $\tau$ shrinks as the tokens converge, giving the doubly exponential rate of Dong et al. (2021). Residual connections stop it because $X+PXW$ is no longer an averaging operator.

**Q20 (research). "Is attention a Hopfield network, and does the analogy predict anything testable?"** Yes in a precise sense: one attention step with keys equal to values is the concave–convex update that decreases the modern Hopfield energy $`-\mathrm{lse}_\beta(X^\top\xi)+\frac12\Vert\xi\Vert^2`$ (Ramsauer et al., 2020). The analogy predicts that one-step retrieval needs $\beta\Delta\gtrsim\log N$, so heads that retrieve among many candidates need large effective inverse temperature, and that low-$`\beta`$ heads behave as global or metastable averages. Both can be measured in a trained model by estimating each head's score gaps and entropy against context size. In the laboratory, raising $\beta$ from $1/\sqrt d$ to 1 raises one-step recovery among 4,096 stored patterns from 0 to 91 percent.

## Exercises

**Exercise 16.1.** Show that the softmax Jacobian at a one-hot distribution is zero, and connect this to the $\sqrt{d_k}$ scaling.

*Solution.* $J=\mathrm{diag}(p)-pp^\top$; with $p=e_i$, $\mathrm{diag}(e_i)=e_ie_i^\top$, so $J=0$. Unscaled scores with variance $d_k$ push softmax toward one-hot, killing gradients.

**Exercise 16.2.** For a model with $D=2048$, $H=16$, and $S=8192$, compute the attention core FLOPs and projection FLOPs per layer per sequence, and the score memory in bf16 for a batch of 4.

*Solution.* Core $4S^2D=4\cdot8192^2\cdot2048\approx5.5\times10^{11}$; projections $8SD^2=8\cdot8192\cdot2048^2\approx2.7\times10^{11}$. Scores $4\cdot16\cdot8192^2\cdot2$ bytes $=8$ GiB.

**Exercise 16.3.** A query attends to two keys with scores 2 and 0. What are the weights, and how do they change if the second key is duplicated?

*Solution.* $e^2/(e^2+1)\approx0.881$ and $0.119$. With the duplicate, $e^2/(e^2+2)\approx0.787$ and $0.106$ each, a total of $0.213$ on the duplicated content: duplication increases its share.

**Exercise 16.4.** Show that $\sum_k P_{ik}\bar P_{ik}=\sum_kO_{ik}\bar O_{ik}$.

*Solution.* $\bar P=\bar OV^\top$, so $\sum_kP_{ik}\bar P_{ik}=\sum_kP_{ik}\sum_c\bar O_{ic}V_{kc}=\sum_c\bar O_{ic}\sum_kP_{ik}V_{kc}=\sum_c\bar O_{ic}O_{ic}$.

**Exercise 16.5.** Why does padding with left padding in a decoder-only model require adjusted position indices?

*Solution.* With left padding, real tokens start at different column positions in different rows; if positions are taken from column indices, the same token sequence gets different positions depending on its padding, changing the model's computation. Position indices must count from each row's first real token.


**Exercise 16.6.** Show that the entropy of $p=\mathrm{softmax}(\beta s)$ satisfies $`\mathrm{d}H/\mathrm{d}\beta=-\beta\thinspace\mathrm{Var}_p(s)`$.

*Solution.* $`H=-\sum_jp_j(\beta s_j-\log Z)=\log Z-\beta\thinspace\mathbb{E}_p[s]`$. Differentiating, $`\mathrm{d}\log Z/\mathrm{d}\beta=\mathbb{E}_p[s]`$ and $`\mathrm{d}\thinspace\mathbb{E}_p[s]/\mathrm{d}\beta=\mathbb{E}_p[s^2]-\mathbb{E}_p[s]^2`$, so $`\mathrm{d}H/\mathrm{d}\beta=\mathbb{E}_p[s]-\mathbb{E}_p[s]-\beta\thinspace\mathrm{Var}_p(s)`$.

**Exercise 16.7.** A head has a learned sink logit $b$. Show that $\partial o/\partial b=-p_{\mathrm{sink}}\thinspace o$ for the head output $o=\sum_jp_jv_j$.

*Solution.* With $D=e^b+\sum_ke^{s_k}$, $\partial p_j/\partial b=-e^{s_j}e^b/D^2=-p_jp_{\mathrm{sink}}$, so $\partial o/\partial b=-p_{\mathrm{sink}}\sum_jp_jv_j$.

**Exercise 16.8.** Compute the Dobrushin coefficient of $`P=\begin{bmatrix}0.9&0.1\cr 0.3&0.7\end{bmatrix}`$ and find a vector for which the contraction bound is tight.

*Solution.* $\tau=\frac12(0.6+0.6)=0.6$. For $v=(1,0)$, $Pv=(0.9,0.3)$, whose spread is $0.6=\tau\cdot1$.

**Exercise 16.9.** Sigmoid attention with bias $-\log n$ has total weight close to $\mathbb{E}[e^{s}]$ for large $n$. What is it for Gaussian scores of standard deviation 2, and what does that say about the bias as a normaliser?

*Solution.* $\mathbb{E}[e^{s}]=e^{\sigma^2/2}=e^2\approx7.4$. The bias removes the dependence on $n$ but not on the score scale; models therefore also control the score scale (QK-normalisation) or learn the bias.

**Exercise 16.10.** One relevant key competes with 4,095 distractors whose scores have $\mathbb{E}[e^{s}]=1.65$. What score margin gives the relevant key a weight of 0.9?

*Solution.* $e^\Delta/(e^\Delta+4095\cdot1.65)=0.9$ gives $e^\Delta=9\cdot4095\cdot1.65$, so $\Delta=\log(60{,}811)\approx11.0$.

### Graded practice in interview form

The questions below are grouped by difficulty: warm-up questions check definitions and shapes, standard questions are the calculations and explanations that come up in most machine-learning interviews about Transformers, and hard questions ask for a proof or a design defended under follow-up. A Python check at the end reproduces every number.

#### Warm-up

**Exercise 16.11.** In a causal decoder, what is the attention output of the first token, whatever the scores?

*Solution.* The first token may attend only to itself. A softmax over one score gives weight one, so the output is its own value vector. Its score therefore receives no gradient through the softmax, which is expected, not a bug.

**Exercise 16.12.** A layer has $B=2$, $S=10$, $D=512$ and $H=8$. Give the shapes of $Q$ after the head split, of the score array, and the number of attention weights.

*Solution.* Each head has width $d_h=512/8=64$, so $Q$ has shape $(2,8,10,64)$ and the scores $(2,8,10,10)$. The four projections have $4D^2=1{,}048{,}576$ weights, without biases, independent of $B$, $S$ and $H$.

**Exercise 16.13.** Why do Transformers use layer normalization rather than batch normalization?

*Solution.* Layer normalization uses the statistics of one token's own features, so it computes the same thing for every token regardless of the batch, at training and at generation time, when only one new token may be processed. Batch normalization would mix statistics across unrelated sequences and padding, and would need running averages at inference.

#### Standard

**Exercise 16.14.** A model has 32 layers and 32 heads of width 128 with standard multi-head attention, served in 16-bit precision. How large is the KV cache for 16 sequences of 4,096 tokens? What changes with 8 key-value groups?

*Solution.* Per token, $2\cdot32\cdot32\cdot128\cdot2=524{,}288$ bytes, or 0.5 MiB. One 4,096-token sequence needs 2 GiB, and 16 sequences need 32 GiB. A model of this shape has about 7 billion parameters, whose 16-bit weights take about 13 GiB, so the cache is larger than the model. With 8 key-value groups the cache shrinks by a factor of 4, to 8 GiB.

**Exercise 16.15.** Count the parameters of one layer of a model with $D=8192$, 64 query heads and 8 key-value heads of width 128, and a SwiGLU MLP of hidden width 28,672, ignoring normalization weights. With 80 layers and a vocabulary of 32,000 with separate input and output embeddings, what is the total?

*Solution.* The query and output projections are $D\times D$ each, $2D^2\approx134.2$ million. The key and value projections map $D$ to $8\cdot128=1024$, $2\cdot D\cdot1024\approx16.8$ million. The MLP has three matrices of $D\times28{,}672$, about 704.6 million. A layer has about 855.6 million weights, and 80 layers have 68.45 billion. The two embedding tables add $2\cdot32{,}000\cdot8192\approx0.52$ billion, for about 69.0 billion, consistent with the published size of such a 70-billion-parameter model. The MLP holds more than 80 percent of each layer.

**Exercise 16.16.** Why is generating one token at a time slow, even on a fast accelerator? Estimate the upper bound on tokens per second for a 7-billion-parameter model in 16-bit precision on a device with 2 TB/s of memory bandwidth, at batch size one.

*Solution.* Each generated token requires reading every weight from memory once, 14 GB for 7 billion 16-bit weights, and performs only about two floating-point operations per weight read. The arithmetic units wait for memory. At 2 TB/s, reading 14 GB takes about 7 ms, so the bound is about 140 tokens per second, before counting the KV cache reads. Batching several sequences reuses each weight read for several tokens, which is why serving systems batch requests.

**Exercise 16.17.** A causal language model's training loss falls almost to zero within a few hundred steps on ordinary text. What do you suspect, and how do you test it?

*Solution.* A leak of future tokens into the prediction, most often a wrong or missing causal mask, or targets that are not shifted by one position. Test it directly: run the model on a sequence, change only the tokens after position $t$, and check that the outputs at positions up to $t$ are bitwise unchanged. Also check that the target at position $t$ is the token at $t+1$.

**Exercise 16.18.** A model with learned absolute position embeddings was trained on 2,048 tokens. What happens at 8,192 tokens? And with RoPE?

*Solution.* With learned absolute embeddings there is no vector for positions beyond 2,047, so the model either cannot run or must reuse untrained vectors. With RoPE every position has a well-defined rotation, but the slowest frequencies now reach angles never seen in training, and quality usually degrades. Practical extensions rescale the rotation frequencies and fine-tune briefly on longer text, as Chapter 17 explains.

#### Hard

**Exercise 16.19.** Show that the softmax Jacobian $J=\mathrm{diag}(p)-pp^\top$ is positive semidefinite, that the all-ones vector is in its null space, and explain both facts.

*Solution.* For any vector $v$, $v^\top Jv=\sum_jp_jv_j^2-\big(\sum_jp_jv_j\big)^2$. This is the variance of $v$ under the distribution $p$, which is nonnegative. For $v=\mathbf 1$ the variance is zero, and indeed $J\mathbf 1=p-p(\mathbf 1^\top p)=0$. The null direction says that adding the same constant to every score leaves the softmax unchanged, which is why implementations may subtract the row maximum. Positive semidefiniteness says that the softmax is the gradient of the convex function log-sum-exp.

**Exercise 16.20.** Show that RoPE does not change the length of a query or key, and that a token's score with itself does not depend on its position.

*Solution.* A rotation is orthogonal, $R(\phi)^\top R(\phi)=I$, so $\Vert R(\phi)q\Vert=\Vert q\Vert$. A token's query and key at the same position $m$ give $q^\top R(m\theta)^\top R(m\theta)k=q^\top k$, the offset being zero.

**Exercise 16.21 (design).** You must serve a 70-billion-parameter model with 80 layers, 8 key-value heads of width 128 and a 32,768-token context to 64 concurrent users on 8 accelerators with 80 GB each, in 16-bit precision. Does it fit, and what would you change?

*Solution.* The weights take about 140 GB. A full-length sequence needs $2\cdot80\cdot8\cdot128\cdot2\cdot32{,}768\approx10.7$ GB of cache, so 64 users need about 687 GB. Only $640-140=500$ GB remain, enough for about 46 full-length sequences, before activations and fragmentation. The options are: allocate the cache in pages so that the many short conversations do not reserve 32,768 slots (paged attention); store the cache in 8 bits, which halves it if quality holds; limit the context per user; or reduce concurrency. The arithmetic decides which constraint binds before any benchmark is run.

**Exercise 16.22.** A colleague removes the $1/\sqrt{d_k}$ factor and instead initializes $W_Q$ with standard deviation smaller by $\sqrt{d_k}$. Are the two models equivalent?

*Solution.* At initialization, yes: scaling $W_Q$ by $1/\sqrt{d_k}$ scales every score by the same factor. During training, no. An optimizer such as Adam takes steps of roughly fixed size in each parameter regardless of the parameter's scale. A step of that size is relatively larger for the smaller $W_Q$, so the score scale, the effective inverse temperature, grows faster. The fixed factor keeps the parameters at their usual scale and leaves the temperature to grow only as the learned weights grow.

```python
import math
import numpy as np

assert (2, 8, 10, 512 // 8) == (2, 8, 10, 64) and 4 * 512**2 == 1_048_576                      # 16.12
p16_cache = 2 * 32 * 32 * 128 * 2
assert p16_cache == 524_288 and 16 * p16_cache * 4096 / 2**30 == 32 and 16 * p16_cache * 4096 / 4 / 2**30 == 8  # 16.14
p16_d = 8192
p16_layer = 2 * p16_d**2 + 2 * p16_d * 1024 + 3 * p16_d * 28672
assert p16_layer == 855_638_016
assert round(80 * p16_layer / 1e9, 2) == 68.45 and round((80 * p16_layer + 2 * 32000 * p16_d) / 1e9, 1) == 69.0   # 16.15
assert 3 * p16_d * 28672 / p16_layer > 0.8
assert math.isclose(7e9 * 2 / 2e12, 0.007) and round(1 / 0.007) == 143                          # 16.16
p16_rng16 = np.random.default_rng(1622)
for _ in range(5):                                                                                 # 16.19
    p16_p = np.exp(p16_rng16.normal(size=6)); p16_p /= p16_p.sum()
    p16_J = np.diag(p16_p) - np.outer(p16_p, p16_p)
    assert np.linalg.eigvalsh(p16_J).min() > -1e-12 and np.allclose(p16_J @ np.ones(6), 0)
p16_seq_cache = 2 * 80 * 8 * 128 * 2 * 32768
assert round(p16_seq_cache / 1e9, 1) == 10.7 and round(64 * p16_seq_cache / 1e9) == 687
assert int((640e9 - 140e9) // p16_seq_cache) == 46                                                # 16.21
print("Chapter 16 graded practice checks pass")
```

## Fundamentals and follow-up

### Attention as a weighted average

**Fundamentals.** In a single attention row, two keys are allowed, their logits are equal, and the scalar values are 2 and 8. What output does softmax attention return?

**Follow-up.** If the raw dot products of a query with two keys are 2 and 0, and the key dimension is 4, compute the output for values 2 and 8. Then apply a mask excluding the second key.

### Worked solutions

**Fundamentals.** Softmax divides each exponentiated logit by their sum. Equal logits give weights $1/2$ and $1/2$, so the output is $1+4=5$.

**Follow-up.** Scaled dot-product attention divides both dot products by $\sqrt4=2$, producing scores 1 and 0. The output is $(2e+8)/(e+1)\approx3.61$. Exclusion makes the second exponential contribution zero and renormalizes the first weight to one. The masked output is 2.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Deep Learning (Fall 2026)](source:C02); [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes.

*Understanding Deep Learning*, chapter 12 ([B01](source:B01)), *Dive into Deep Learning*, the chapter on attention mechanisms and Transformers ([B02](source:B02)), and the MIT 6.7960 Transformers lecture ([B03](source:B03)) cover this chapter in textbook form; *Foundations of Large Language Models* ([B09](source:B09)) places it in the context of language modelling. Primary sources: Vaswani et al., "Attention is all you need" (2017); Bahdanau, Cho, and Bengio (2015); Devlin et al. (2019) for BERT; Radford et al. (2018, 2019) for GPT; Raffel et al. (2020) for T5; Bhojanapalli et al. (2020) on head rank; Michel, Levy, and Neubig (2019) on head pruning; Jain and Wallace (2019) on attention as explanation; Dong, Cordonnier, and Loukas (2021) on rank collapse; Xiao et al. (2024) on attention sinks. Phuong and Hutter, "Formal algorithms for transformers" (2022), gives precise pseudocode for every variant. For the theory sections: Kim, Papamakarios and Mnih, "The Lipschitz constant of self-attention" (2021); Dong, Cordonnier and Loukas (2021) and Noci et al. (2022) on rank collapse; Hahn, "Theoretical limitations of self-attention" (2020); Chiang and Cholak (2022); Merrill and Sabharwal, "The parallelism tradeoff" (2023) and "The expressive power of transformers with chain of thought" (2024); Liu et al., "Transformers learn shortcuts to automata" (2023); Ramsauer et al., "Hopfield networks is all you need" (2020); Olsson et al. (2022) on induction heads; Garg et al. (2022), Akyürek et al. (2023) and von Oswald et al. (2023) on in-context regression; Gu et al. (2024) and Sun et al. (2024) on sinks and massive activations; Qiu et al., "Gated attention for large language models" (2025); Ye et al., "Differential Transformer" (2024/2025); Ramapuram et al., "Theory, analysis, and best practices for sigmoid self-attention" (2024); the gpt-oss model card (OpenAI, 2025).
