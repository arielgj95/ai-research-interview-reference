# Positional information and long context

The same word can play a different role depending on where it appears. In “dog bites man” and “man bites dog”, the vocabulary is the same. The order tells us who was bitten. Attention, the central operation of a Transformer (Chapter 16), compares the content of words. As we will see in the first section, it does not notice their order. Something must be added, and this chapter is about what is added and what follows from the choice.

The second half of the title belongs to the first. A model is trained on texts of some length, for example 4,096 tokens, and then people want to use it for a book. Whether this works depends first of all on how the model represents positions, because the book contains positions and distances that never occurred in training. But we will also see that a model may handle all positions correctly and still fail on the book, because attention must now find one useful token among a hundred thousand others.

We follow three small examples. The three words above show what each method changes. A head with only four or eight coordinates is small enough to calculate every rotation by hand. And a small trained network, which must repeat a list of random tokens, shows what really happens when the list becomes longer than in training.

| Part | The question that it answers |
|---|---|
| The problem | Why does attention not see order, and what does a causal mask change? |
| Absolute positions | What can a vector per position do, and what can it not do? |
| Relative positions | How can a score depend on the distance between two tokens? |
| Rotary positions | Why do most current models rotate queries and keys? |
| No positions | How can a decoder work without any position method? |
| Beyond the trained length | What breaks, and how do interpolation, YaRN and other methods repair it? |
| Limits of long context | Which other limits remain when positions are solved? |
| Windows and memory | How does one avoid that each token reads all others? |
| Positions in programs | Padding, packing, caches and number formats |
| Images and video | What are positions in two and three dimensions? |
| Training and testing | How is long context learned, and how is it measured? |

These symbols are used throughout. A query sits at position $i$ and a key at position $j$. The model has width $D$, and one attention head works with vectors of width $d$. RoPE splits these $d$ coordinates into pairs, numbered by $c$ from 0 to $d/2-1$. Pair $c$ has the speed $\theta_c$, in radians per position. The training length is $L$, and a context that is $s$ times longer has the length $sL$. The number of keys that a query can see is $n$. The logarithm $\ln$ has base $e$. Some older formulas and programs of this chapter use $k$ or $i$ for the number of the pair. The text says so when it happens.

## The problem

### Three words in two orders

Give each word a vector with two coordinates: dog = (2, 0), bites = (1, 1), man = (0, 2). To keep the calculation short, use these vectors directly as queries, keys and values, and leave out the usual division by the square root of the width.

Take “dog” as the query. Its scores are dot products: with itself 2·2 + 0·0 = 4, with “bites” 2, and with “man” 0. The softmax turns them into weights. The exponentials are 54.60, 7.39 and 1, their sum is 62.99, and the weights are 0.867, 0.117 and 0.016. The output for “dog” is the weighted average of the values, 0.867·(2, 0) + 0.117·(1, 1) + 0.016·(0, 2) = (1.851, 0.149).

Now look back at the calculation and ask where the order of the words was used. It was not used at all. The query “dog” was compared with a *collection* of three keys. In “man bites dog” the collection is the same, so the scores, the weights and the output for “dog” are the same: (1.851, 0.149) again. The same holds for the other two words. The program prints the outputs for three orders:

```python
import numpy as np

vectors = {"dog": [2.0, 0.0], "bites": [1.0, 1.0], "man": [0.0, 2.0]}

def attend(X, causal=False):
    """Self-attention with W_Q = W_K = W_V = identity, without scaling."""
    scores = X @ X.T
    if causal:
        scores = np.where(np.tril(np.ones_like(scores)) == 1, scores, -np.inf)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True) @ X

def show(order, layers=1, **kw):
    X = np.array([vectors[w] for w in order])
    for _ in range(layers):
        X = attend(X, **kw)
    text = [f"{w} ({x:.3f}, {y:.3f})" for w, (x, y) in zip(order, X)]
    print(f"  {'  '.join(text)}")

for title, kw in [("no mask", {}), ("causal mask", {"causal": True}),
                  ("causal mask, two layers", {"causal": True, "layers": 2})]:
    print(title)
    for order in (["dog", "bites", "man"], ["man", "bites", "dog"],
                  ["bites", "dog", "man"]):
        show(order, **kw)

# The general statement on random data: permuting inputs permutes outputs.
rng = np.random.default_rng(17)
for _ in range(100):
    X, order = rng.normal(size=(6, 4)), rng.permutation(6)
    assert np.allclose(attend(X[order]), attend(X)[order])
```

| Sentence | dog | bites | man |
|---|---|---|---|
| dog bites man, no mask | (1.851, 0.149) | (1.000, 1.000) | (0.149, 1.851) |
| man bites dog, no mask | (1.851, 0.149) | (1.000, 1.000) | (0.149, 1.851) |
| dog bites man, causal | (2.000, 0.000) | (1.500, 0.500) | (0.149, 1.851) |
| man bites dog, causal | (1.851, 0.149) | (0.500, 1.500) | (0.000, 2.000) |

Without a mask, each word takes its output along when it moves. A classifier that averages the outputs, or any later layer of the same kind, receives the same vectors and cannot tell who was bitten.

### Why this always happens

The example is no accident. Put the $n$ input vectors into the rows of a matrix $X$, and let $P$ be a **permutation matrix**, a matrix that only reorders rows. The sentence in the new order is $PX$. Queries, keys and values are calculated row by row, so they are reordered in the same way: $PQ$, $PK$ and $PV$. The new score matrix is $(PQ)(PK)^\top=P(QK^\top)P^\top$. In words, both its rows and its columns are reordered. The softmax works within each row, and moving the columns of a row moves its weights with them, because the sum in the denominator does not depend on the order. So the new weight matrix is $PAP^\top$, where $A$ is the old one. The output is

```math
(PAP^\top)(PV)=PA(P^\top P)V=P(AV),
```

since $P^\top P$ is the identity: reordering and then undoing it changes nothing. The new output is the old output with its rows reordered. This property is called **permutation equivariance**. An MLP that treats each row alone has it too, and so do residual connections and layer normalization. Therefore a whole stack of such layers has it. A layer that applies the same lookup to every token moves its outputs along with the tokens, unless something in the lookup depends on the positions.

### What a causal mask changes

A decoder uses a causal mask: a token may only read itself and earlier tokens. Then “dog” at the first place sees only itself and keeps (2, 0), while “dog” at the last place sees all three words. The outputs differ, as the lower half of the table shows. So the mask already carries some information about order.

But look at the third order in the program, “bites dog man”. With one layer the last word “man” gets (0.149, 1.851), exactly as in “dog bites man”. The last token sees all words in both cases, and among the earlier words nothing says which came first. In general, one causal layer without positions tells a token *which* tokens came before it, but not in which order. With two layers the difference appears, (0.337, 1.663) against (0.375, 1.625), because the earlier words had different prefixes themselves and pass this on. The effect is weak and indirect. Encoders such as BERT have no causal mask and get no order at all. We return to decoders without positions below.

### What to ask about any method

There are several ways to let position affect the lookup. A token can carry its position in its input vector. The score for comparing two tokens can depend on their distance. A causal mask can restrict a token to the prefix available at that position. For any proposed method, ask what happens to the score when both tokens move together, and what the model does at positions or distances it did not see during training.

## Position as an invariance requirement

Before choosing a formula it helps to say which changes should matter and which should not. In mathematics, something that stays the same under a change is **invariant** under it.

For ordinary text we want two things. Reordering the words should generally change the result. But moving the whole phrase, for example because a sentence was inserted in front of it, should not change how its words relate to each other: “dog” is still two words before “man”. The first wish rules out plain attention. The second wish, **translation invariance**, says that the score of two tokens with given content should depend on the distance $i-j$ and not on $i$ and $j$ separately.

| Change of the input | Should the scores inside the phrase change? | Which methods guarantee it? |
|---|---|---|
| Swap two words | yes | all methods with positions |
| Put the whole phrase 100 tokens later | no | relative biases, ALiBi, RoPE |
| Move one word farther away | yes, but not wildly | none guarantees it, the model must learn it |
| Move an image patch one row down | yes, differently from one column to the right | two-dimensional methods |

The last row shows that the right requirement depends on the data. In an image, changing a patch's row and column is different from changing its position in a flattened list.

One more warning belongs here. The position formula alone is not the whole architecture. The attention mask, the place where the sequence begins, and any table indexed by the absolute position also decide which symmetries the network has. A causal decoder with perfectly relative scores still treats the first token of a text in a special way, because this token has nothing to its left.

## Absolute position embeddings

### Learned absolute embeddings

The simplest scheme learns one vector $p_i$ of width $D$ for each position $i$ below some maximum $L_{\max}$, and adds it to the vector $e_i$ of the token that stands there: $x_i=e_i+p_i$. The model then sees “dog at place 0” instead of “dog”. BERT and GPT-2 used this. For $D=768$ and 1,024 positions, the table has 1,024·768 = 786,432 numbers, less than one percent of the parameters of the smallest GPT-2 (Chapter 16).

The scheme is flexible, since the model can store any pattern in the table, and it works well within the trained range. It has two weaknesses at the end of the table. Position 1,024 has no row at all, so the model cannot even be run on longer text without inventing a vector. And a row learns only from texts that are long enough to reach it. If most training texts are short, the late rows are poorly trained although they exist. In the experiment later in this chapter, a learned table fails partly already at the longest *trained* length, for this reason.

### Four terms in an absolute-position score

How does an added vector change an attention score? Let $W_Q$ and $W_K$ be the matrices that turn an input column into a query and a key. Write $M=W_Q^\top W_K$, so that the score of the inputs $x$ and $y$, before scaling, is $x^\top My$. With positions added on both sides, multiply out the two sums:

```math
(e_i+p_i)^\top M(e_j+p_j)=e_i^\top Me_j+e_i^\top Mp_j+p_i^\top Me_j+p_i^\top Mp_j.
```

The first term compares content with content. The second lets the content of the query prefer certain places: “a verb looks at the start of the sentence”. The third lets a place prefer certain content. The last uses places alone. Many Python programs store vectors as rows. Then the same matrix reads $W_QW_K^\top$, and nothing else changes.

A model can learn patterns that depend on distance from these terms. But the formula does not *require* that the score stays fixed when both tokens move together. A tiny example shows it. Let the width be 1, all contents zero, $M=1$ and $p_i=i$. The score of positions 1 and 3 is 1·3 = 3. The score of positions 11 and 13 is 143. The distance is 2 in both cases. And even if the table were such that the last term depends only on the distance, the two mixed terms in the middle could still change with the absolute position.

### Sinusoidal encodings

The original Transformer did not learn its table. It used a fixed formula. For an even width $D$ and the pair number $k=0,\ldots,D/2-1$,

```math
\mathrm{PE}(p,2k)=\sin(\omega_kp),\qquad\mathrm{PE}(p,2k+1)=\cos(\omega_kp),\qquad\omega_k=10000^{-2k/D}.
```

Here $p$ is the position and $\omega_k$ is a **frequency**: how many radians the angle grows per position. (A full turn is $2\pi\approx6.283$ radians.) Each pair of coordinates is a point on a circle. The point moves on by the same angle with every position, like the hand of a clock.

Take $D=4$. There are two pairs. The first has $\omega_0=1$. The second has $\omega_1=10000^{-2/4}=1/100$. The encodings of the first positions are, rounded to four digits:

| Position | sin(p) | cos(p) | sin(p/100) | cos(p/100) |
|---|---|---|---|---|
| 0 | 0 | 1 | 0 | 1 |
| 1 | 0.8415 | 0.5403 | 0.0100 | 1.0000 |
| 2 | 0.9093 | −0.4161 | 0.0200 | 0.9998 |
| 3 | 0.1411 | −0.9900 | 0.0300 | 0.9996 |

The fast hand moves a lot from one position to the next, so it separates neighbours well. But it returns to almost the same place after 44 positions, which is close to seven full turns, so alone it would confuse positions that are far apart. The slow hand needs 628 positions for one turn. It barely separates neighbours, but it tells position 5 from position 49. Together they do both jobs, as the second hand and the hour hand do on a clock. In a wide model there are many hands, and their frequencies form a geometric sequence, which means that each is the one before times a constant factor. The **wavelength**, the number of positions for a full turn, grows from $2\pi$ to nearly $2\pi\cdot10{,}000$ positions.

### Relative shifts are linear maps

Why sines and cosines, and not simply the number $p$? One reason is that the values stay between −1 and 1 for every position. The other is a pretty property: moving on by $\delta$ positions is one fixed matrix, the same for every starting point. It follows from the two addition formulas of school trigonometry,

```math
\begin{bmatrix}\sin(\omega(p+\delta))\\\cos(\omega(p+\delta))\end{bmatrix}=\begin{bmatrix}\cos\omega\delta&\sin\omega\delta\\-\sin\omega\delta&\cos\omega\delta\end{bmatrix}\begin{bmatrix}\sin\omega p\\\cos\omega p\end{bmatrix}.
```

The first row says $\sin(\omega p+\omega\delta)=\sin\omega p\cos\omega\delta+\cos\omega p\sin\omega\delta$, and the second row is the formula for the cosine. The matrix contains $\delta$ but not $p$. Writing one such block per pair along the diagonal of a large matrix $M_\delta$ gives $\mathrm{PE}(p+\delta)=M_\delta\thinspace\mathrm{PE}(p)$ for all $p$. Vaswani et al. gave this as the reason why the model should be able to learn to attend by relative position: a linear layer can express “three places back”.

A second consequence concerns the dot product of two encodings. Each pair contributes $\sin a\sin b+\cos a\cos b=\cos(a-b)$, so

```math
\mathrm{PE}(p)^\top\mathrm{PE}(p+\delta)=\sum_{k=0}^{D/2-1}\cos(\omega_k\delta),
```

and this depends only on the distance $\delta$. The program checks both statements, and then what becomes of them inside a head.

```python
import numpy as np

def sinusoid(p, D, base=10_000):
    """The original encoding of position p: sin, cos, sin, cos, ..."""
    omega = base ** (-np.arange(0, D, 2) / D)
    out = np.empty(D)
    out[0::2], out[1::2] = np.sin(omega * p), np.cos(omega * p)
    return out

def shift_matrix(k, D, base=10_000):
    """The matrix that turns the encoding of p into the encoding of p + k."""
    M = np.zeros((D, D))
    for c in range(D // 2):
        a = k * base ** (-2 * c / D)
        M[2*c:2*c+2, 2*c:2*c+2] = [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]
    return M

for p in range(4):
    print(p, sinusoid(p, 4).round(4))
print("3 moved by 2:", (shift_matrix(2, 4) @ sinusoid(3, 4)).round(4))
print("encoding of 5:", sinusoid(5, 4).round(4))

# The dot product of two encodings depends on their distance only ...
D = 64
E = np.array([sinusoid(p, D) for p in range(1100)])
for r in (0, 1, 2, 5, 10, 100):
    print(f"distance {r:3d}:", *(round(float(E[p] @ E[p + r]), 3) for p in (0, 7, 900)))

# ... but the score of a head with its own matrix M mixes content and position.
rng = np.random.default_rng(3)
M = rng.normal(size=(D, D)) / D
content = rng.normal(size=(2, D)) * 0.5
for p in (0, 7, 900):
    print(f"positions {p}, {p + 5}: score",
          round(float((content[0] + E[p]) @ M @ (content[1] + E[p + 5])), 3))
```

The shifted encoding of position 3 agrees with the encoding of position 5 in all printed digits. The dot products for the distance 5 are 23.504 at positions 0, 7 and 900. They fall from 32 at distance 0 to 17.9 at distance 100. But the last three lines show the limit of the property. There the encodings are added to two content vectors and compared through a head's matrix. At the same distance of 5 the score is −0.56, −1.02 and 0.70, depending on where the pair of tokens stands. The encoding has a pretty structure, but the *score* is not a function of the distance alone, for the reason of the four terms.

So sinusoidal encodings are absolute encodings with a convenient structure. They provide a vector for every position, also for position one million. Being able to compute an embedding at an unseen position is much weaker than having a trained model use it well. A statement about the algebra of the encoding is no guarantee about the generalization of the complete network, and in practice, and in our experiment below, such models get worse beyond the trained length.

A small detail for programmers. If the width is odd, the last pair can be cut to its sine. This is still a valid fixed encoding, but the dot product then contains $\sin(\omega p)\sin(\omega(p+\delta))$ without its matching cosine term, and this contribution depends on the absolute position. The laboratory at the end of the chapter tests the cut table and uses an even width for the shift property.

## Relative position methods

If the score should depend on the distance, one can write the distance into the score directly. The methods of this section do that. They differ in what they add: a vector, a learned number, or a fixed number.

### Relative position representations and biases

There are three classical designs. Shaw, Uszkoreit and Vaswani (2018) add learned *vectors* that depend on the distance to the keys and values. Transformer-XL (2019) splits the score into four terms, two of which use the distance. T5 (2019) simply adds one learned *number* per distance to the score, a **relative bias**.

In all three, the score of a pair stays the same when both tokens move by the same amount, as long as the query and key vectors themselves stay the same. The output of the attention layer has this symmetry too, if the set of permitted keys moves along. This matches the intuition that a phrase means the same thing wherever it appears, and it helps the model to use what it learned at one place at every other place. In a causal decoder a rest of absolute position remains, since the mask shows more tokens to later positions, and since the first token often gets a special role as an attention sink (see below).

A practical point: a bias depends on the pair $(i,j)$, so it forms a matrix of the size of the score matrix. It must be added inside the attention kernel, which calculates the scores in blocks and never stores them. Kernels accept such an additive mask, but it costs memory traffic and can force a slower code path. Methods that only change the queries and keys, such as RoPE, do not have this problem.

### Trace a clipped offset through keys and values

In [Shaw et al.'s relative attention](https://aclanthology.org/N18-2074.pdf#page=2), let $q_i$ be a query, and let $k_j$ and $v_j$ be the key and value at a permitted position $j$, all of width $d$. A text may be long, and one cannot learn a separate vector for each distance up to 100,000. So distances are **clipped**: choose a maximum $K$, and treat everything farther away like $K$. The clipped offset is $r_{ij}=\max(-K,\min(K,j-i))$, negative for keys to the left. Each of the $2K+1$ possible values $r$ has a learned key vector $a^K_r$ and a separate learned value vector $a^V_r$. The score $s_{ij}$, the attention weight $\alpha_{ij}$ and the output $y_i$ are

```math
s_{ij}=\frac{q_i^\top(k_j+a^K_{r_{ij}})}{\sqrt d},\qquad
\alpha_{ij}=\frac{\exp(s_{ij})}{\sum_{t}\exp(s_{it})},\qquad
y_i=\sum_j\alpha_{ij}(v_j+a^V_{r_{ij}}).
```

Both sums run over the permitted keys. The key-side vector changes *how much* attention a position gets. The value-side vector changes *what* this position contributes after its weight has been chosen.

Let us follow one query. Take $d=1$, $K=2$, and a query of 1 at position 3. Two keys are permitted, at positions 0 and 2. Both have the key 0, and their values are 2 and 4. The offsets are 0 − 3 = −3 and 2 − 3 = −1, and clipping turns them into −2 and −1. Suppose the learned key numbers are $\ln3$ for the offset −2 and 0 for −1. The scores are $\ln3$ and 0, their exponentials are 3 and 1, and the weights are 3/4 and 1/4. The average of the original values is 0.75·2 + 0.25·4 = 2.5. Suppose further that the learned value numbers are +1 and −1. Then the values that enter the average are 2 + 1 = 3 and 4 − 1 = 3, and the output is 3.

Now move all positions forward by 10. The offsets, and therefore the result, are unchanged. Move only the first key one step farther back. Its clipped offset is still −2, so its position contributes the same as before. The method cannot distinguish the distances 2, 3 and 3,000. This makes it safe on long texts, in the sense that no unknown vector is ever needed, and blind beyond $K$.

### Buckets in T5

T5 keeps the idea of sharing far distances but does it gradually. With head width $d$ and head number $h$, the score is

```math
S_{ij}=\frac{q_i^\top k_j}{\sqrt{d}}+b_{h}\big(\mathrm{bucket}(i-j)\big),
```

where $b_h$ is a learned table with one number per bucket for each head. The small distances have their own buckets. Farther away a bucket covers more and more distances, because it matters whether a word is 1 or 2 places away, but hardly whether it is 101 or 102 places away.

For the causal case the usual setting has 32 buckets and a farthest distance of 128. The first 16 buckets hold the distances 0 to 15 exactly. The other 16 divide the range from 16 to 128 evenly on a logarithmic scale. A distance $r\ge16$ gets the bucket

```math
16+\left\lfloor16\cdot\frac{\ln(r/16)}{\ln(128/16)}\right\rfloor,
```

but at most 31. The brackets mean rounding down. For $r=40$: $\ln(2.5)/\ln8=0.916/2.079=0.441$, times 16 is 7.05, so the bucket is 16 + 7 = 23. In an encoder, which also looks to the right, half of the buckets serve each direction.

The table of biases extends to any length, since the last bucket covers everything beyond. Whether this is good depends on the learned number: all tokens from distance 113 on get the *same* bias, so a very long text puts more and more tokens into the same bucket.

### The Transformer-XL score

The four terms of the absolute score can also be repaired one by one. Transformer-XL does this. Let $q_i$ and $k_j$ be the query and key made from content only. Replace the key-side position by a sinusoidal vector of the *distance*, sent through its own learned matrix, and call the result $r_{i-j}$. Replace the query-side position, which should no longer matter, by two learned vectors $u$ and $v$ that are the same for all positions. Before scaling, the score is

```math
q_i^\top k_j+q_i^\top r_{i-j}+u^\top k_j+v^\top r_{i-j}.
```

Compare this with the four terms above. The first matches content with content. The second lets the content of the query prefer particular distances. The third is a preference for certain key content, whoever asks. The fourth is a preference for certain distances, whoever asks. Shifting both positions by the same amount preserves $i-j$ and so every term. The distance enters through a formula, so unlike a clipped table it exists for all distances. We come back to this model in the section on memory, because its second idea, carrying states from one text segment to the next, needs relative positions.

### ALiBi

Attention with linear biases (Press, Smith and Lewis, 2022) asks how little one can get away with. It uses no position vectors and no learned numbers. It subtracts a penalty that is proportional to the distance:

```math
S_{ij}=\frac{q_i^\top k_j}{\sqrt d}-m_h\thinspace (i-j),\qquad j\le i.
```

The **slope** $m_h$ is fixed for each head: $m_h=2^{-8h/H}$ for the heads $h=1,\ldots,H$. With eight heads the slopes are 1/2, 1/4, down to 1/256.

What does the penalty do to the weights? A key that is $r$ places farther away loses $m_hr$ points of score, so its weight is multiplied by $e^{-m_hr}$, compared with an equally good key nearby. Take $m_h=0.1$ and keys at the distances 1, 10 and 100, with equal content scores. The penalties are 0.1, 1 and 10. The weight of the farthest key is $e^{-9}\approx0.0001$ times the weight of the middle one: the scores differ by −10 − (−1) = −9, and the denominator of the softmax cancels in the ratio. An extra nine points of content score would bring the two to a tie. So ALiBi does not forbid distant tokens. It demands a better match from them.

Different slopes give the heads different ranges. The program below calculates it for 1,000 keys with equal content. With slope 1/2, 99 percent of the weight falls on the nearest ten keys. With slope 1/256, only 4 percent does, and the average distance is 235.

```python
import math
import numpy as np

def softmax(s):
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def shaw_attention(q, k, v, key_table, value_table):
    """Causal attention of one head with clipped relative vectors (Shaw et al.)."""
    n, d = q.shape
    K = (len(key_table) - 1) // 2
    index = np.clip(np.arange(n)[None] - np.arange(n)[:, None], -K, K) + K
    aK, aV = key_table[index], value_table[index]
    s = (q @ k.T + np.einsum("id,ijd->ij", q, aK)) / math.sqrt(d)
    w = softmax(np.where(np.tril(np.ones((n, n))) == 1, s, -np.inf))
    return w @ v + np.einsum("ij,ijd->id", w, aV)

def t5_bucket(back, buckets=32, farthest=128):
    """Bucket of a key that lies `back` tokens before the query (causal case)."""
    exact = buckets // 2
    if back < exact:
        return back
    share = math.log(back / exact) / math.log(farthest / exact)
    return min(exact + int(share * (buckets - exact)), buckets - 1)

def alibi_slopes(heads):
    return 2.0 ** (-8 * np.arange(1, heads + 1) / heads)

# Shaw: compare the array version with plain loops.
rng = np.random.default_rng(5)
n, d, K = 7, 4, 2
q, k, v = rng.normal(size=(3, n, d))
key_table, value_table = rng.normal(size=(2, 2 * K + 1, d))
fast = shaw_attention(q, k, v, key_table, value_table)
for i in range(n):
    s, values = [], []
    for j in range(i + 1):
        r = max(-K, min(K, j - i)) + K
        s.append(q[i] @ (k[j] + key_table[r]) / math.sqrt(d))
        values.append(v[j] + value_table[r])
    assert np.allclose(fast[i], softmax(np.array(s)) @ np.array(values))

starts = {}
for back in range(400):
    starts.setdefault(t5_bucket(back), back)
print("T5: first distance of each bucket", list(starts.values()))
print("T5: buckets of 5, 15, 16, 40, 100, 5000:",
      [t5_bucket(x) for x in (5, 15, 16, 40, 100, 5000)])
print("ALiBi slopes, 8 heads:", alibi_slopes(8).tolist())

# Equal content scores: how much weight falls on the nearest 10 of 1,000 keys?
back = np.arange(1000)
for m in alibi_slopes(8)[[0, 3, 7]]:
    w = softmax(-m * back)
    print(f"slope {m:.4f}: nearest ten {w[:10].sum():.3f}, average distance",
          round(float(w @ back), 1))
# Where does exp(-m r) become exactly zero in float32?
for m in (0.5, 2**-8):
    r = np.arange(60_000, dtype=np.float32)
    print(f"slope {m:.4f}: zero in float32 from distance",
          int(np.argmax(np.exp(-np.float32(m) * r) == 0)))
```

The same straight line continues beyond the training length, and this is the point of the method. In the paper, a model with 1.3 billion parameters trained on 1,024 tokens reached the same perplexity on 2,048 tokens as a sinusoidal model trained on 2,048, while training 11 percent faster. Note what this shows and what it does not. A perplexity that stays flat can be reached by a model that uses only the recent tokens well. Whether distant evidence is *used* is a separate question, and the penalty makes it harder, not easier.

There is also a numerical end. The exponential $e^{-m_hr}$ becomes exactly zero in float32 when the exponent falls below about −104. For the steepest slope this happens at distance 208, for the flattest of eight heads at distance 26,617, as the last lines of the output show for equal content scores. Beyond that a head is blind and works like a sliding window. A study of 2026 ([Schröder et al.](https://arxiv.org/abs/2608.03994)) found this in published ALiBi models. When the authors limited the penalty so that no weight becomes zero, benchmark results did not change. Penalties that grow with the logarithm of the distance, together with adapted slopes, clearly improved retrieval. That is a good example of a real numerical defect that was *not* the cause of the weakness one might have blamed on it.

| Method | What depends on the distance | Learned? | Beyond the trained length |
|---|---|---|---|
| Shaw et al. | a vector added to key and value | yes | all far distances share the clipped vector |
| T5 | a number added to the score | yes | all far distances share the last bucket |
| Transformer-XL | two of four score terms | matrix and vectors | sinusoids of new distances |
| ALiBi | a penalty proportional to the distance | no | the penalty keeps growing |
| RoPE, next section | an angle between query and key | no | angles that never occurred |

## Rotary position embeddings (RoPE)

RoPE (Su et al., 2021) is used by most current open language models. Its idea is unusual: it adds nothing. It *turns* the query and the key, each by an angle that is proportional to its position. Since a dot product depends on the angle between two vectors, only the difference of the two angles matters, and this is the distance. We first show that the idea is nearly forced on us by the requirement, and then calculate with it.

### Deriving the rotation from the requirement

We look for a way to change the query depending on its position $i$ and the key depending on its position $j$, so that the score depends on the positions only through the distance. Let us also ask that the change is linear, so it is a multiplication by a matrix, and that queries and keys use the same family of matrices: $A_iq$ for the query and $A_jk$ for the key. The score is

```math
(A_iq)^\top(A_jk)=q^\top(A_i^\top A_j)\,k.
```

For all $q$ and $k$, this may depend only on $j-i$. So there must be matrices $G_0,G_1,G_2,\ldots$ with $A_i^\top A_j=G_{j-i}$. We may also say that the first position changes nothing, $A_0=I$, the identity. (If $A_0$ were another invertible matrix, we could count it as part of $W_Q$ and $W_K$.) Two consequences follow.

First, set $i=0$. Then $G_j=A_0^\top A_j=A_j$. Next, set $i=j$. Then $A_i^\top A_i=G_0=A_0=I$. A matrix with this property is called **orthogonal**. It preserves lengths, since $\Vert A_iq\Vert^2=q^\top A_i^\top A_iq=\Vert q\Vert^2$. So the requirement already forbids a method that makes later tokens longer or shorter.

Second, put both results together: $A_i^\top A_j=A_{j-i}$. Multiply by $A_i$ from the left, and use that $A_iA_i^\top=I$ for a square orthogonal matrix. The result is $A_j=A_iA_{j-i}$. Adding positions means multiplying matrices. In particular $A_2=A_1A_1$ and $A_j=A_1^j$: everything is fixed by one matrix, the one for a single step.

In the plane, a length-preserving matrix is either a rotation or a reflection. A reflection applied twice gives the identity, so with it the positions 0, 2 and 4 would look the same. What remains is a **rotation** by some angle $\theta$ per step, and position $j$ rotates by $j\theta$. In more dimensions, a theorem of linear algebra says that after a suitable change of the coordinate axes, every orthogonal matrix acts as separate rotations in separate planes, and possibly leaves or flips some single axes. The change of axes can be absorbed in the learned matrices $W_Q$ and $W_K$. So among all linear maps that satisfy our requirement, RoPE is the general solution, up to the choice of the speeds and up to flips. What is free is only how fast each plane turns.

The two assumptions matter. Without linearity one can add a number to the score, as ALiBi does. And if queries and keys may be treated differently, there is one more freedom: multiply the query by $\zeta^i$ and the key by $\zeta^{-j}$, with a number $\zeta$ slightly below 1. The score then gets the factor $\zeta^{i-j}$, which again depends only on the distance and lets it decay. This is the idea of xPos (Sun et al., 2022), which combines such factors with the rotations of RoPE.

### Rotations as matrices

The matrix that turns a vector of the plane by the angle $\phi$ against the clock is

```math
R(\phi)=\begin{bmatrix}\cos\phi&-\sin\phi\\ \sin\phi&\cos\phi\end{bmatrix}.
```

Check it on the vector (1, 0): the result is the first column, $(\cos\phi,\sin\phi)$, the point of the unit circle at the angle $\phi$. We need two properties. The transpose turns back, $R(\phi)^\top=R(-\phi)$, because the cosine does not change when $\phi$ changes sign and the sine does. And two turns add up, $R(\phi)R(\psi)=R(\phi+\psi)$, which is the pair of addition formulas again.

Now turn the query by $i\theta$ and the key by $j\theta$. The score becomes

```math
\big(R(i\theta)q\big)^\top\big(R(j\theta)k\big)=q^\top R(-i\theta)R(j\theta)k=q^\top R\big((j-i)\theta\big)k,
```

which contains the positions only as $j-i$.

**Example.** Let $q=k=(1,0)$ and let the plane turn by 30 degrees per position, $\theta=\pi/6$. A query at position 5 is turned by 150 degrees and a key at position 3 by 90 degrees. The angle between them is 60 degrees, and the score is $\cos60°=0.5$. Shift both by 100 positions. Both vectors now point elsewhere, but the angle between them is still 60 degrees, and the score is still 0.5. The scores for all distances are:

| Distance | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 12 |
|---|---|---|---|---|---|---|---|---|
| Score | 1 | 0.866 | 0.5 | 0 | −0.5 | −0.866 | −1 | 1 |

With a quarter turn per position, $\theta=\pi/2$, the same can be done without a calculator. A query at position 1 becomes (0, 1), a key at position 0 stays (1, 0), and the score is 0. Move both by one: they become (−1, 0) and (0, 1), and the score is still 0. Move only the query from 1 to 2, and the score becomes −1. Moving both together preserves the distance. Moving just one changes it. In these calculations the unrotated query and key stay fixed. In a deep model they can themselves depend on the surrounding words.

### The same with complex numbers

Many papers and programs use complex numbers instead, because one symbol then replaces a matrix. A **complex number** $z=x+\mathrm{i}y$ is a point $(x,y)$ of the plane, together with a rule for multiplication: multiply out and use $\mathrm{i}^2=-1$. The number $e^{\mathrm{i}\phi}=\cos\phi+\mathrm{i}\sin\phi$ is the point of the unit circle at the angle $\phi$, and multiplying by it turns a point by $\phi$:

```math
(\cos\phi+\mathrm{i}\sin\phi)(x+\mathrm{i}y)=(x\cos\phi-y\sin\phi)+\mathrm{i}\,(x\sin\phi+y\cos\phi).
```

These are exactly the two rows of $R(\phi)$ applied to $(x,y)$. The **conjugate** $\bar z=x-\mathrm{i}y$ flips the sign of the second part. The real part of $q\bar k$ is the ordinary dot product: for $q=a+\mathrm{i}b$ and $k=u+\mathrm{i}v$, the product $(a+\mathrm{i}b)(u-\mathrm{i}v)$ has the real part $au+bv$.

With these two facts the derivation is one line. The conjugate of $ke^{\mathrm{i}j\theta}$ is $\bar ke^{-\mathrm{i}j\theta}$, so the score is

```math
\mathrm{Re}\big(q\,e^{\mathrm{i}i\theta}\cdot\bar k\,e^{-\mathrm{i}j\theta}\big)=\mathrm{Re}\big(q\bar k\,e^{\mathrm{i}(i-j)\theta}\big).
```

(The upright $\mathrm{i}$ is the imaginary unit, the slanted $i$ is the position.)

### Many planes, many speeds

One plane is not enough. With 30 degrees per position, the distances 0, 12, 24 and so on give the same score, as the table shows. A head of width $d$ therefore uses $d/2$ planes with different speeds,

```math
\theta_c=b^{-2c/d},\qquad c=0,\ldots,d/2-1,
```

where $b$ is the **base**, 10,000 in the original work. The first plane always turns by one radian per position, and each further plane is slower by the same factor. The score is the sum over the planes,

```math
\text{score}=\sum_{c=0}^{d/2-1}\mathrm{Re}\big(q_c\bar k_c\,e^{\mathrm{i}(i-j)\theta_c}\big),
```

with $q_c$ and $k_c$ for the complex numbers of plane $c$.

Our **small head** has $d=8$ and $b=10{,}000$. The exponents are 0, −1/4, −2/4 and −3/4, so the speeds are 1, 0.1, 0.01 and 0.001 radians per position. The wavelengths, $\lambda_c=2\pi/\theta_c$, are 6.28, 62.8, 628 and 6,283 positions. Take $q=k$ with the same length in every plane and total length 1. Then the score at distance $r$ is the average of the four cosines $\cos(r\theta_c)$:

| Distance | Plane 0 | Plane 1 | Plane 2 | Plane 3 | Score |
|---|---|---|---|---|---|
| 0 | 1 | 1 | 1 | 1 | 1 |
| 1 | 0.540 | 0.995 | 1.000 | 1.000 | 0.884 |
| 10 | −0.839 | 0.540 | 0.995 | 1.000 | 0.424 |
| 100 | 0.862 | −0.839 | 0.540 | 0.995 | 0.390 |
| 1,000 | 0.562 | 0.862 | −0.839 | 0.540 | 0.281 |
| 3,142 | 0.918 | 0.999 | 1.000 | −1.000 | 0.479 |

Read the columns. Plane 0 notices a difference of a single position. Plane 3 changes only over thousands of positions. This is the clock with several hands again. The table also shows that the score does not fall steadily: at distance 3,142 it is larger than at distance 100.

### Three programs for one operation

The next program implements the rotation in three ways that occur in real code: with neighbouring coordinates as planes, with complex numbers, and with the “rotate half” layout, in which coordinate $c$ forms a plane with coordinate $c+d/2$. As an independent check, the first two are compared with rotation matrices written out in full.

```python
import torch

def rope_speeds(d, base=10_000.0):
    return base ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)

def rope_pairs(x, positions, speeds):
    """Neighbouring coordinates (0,1), (2,3), ... form the planes."""
    angle = positions[:, None] * speeds
    a, b = x[..., 0::2], x[..., 1::2]
    first = a * angle.cos() - b * angle.sin()
    second = a * angle.sin() + b * angle.cos()
    return torch.stack([first, second], dim=-1).flatten(-2)

def rope_complex(x, positions, speeds):
    """The same, with one complex number per plane."""
    z = torch.view_as_complex(x.unflatten(-1, (-1, 2)).contiguous())
    turn = torch.polar(torch.ones(()).double(), positions[:, None] * speeds)
    return torch.view_as_real(z * turn).flatten(-2)

def rope_halves(x, positions, speeds):
    """Coordinate c is paired with coordinate c + d/2 (rotate_half layout)."""
    angle = positions[:, None] * speeds
    angle = torch.cat([angle, angle], dim=-1)
    a, b = x.chunk(2, dim=-1)
    return x * angle.cos() + torch.cat([-b, a], dim=-1) * angle.sin()

torch.manual_seed(4)
d, n = 8, 6
speeds, places = rope_speeds(d), torch.arange(n).double()
q, k = torch.randn(2, n, d, dtype=torch.float64)

# 1. Matrices written out in full, as an independent check.
def full_matrix(p):
    blocks = [torch.tensor([[torch.cos(p * w), -torch.sin(p * w)],
                            [torch.sin(p * w), torch.cos(p * w)]]) for w in speeds]
    return torch.block_diag(*blocks).double()

slow = torch.stack([full_matrix(p) @ x for p, x in zip(places, q)])
assert torch.allclose(rope_pairs(q, places, speeds), slow)
assert torch.allclose(rope_complex(q, places, speeds), slow)

# 2. Only the distance matters, also far away.
def scores(shift, rope=rope_pairs):
    return rope(q, places + shift, speeds) @ rope(k, places + shift, speeds).T

print("change of the scores after a shift by 100,000:",
      f"{(scores(0) - scores(100_000)).abs().max():.1e}")

# 3. The two layouts agree only after reordering the coordinates.
order = torch.cat([torch.arange(0, d, 2), torch.arange(1, d, 2)])
halves = rope_halves(q[:, order], places, speeds) @ (
    rope_halves(k[:, order], places, speeds).T)
wrong = scores(0, rope_halves)
print("halves after reordering:", f"{(halves - scores(0)).abs().max():.1e}")
print("halves without reordering:", f"{(wrong - scores(0)).abs().max():.2f}")

# 4. A long way apart: the score of a random unit vector with itself.
for d in (32, 128, 512):
    u = torch.randn(4000, d, dtype=torch.float64)
    u = u / u.norm(dim=-1, keepdim=True)
    far = torch.randint(10**8, 10**9, (4000,)).double()
    r = (u * rope_pairs(u, far, rope_speeds(d))).sum(-1)
    print(f"width {d}: mean {r.mean():.3f}, spread {r.std():.3f},",
          f"sqrt(2/(d+2)) = {(2 / (d + 2)) ** 0.5:.3f}")
```

What to look at: after shifting all positions by 100,000 the scores change by about $4\cdot10^{-12}$, which is rounding in float64. The two layouts agree once the coordinates are put into the matching order, and disagree by up to 9.9 when this is forgotten. We discuss both facts, and the last three lines of the output, in the next sections.

### What RoPE does not touch

RoPE has no learned parameters. It is applied in every attention layer, after the projections to queries and keys and before the dot product. The positions are therefore not mixed into the token vectors that travel through the network, in contrast to absolute embeddings, which are added once at the input.

The values are not turned. Position then decides *which* tokens are read, but not *what* they contribute. If the values were turned by their own positions, a query would receive a rotated copy of the content whose angle depends on the absolute position of the source, and the same phrase at another place would give another output. (One can turn the values back by the query's position, so that only the distance remains. Some variants do this. Their symmetries and their caches must then be derived again.)

A rotation preserves lengths, so RoPE does not make queries or keys larger, and the usual scaling by $\sqrt d$ stays right. RoPE also works well with a key-value cache (Chapter 18). Each key is turned once, by its own position, and stored. No stored key must change when a new token arrives, because the new query brings its own angle.

## RoPE: what is proved and what remains empirical

### Composition proves translation invariance of the score

Let $R_p$ be the large matrix with the rotations by $p\theta_0,p\theta_1,\ldots$ along its diagonal. The identity behind everything is

```math
R_i^\top R_j=R_{j-i}.
```

It holds in every plane separately, because turning back by $i\theta_c$ and forward by $j\theta_c$ is a turn by $(j-i)\theta_c$. If every position grows by the same constant $a$, then $(j+a)-(i+a)=j-i$, and the score of two given vectors is unchanged. This also holds when the two contents differ.

It is a statement about a pair of vectors. It does not say that a token keeps its contextual representation when it is moved to another text. A whole layer inherits the invariance only if the mask moves along with the tokens, and if nothing else in the layer uses the absolute position. A window that is cut at a fixed place, or an additional table of absolute positions, breaks it.

### A periodic counterexample to universal distance decay

One often reads that RoPE makes attention decay with distance. Take one plane and $q=k=(1,0)$. The score at distance $r$ is $\cos(r\theta)$. It falls for half a turn, becomes negative, and returns to 1. So neither the score nor its absolute value must decrease with the distance. What is always true is the general bound $|q^\top R_rk|\le\Vert q\Vert\thinspace\Vert k\Vert$, and it does not depend on $r$ at all.

![A single RoPE plane preserves vector norm but produces a periodic score, not universal monotonic decay.](../diagrams/llm-rope-distance.svg)

What happens with many planes? The original paper derived an upper bound that shrinks with the distance and spoke of long-term decay. Let us look at a typical score instead. Take a random unit vector $q$ and $k=q$. Plane $c$ holds the share $w_c$ of the squared length, and the shares sum to 1. The score is $\sum_cw_c\cos(r\theta_c)$. At very large distances the angles of the planes are unrelated, and each cosine behaves like that of a random angle: its mean is 0, and the mean of its square is 1/2. So the score has the mean 0, and its variance is half the mean of $\sum_cw_c^2$. For equal shares $w_c=2/d$ this sum is $(d/2)(2/d)^2=2/d$, so the variance is $1/d$ and the typical size is $1/\sqrt d$. For the random shares of a random direction, the mean of the sum is $4/(d+2)$, and the typical size is $\sqrt{2/(d+2)}$.

The last lines of the program confirm it: the spread is 0.242, 0.125 and 0.064 for the widths 32, 128 and 512, and the formula gives 0.243, 0.124 and 0.062. So the score of a vector with itself drops from 1 to small random values and *stays* there. It does not converge to zero. A paper of December 2026 ([Zilberman and Rosset](https://arxiv.org/abs/2612.34444)) proves the size $1/\sqrt d$, up to constants, in general, and shows that the bound of the original paper does not describe the behaviour at large distances. On a whiteboard, the one-plane example is the quickest way to check an overstrong claim.

The same example explains a limit called **aliasing**. One plane cannot distinguish two distances that differ by a full wavelength. Several speeds greatly increase the range over which the *combination* of angles is unique. But the number of digits is finite and the learned weights may ignore some planes, so the nominal list of speeds is not a complete description of what a trained model can resolve.

### Which frequencies carry what

If not by decay, how do trained models use the rotations? Barbero et al. (2024) looked inside Gemma 7B, and their answer has two parts.

The *fast* planes build heads that look at a fixed place. Let the query of a head be its key vector turned by one step, so that $q=R_{-1}k$ for the general direction $k$. The score with a key at distance $r$ is then $k^\top R_{1-r}k$, and it is largest at $r=1$. This is a head that reads the previous token, whatever this token is. The fast planes make the peak sharp: in a plane with one radian per position, the score of the neighbour at $r=2$ is already smaller by the factor $\cos1=0.54$, while in a plane with 0.001 radians it is practically the same. Such heads are a building block of copying, as we will see in the experiment.

The *slow* planes carry content. They held most of the norm of the queries and keys in that model. A plane that turns by 0.0001 radians per position turns by less than half a degree over 80 positions and by 46 degrees over 8,000. Over short distances it works like a coordinate without any position, and this is useful for “find the token that means the same, wherever it is”. But such a channel is only *nearly* free of position. The authors prove that over a long enough context even a slow rotation spoils it.

This suggests to stop the slowest planes completely. The authors call it **p-RoPE**, where $p$ is the share of planes that still turn. In models with 2 billion parameters, trained from scratch at a context of 8,000 tokens, keeping the fastest three quarters gave a validation perplexity of 4.441 on their Wikipedia data, against 4.463 for full RoPE, 4.449 for a base of 500,000, 4.530 for only one quarter, and 4.859 without any positions. These differences are small except for the last. The idea has reached released models: the [configuration of Gemma 4](https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json) turns only a quarter of the coordinates in its global layers, with this rule.

**Partial rotary embeddings** are also used for practical reasons. GPT-NeoX rotates a quarter of each head. Multi-head latent attention rotates only a small separate part of each query and key, because its compressed cache could not be reused otherwise (Chapter 18). Qwen3-Next rotates 64 of the 256 coordinates of its attention heads. A study of 2026 ([Khan et al.](https://arxiv.org/abs/2603.11611)) found that rotating about 10 percent of the coordinates gave the same convergence as full RoPE in its experiments.

### The layout is part of the checkpoint contract

Programs disagree about which two coordinates form a plane. In the *interleaved* layout these are neighbours, (0, 1), (2, 3) and so on. In the *split-half* layout, coordinate $c$ forms a plane with coordinate $c+d/2$. The Llama code in the `transformers` library and GPT-NeoX use the second one, with a function named `rotate_half`.

Both are equally good for training. But a trained checkpoint contains $W_Q$ and $W_K$ that were learned for one of them. Loading it into code with the other layout turns the wrong coordinates together. The shapes still fit, no error appears, and the model produces bad text. This is a frequent bug when models are ported.

The repair follows from one picture. Let $P$ be the permutation that brings the coordinates from the first order into the second. A head in the new code gives the same scores if it receives $Pq$ and $Pk$ in place of $q$ and $k$. So the rows of the projection matrices must be reordered by $P$ within each head, once, during conversion. With $x$ as a column, $q=W_Qx$ and $W_Q$ becomes $PW_Q$. In a program that stores vectors as rows, $q=xW$, the *columns* must be reordered instead. Derive the direction from the vector that you want, and do not copy an index expression from another framework.

A good conversion test compares scores before and after at several positions, with different queries and keys. Testing only position zero misses the bug completely, since there every rotation is the identity.

## No positional encoding

### A mask that counts

What happens if a decoder gets no position method at all? This is called **NoPE**. We saw that the causal mask gives different prefixes to different places. Can a layer turn this into a number?

It can, if the text starts with a special token that the model can recognize, the beginning-of-sequence token. Let one value coordinate be 1 for this token and 0 for all others. Let a head give the same score to all visible keys. The token at the place $t$, counted from 1, sees $t$ tokens, so each gets the weight $1/t$, and the output in this coordinate is $1/t$. At the places 1, 2, 3, 4 the head writes 1, 0.5, 0.333, 0.25 into the network. This is a code for the absolute position, and later layers can calculate with it.

The recognizable token is needed. If all values are equal, uniform attention returns the same average at every place, no matter how many keys are visible. Seeing more keys is not enough by itself.

### How a model without positional encoding recovers position

Kazemnejad et al. (2023) proved constructions of this kind: a NoPE decoder can represent absolute and relative position encodings. In their experiments with small decoders on reasoning and arithmetic tasks, NoPE generalized to longer inputs better than learned absolute positions, T5's bias, ALiBi and RoPE. Haviv et al. (2022) had already found that language models without positions are competitive, and that one can read the approximate position out of their hidden states.

The construction also shows the weakness. The codes of neighbouring places differ by $1/t-1/(t+1)$, which is about $1/t^2$. Relative to the value $1/t$ this is a difference of only $1/t$. A number format with few bits soon cannot store it. The laboratory below finds the first $t$ for which $1/t$ and $1/(t+1)$ become the same number: 190 in bf16 and 1,464 in float16. In float32 it does not happen in the tested range of 4,096. So a NoPE layer can tell early places apart sharply and late places only coarsely.

There is a second weakness, in training. A NoPE model must discover all this by itself. In our experiment below, with the same number of training steps, the model without positions hardly learned the task, while the one with RoPE solved it. This does not contradict the results above, which come from other tasks and longer training. It agrees with the observation of [Gelberg et al.](https://arxiv.org/abs/2512.12167) (2025) that explicit positions make pretraining converge much more easily.

### Positions in some layers only

These two findings, that positions help training and local order but limit the length, have led to mixed designs. One kind drops positions in some layers. In the published configurations of Llama 4 Scout and SmolLM3, every fourth layer works without rotation and the others use RoPE. Another kind combines global NoPE layers with layers that carry order in another way: sliding windows with RoPE, or recurrent layers such as those of Chapter 19. Kimi Linear (2025) applies no positions in all its full-attention layers and leaves the order to its linear-attention layers.

Why does this work? A local layer mixes each token with its recent past. After it, the vectors of two tokens that are close to each other contain much common content, and the similarity falls with the distance. A later NoPE layer that compares contents therefore prefers near tokens without any position formula. [Dawes et al.](https://arxiv.org/abs/2609.38109) (2026) develop this explanation. Unlike the $1/t$ code, such a recency signal does not fade with the length of the text.

A third route removes positions after training. DroPE (Gelberg et al., 2025) trains with RoPE, then takes the rotations out and continues training for a short time at the original length. The authors report that the models then work on longer texts without any long training. Gordian (2026) removes RoPE while a Transformer is converted into a hybrid with recurrent layers, and reports that the timing matters: early and at random steps it costs little, late in the process it costs 7.3 points.

These designs have a price. [Enouen and Galhotra](https://arxiv.org/abs/2609.38530) (2026) compared 22 open models. Models with full RoPE find items in the context mainly by position, the mixed ones more by meaning. The mixed models are better when several targets must be found and worse when similar keys compete. So “better at long context” depends on the test.

## Extending the context window

A model trained with length $L$ is often needed at a length $sL$. Training from scratch at the long length is expensive, because the work of attention grows with the square of the length, and long documents are scarce. The methods of this section change the positions in a trained RoPE model, so that the long text looks more like what it knows. Usually a short training on long texts follows.

### What changes beyond the trained length

First, what is new for the model? In a training text of length $L$, two tokens are at most $L-1$ places apart. Pair $c$ of a RoPE head therefore sees angles between query and key up to $(L-1)\theta_c$ and never more. For large $L$ we simply say $L\theta_c$, and call

```math
r_c=\frac{L\theta_c}{2\pi}=\frac{L}{\lambda_c}
```

the number of **turns** of the pair in training. If $r_c$ is above 1, the pair has been around the whole circle, and a longer text brings no new region of the circle. If $r_c$ is below 1, training has covered only an arc. A longer text leads out of this arc, to angles where nothing in training told the model what to do. The learned weights may then give a high score to a far token for no good reason.

For the small head with $L=1{,}000$ the turns are 159, 15.9, 1.59 and 0.159. Only the last pair is on an arc, of about 57 degrees. At four times the length it reaches 229 degrees.

For a real head with $d=128$, $b=10{,}000$ and $L=4{,}096$, the slowest pair has the wavelength $2\pi\cdot10{,}000^{126/128}\approx54{,}410$ positions. Training covers 0.075 of a turn. A distance of 16,000 covers 0.294 of a turn, far outside. In total 18 of the 64 pairs have made less than one turn.

A caution is in order. “The pair has been around the circle” does not mean that everything is known. The angles in training are separate points, and longer texts also bring new *combinations* of angles across the pairs. So this calculation describes a change of the inputs. What the change does to the model must be measured.

### Position interpolation

The first remedy is to squeeze the long text into the old range. **Position interpolation** (Chen et al., 2023) divides every position by $s$. With $s=4$, the positions 0, 1, 2, 3, 4 become 0, 0.25, 0.5, 0.75, 1. RoPE has no problem with fractions, because an angle can be any number. Since the angle is position times speed, dividing the position is the same as dividing all speeds:

```math
\theta'_c=\theta_c/s\quad\text{for every pair }c.
```

A distance of $sL$ now gives the angle that $L$ gave before, so no pair leaves its trained arc. The price is paid nearby. The angle between neighbours is also divided by $s$. The fastest pair of the small head turned by 57 degrees per position in training and now turns by 14 degrees. A head that was trained to find the previous token at 57 degrees now finds there the token four places back.

*A detail about the end points.* With positions from 0, the last one of the long text goes to $(sL-1)/s=L-1/s$. This is slightly above $L-1$, the last trained position. If both ends should match exactly, divide by $(sL-1)/(L-1)$ instead. The difference has no practical importance, but such off-by-one questions are asked. And even when all positions lie in the old range, each query still sees $s$ times as many keys, which no change of positions can undo.

Chen et al. extended Llama models from 2,048 to 32,768 tokens with at most 1,000 steps of fine-tuning. They also report what happens without any change of positions: the perplexity rises above 1,000, comparable to an untrained model.

### NTK-aware and frequency-dependent scaling

The fast pairs do not need interpolation, because they have been around the circle many times. Only the slow ones do. One way to treat them differently is to change the base from $b$ to a larger $b'$. The first pair has the speed $b^0=1$ for every base, so it stays as it is. All others become slower, the later ones more so. We can choose $b'$ so that the last pair is slowed by exactly $s$. The last pair has $c=d/2-1$, so its speed is $b^{-(d-2)/d}$. We want

```math
b'^{-(d-2)/d}=\frac{1}{s}\,b^{-(d-2)/d}.
```

Raise both sides to the power $-d/(d-2)$. The left side becomes $b'$, and on the right $1/s$ becomes $s^{d/(d-2)}$:

```math
b'=b\cdot s^{d/(d-2)}.
```

For the small head and $s=4$ this is 10,000·4^(8/6) = 63,496. The speed of pair $c$ is divided by $`(b'/b)^{2c/d}=s^{2c/(d-2)}=4^{c/3}`$, which is 1, 1.59, 2.52 and 4 for the four pairs.

The method was published by users in a web forum and is called **NTK-aware** scaling, after the neural tangent kernel, a theory that explains why networks learn slowly varying functions more easily than fast ones. This is a motivation, and nothing about a finite trained language model has been proved here. The method often works to some degree without any fine-tuning. Its weak point is visible in the numbers. The third pair is divided by only 2.52, although it made just 1.59 turns in training. In the head with 64 pairs, 17 of the 18 slow pairs still run past their arcs at $s=8$.

### YaRN

YaRN (Peng et al., 2023) asks each pair how many turns it has made. Pairs with fewer than $\alpha$ turns are divided by $s$. Pairs with more than $\beta$ turns are left alone. In between, the two are mixed. With the ramp

```math
\gamma(r)=\begin{cases}0,&r< \alpha,\\ \dfrac{r-\alpha}{\beta-\alpha},&\alpha\le r\le\beta,\\ 1,&r>\beta,\end{cases}
```

the new speed is

```math
\theta'_c=\big(1-\gamma(r_c)\big)\frac{\theta_c}{s}+\gamma(r_c)\thinspace\theta_c.
```

The authors found $\alpha=1$ and $\beta=32$ good for the Llama models, and they say that the values should be tuned case by case. This first half of the method has its own name, **NTK-by-parts**. The second half is a temperature, which we derive in the next section.

For the small head, the pair with 15.9 turns has $\gamma=(15.9-1)/31=0.481$. Its speed is multiplied by 0.519/4 + 0.481 = 0.611. The pair with 1.59 turns has $\gamma=0.019$ and the factor 0.264. The whole comparison is:

| Rule, $s=4$ | Pair 0, 159 turns | Pair 1, 15.9 turns | Pair 2, 1.59 turns | Pair 3, 0.159 turns |
|---|---|---|---|---|
| Position interpolation | 0.250 | 0.250 | 0.250 | 0.250 |
| NTK-aware | 1.000 | 0.630 | 0.397 | 0.250 |
| YaRN, formula of the paper | 1.000 | 0.611 | 0.264 | 0.250 |
| YaRN, released program | 1.000 | 0.750 | 0.500 | 0.250 |
| Llama 3.1 | 1.000 | 1.000 | 0.398 | 0.250 |

Each number is the new speed divided by the old one. The table contains a surprise: the program that the YaRN authors released does not calculate the formula of their paper. Its ramp is linear in the *number of the pair*, from the pair where 32 turns are reached to the pair where one turn is reached, both rounded to whole numbers. Since the turns fall geometrically with the pair number, this is a ramp in the logarithm of the turns, and pairs in the middle keep more of their speed. The `transformers` library follows the program. Both versions satisfy the idea, but they are different functions. If you port a model, take the version that it was trained with.

The last row is the rule in the configuration of Llama 3.1, which has the same shape with thresholds of 1 and 4 turns and no temperature.

```python
import math
import numpy as np

def rope_speeds(d, base):
    return base ** (-2 * np.arange(d // 2) / d)

def rescaled(rule, s, d, base, L, low=1.0, high=32.0):
    """New speeds for a context s times as long as the training length L."""
    theta = rope_speeds(d, base)
    turns = L * theta / (2 * math.pi)
    if rule == "PI":
        return theta / s
    if rule == "NTK-aware":
        return rope_speeds(d, base * s ** (d / (d - 2)))
    if rule == "by parts":
        # The rule in the text of the YaRN paper: a ramp in the number of turns.
        keep = np.clip((turns - low) / (high - low), 0, 1)
    if rule == "by parts, released code":
        # The authors' program: a ramp in the pair index, between whole numbers.
        index = lambda t: d * math.log(L / (2 * math.pi * t)) / (2 * math.log(base))
        first, last = max(math.floor(index(high)), 0), min(math.ceil(index(low)), d - 1)
        keep = 1 - np.clip((np.arange(d // 2) - first) / (last - first), 0, 1)
    if rule == "Llama 3.1":
        # The same ramp in the number of turns, with thresholds 1 and 4.
        keep = np.clip((turns - 1) / 3, 0, 1)
    return theta * ((1 - keep) / s + keep)

RULES = ["PI", "NTK-aware", "by parts", "by parts, released code", "Llama 3.1"]
print("small head: width 8, base 10,000, L = 1,000, s = 4")
theta = rope_speeds(8, 10_000)
print("turns in training:", (1000 * theta / (2 * math.pi)).round(3).tolist())
for rule in RULES:
    share = rescaled(rule, 4, 8, 10_000, 1000) / theta
    print(f"  {rule:24s} new speed / old speed", *(f"{x:.3f}" for x in share))

print("head of width 128, base 10,000, L = 4,096, s = 8: pairs 8, 24, 40, 46, 63")
theta = rope_speeds(128, 10_000)
for rule in RULES:
    share = rescaled(rule, 8, 128, 10_000, 4096) / theta
    print(f"  {rule:24s} new speed / old speed",
          *(f"{share[c]:.3f}" for c in (8, 24, 40, 46, 63)))

print("factor for the logits:   YaRN   log rule")
for L, s in [(2048, 2), (2048, 8), (2048, 32), (4096, 8), (4096, 32)]:
    yarn, rule = (0.1 * math.log(s) + 1) ** 2, math.log(s * L) / math.log(L)
    print(f"  L = {L}, s = {s:2d}:        {yarn:.3f}  {rule:.3f}")
```

We compared the functions of this program with those in the source file of `transformers` on four settings, and they agree.

### The temperature of YaRN

A longer text brings more keys into the same softmax. If the scores stay as they are, each key gets less weight, and the head becomes less focused. YaRN corrects this by multiplying the scores by a factor $1/t$ above 1, where $t$ is a temperature. The factor is

```math
\frac1t=(0.1\ln s+1)^2.
```

In a program, the cosines and sines of RoPE are multiplied by $0.1\ln s+1$. Then the query and the key each become longer by this factor, and their product by its square. No attention kernel has to change.

Where does the 0.1 come from? It is a *fit*. The authors tried different factors on Llama models of several sizes, took the one with the lowest perplexity for each $s$, and put a curve through the results. But the form can be understood from a small derivation. Suppose a useful key has a score that is $\Delta$ above the $n$ others, which all have the score 0. Its weight is

```math
a=\frac{e^\Delta}{e^\Delta+n}.
```

Divide the numerator and denominator by $n$: the weight depends only on $e^\Delta/n$, or on $\Delta-\ln n$. When the text grows from $L$ to $sL$ tokens, $\ln n$ grows by $\ln s$. To keep the weight, the gap must grow by $\ln s$. If we may only multiply all scores by a common factor $g$, we need $g\Delta-\ln(sL)=\Delta-\ln L$, so

```math
g=1+\frac{\ln s}{\Delta}.
```

The factor grows with $\ln s$, and more slowly for heads with a large gap. For a key that gets half the weight at the training length, $\Delta=\ln L$, and the factor becomes $1+\ln s/\ln L=\ln(sL)/\ln L$. Now expand YaRN's factor for moderate $s$: $(1+0.1\ln s)^2\approx1+0.2\ln s$. It has the same form, with $\Delta=5$. So the fit corresponds to heads whose best key beats the others by about five points, which would be half the weight against $e^5\approx150$ equal rivals. This reading is ours. The scaling argument explains the logarithm. The number 0.1 remains an empirical value for the models on which it was fitted.

| Trained length and factor $s$ | YaRN | $\ln(sL)/\ln L$ |
|---|---|---|
| 2,048 and 2 | 1.143 | 1.091 |
| 2,048 and 8 | 1.459 | 1.273 |
| 4,096 and 8 | 1.459 | 1.250 |
| 4,096 and 32 | 1.813 | 1.417 |

The two agree in direction and rough size, not in detail. The right column is not only theory. The `transformers` library uses exactly this factor, as the square of $\sqrt{1+\ln s/\ln L}$, for models of the LongRoPE type, such as Phi-3.5 with $L=4{,}096$ and $s=32$.

Implementations differ here too. In the DeepSeek models the setting `mscale_all_dim` moves the factor from the rotations to the whole score, because there only a part of each vector is rotated and the other part must be sharpened too.

### Scaling logits with $\log n$

The argument suggests a cleaner rule: let the factor depend on the actual number of keys, for every query. **Scalable softmax** (SSMax; Nakanishi, 2025) multiplies all scores by $\sigma\ln n$, where $n$ is the number of visible keys and $\sigma>0$ is learned for each head. When does this keep the attention focused?

Let the useful key have the score $M+\Delta$, and let each of the $n-1$ others have a score of at most $M$. For an ordinary softmax let us also assume that no score is below some $m$. Then every other key contributes at least $e^m$ to the denominator, and the weight of the useful key is at most

```math
\frac{e^{\Delta}}{e^{\Delta}+(n-1)e^{m-M}}.
```

This tends to zero when $n$ grows, whatever the gap: bounded scores always lose against enough rivals.

With the factor, $e^{\sigma\ln n\cdot z}=n^{\sigma z}$, so the exponentials become powers of $n$. Divide the numerator and denominator by $n^{\sigma(M+\Delta)}$, the term of the useful key. Each other key then contributes at most $n^{\sigma M}/n^{\sigma(M+\Delta)}=n^{-\sigma\Delta}$. There are $n-1$ of them, so

```math
\text{weight}\ \ge\ \frac{1}{1+(n-1)\,n^{-\sigma\Delta}}.
```

The term $(n-1)n^{-\sigma\Delta}$ is about $n^{1-\sigma\Delta}$. If $\sigma\Delta>1$ it tends to zero, and the weight tends to 1. If all rivals really have the score $M$, the bound is exact, and the three cases are clear: the weight tends to 1 for $\sigma\Delta>1$, to 1/2 for $\sigma\Delta=1$, and to 0 for $\sigma\Delta<1$.

One number for the gap is a worst case. Suppose just one rival has the score $M$, and the other $n-2$ lie lower, at $M-g$. The denominator is then $1+n^{-\sigma\Delta}+(n-2)n^{-\sigma(\Delta+g)}$. The second term vanishes for every positive $\sigma\Delta$. The third vanishes if $\sigma(\Delta+g)>1$. So the useful key can win although $\sigma\Delta<1$. The distribution of all scores decides, not only the best rival.

The laboratory below shows this with 1,000 to 1,000,000 keys. Nakanishi reports lower training loss, better results on long texts and better retrieval for models with this change. Note also what the calculation assumes: a fixed range of scores. If rival scores are random and unbounded, for example Gaussian, the largest of them grows with $n$ too, and the calculation must be repeated for the new distribution. We do this in the section on distractors.

### Dynamic scaling

A fixed factor $s=32$ also changes texts that are short and would have worked without any change. **Dynamic scaling** calculates the factor from the current length $S$: no change up to $L$, and $s=S/L$ beyond, usually with the NTK-aware base. Short inputs then run with the original speeds.

This has a catch in generation with a cache. The stored keys were turned with the speeds that were valid when they were written. When the text grows and the speeds change, a new query is turned with new speeds, and the angle between it and an old key no longer corresponds to any distance. In our test program in the section on caches, this mistake changes the output of a head by 0.12, where rounding errors are of size $10^{-16}$. The choices are to fix the factor before the prompt is processed, to store unrotated keys and turn them at each use, or to rebuild the cache when the factor changes.

### LongRoPE and searched factors

The rules above are designed by hand. LongRoPE (Ding et al., 2024) searches one factor for each pair by an evolutionary algorithm: it keeps a set of candidate factor lists, tests the perplexity of the model with each, and forms new candidates from the best. It also leaves a number of initial positions without interpolation, since the first tokens receive a lot of attention. The authors extended a model to 256,000 tokens with fine-tuning and then to 2,048,000 by a second search, and they kept separate factors for short inputs. The configuration of Phi-3.5 shows such lists: 48 factors for long texts, from 1.08 for the fastest pair to 64.8 for the slowest, and another 48 for texts up to 4,096 tokens, from 1.0 to 2.84.

LongRoPE2 (Shang et al., 2025) argues that the slow pairs are poorly trained even inside the original length, because they never complete a turn. It guides the search by the perplexity on the tokens of a needle, and trains on a mixture: short texts with the original speeds and long texts with the new ones. The authors report an effective context of 128,000 tokens for Llama 3 8B while keeping over 98.5 percent of the performance on short texts, with 10 billion training tokens.

Work of 2026 continues in two directions. Jet-Long combines a near window with the original rotation and a far window whose factor follows the current length. Others avoid new angles altogether: HP-RoPE lets the angles repeat after the length of a sliding window, and RiRoPE gives the tokens that a sparse-attention query has selected consecutive new positions, so that no distance exceeds the number of selected tokens.

### What released models use

The following values were read from published configuration files on 25 December 2026.

| Model | Base | Rule for long texts |
|---|---|---|
| Llama 3.1 8B | 500,000 | by parts, thresholds 1 and 4 turns of 8,192 tokens, $s=8$ |
| Qwen3 8B | 1,000,000 | none in the file (40,960 positions) |
| DeepSeek-V3 and V3.2 | 10,000 | YaRN from 4,096, $s=40$, thresholds 1 and 32 |
| Kimi K2 | 50,000 | YaRN from 4,096, $s=32$, both thresholds 1 |
| gpt-oss 120b | 150,000 | YaRN from 4,096, $s=32$, thresholds 1 and 32, no rounding of the ramp |
| Gemma 3 27B | 10,000 local, 1,000,000 global | interpolation of the global layers, $s=8$ |
| Gemma 4 31B | 10,000 local, 1,000,000 global | global layers turn a quarter of the coordinates |
| Phi-3.5 mini | 10,000 | LongRoPE lists from 4,096, $s=32$ |

With both thresholds equal to 1, as in Kimi K2, the ramp becomes a step: pairs with less than one turn are interpolated, all others are not touched.

### Wavelengths and the trained arc, counted for every pair

We can now compare the rules for a full-size head: $d=128$, base 10,000, 4,096 training tokens, $s=8$. Ask two questions of each rule. How many of the 18 slow pairs reach angles outside their trained arc? And how much of its original step does the fastest pair keep, which is what separates neighbours?

| Rule | Slow pairs that leave the arc | Step of the fastest pair | Speed of the slowest pair |
|---|---|---|---|
| No change | 18 of 18 | 1.000 | 1.000 |
| Position interpolation | 0 of 18 | 0.125 | 0.125 |
| NTK-aware | 17 of 18 | 1.000 | 0.125 |
| YaRN, thresholds 1 and 32 | 0 of 18 | 1.000 | 0.125 |

Interpolation is safe far away and blurred nearby. The new base is sharp nearby and unsafe far away. YaRN gets both columns right, and this is the precise sense in which it combines the virtues of the other two. The counting describes the inputs only. It does not divide the pairs into those that generalize and those that do not.

The next program produces this table and several numbers that other sections use: the lower bounds of the next section, the behaviour of the $\log n$ factor, the precision of the $1/t$ code, and cache sizes for local and global layers. It is an older program of this chapter. In it, `k` is the number of the pair and `s` in part C is our $\sigma$.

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

Part C shows the scaled softmax with one key that has a gap of 0.5 over the best of the others, whose scores lie evenly between −1 and 1. Without a factor its weight falls from 0.0039 at 1,000 keys to practically nothing. With $\sigma=1$ we have $\sigma\Delta=0.5<1$, and the weight still falls, from 0.31 to 0.03. With $\sigma=3$, $\sigma\Delta=1.5>1$, and it rises towards 1. This is what the bound predicts.

## How large must the RoPE base be?

Models trained for long texts use large bases, such as 500,000 or 1,000,000. One reason is clear from the last section: a larger base slows the pairs, and more of them stay on their arcs. Men et al. (2024) gave a second reason, which leads to a lower bound for the base.

They ask when a head can still prefer a *similar* key over a *random* one. Let the coordinates of the query $q$ be independent, with mean $\mu$ and variance $\tau^2$. The similar key is $q$ plus some small noise with mean zero. The random key $k$ has independent coordinates with the same mean and variance. Compare the expected scores in one plane, when the key is turned by the angle $\phi$ against the query.

For the similar key, the noise averages out. The products $q_1q_2$ appear twice with opposite signs and cancel, and what remains is $\cos\phi$ times the expected squared length, $2(\tau^2+\mu^2)\cos\phi$. For the random key, only the means survive: $2\mu^2\cos\phi$. The difference is $2\tau^2\cos\phi$. With $\phi=m\theta_c$ for the distance $m$, the sum over all planes is proportional to

```math
B_m=\sum_{c=0}^{d/2-1}\cos(m\theta_c).
```

If $B_m$ is negative, a random key at distance $m$ is preferred to a similar one on average. So one should require $B_m\ge0$ for all distances up to the context length. For the small head we have already calculated it: the scores in the table of the RoPE section are $B_m/4$. At distance 3,000 the four cosines are −0.976, −0.022, 0.154 and −0.990, with the negative sum −1.83. Such a head could not serve 3,000 tokens by this criterion.

Since $B_m$ is a sum of waves, there is no simple formula for the smallest base that works, and one searches numerically. The program above does so for $d=128$:

| Context | Smallest base, our search | Table of the paper |
|---|---|---|
| 1,024 | 4,320 | 4,300 |
| 4,096 | 28,900 | 27,000 |
| 32,768 | 630,000 | 640,000 |
| 131,072 | not computed | 7,800,000 |
| 1,048,576 | not computed | 510,000,000 |

With the base 10,000 the condition first fails at the distance 1,707. The authors also trained models and report that a base that is too small can give a superficially long context: the perplexity at long lengths is low, but retrieval at these lengths fails.

How seriously should one take the bound? It treats one layer, queries with equal weight in all planes, and averages over random vectors. The authors themselves say that it is not strict, because stacked layers can pass information on. The configurations show it too: Llama 3.1 uses 500,000 for 131,072 tokens, far below 7.8 million, and DeepSeek-V3 has the base 10,000 with a rescaling. A trained model puts more weight on some planes than on others, and [Wu, Du and Peng](https://arxiv.org/abs/2609.39929) (2026) extend the theory to such unequal weights. A paper of 2026 by [Liu](https://arxiv.org/abs/2602.10959) adds an *upper* bound: if the base is too large, the slow planes turn so little per position that the number format cannot represent the step. So the bound is an indicator, and retrieval tests decide.

## A small experiment on length

All calculations so far concern the inputs of a model. We now train small models and look at what they do. The task needs both abilities that we have discussed. The model reads a list of $T$ different random tokens, followed by the same list again. From the start of the second copy on, it must predict the next token. A network with two attention layers can solve this with two steps that are known from language models. In the first layer each token looks at its *previous* neighbour, so that the vector of “8” knows “before me came 5”. In the second layer the token 5 in the second copy searches for the token that knows “before me came 5”, finds 8, and predicts it. The first step needs an exact nearby position. The second needs a comparison of content over the distance $T$.

We train with $T$ from 4 to 16, so with at most 32 tokens, and test up to $T=128$, eight times as long. All tokens in a list are different, so there is always exactly one correct answer. The five models differ only in the treatment of positions. The trained RoPE model is also tested with the rules for longer texts, without new training. Because the training length is only 32, its fastest pair makes just 5 turns. YaRN's threshold of 32 turns would leave no pair untouched, so the program uses the thresholds 1 and 4 and no temperature.

One more test separates two causes. In a longer list, distances are larger *and* there are more tokens to choose from. In the rows “16 tokens, far away”, the list keeps its trained length of 16 tokens, but the position numbers of the second copy are increased as if the list were longer. Only the distance is new there.

```python
import copy
import math
import torch
import torch.nn.functional as F
from torch import nn

torch.set_num_threads(4)
VOCAB, WIDTH, HEADS, TRAIN_T = 256, 64, 2, 16
HEAD = WIDTH // HEADS
TESTS = (8, 16, 32, 64, 128)

def speeds(rule="none", s=1.0, base=10_000.0, low=1.0, high=4.0):
    c = torch.arange(HEAD // 2)
    theta = base ** (-2 * c / HEAD)
    if rule == "PI":
        return theta / s
    if rule == "NTK":
        return (base * s ** (HEAD / (HEAD - 2))) ** (-2 * c / HEAD)
    if rule == "parts":
        turns = 2 * TRAIN_T * theta / (2 * math.pi)
        keep = ((turns - low) / (high - low)).clamp(0, 1)
        return theta * ((1 - keep) / s + keep)
    return theta

def rotate(x, position, theta):
    angle = position[:, None] * theta
    cos, sin = angle.cos(), angle.sin()
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)

class Repeater(nn.Module):
    """Two decoder blocks; only the treatment of positions differs."""
    def __init__(self, kind):
        super().__init__()
        self.kind, self.theta = kind, speeds()
        self.emb = nn.Parameter(torch.randn(VOCAB, WIDTH) / WIDTH**0.5)
        table = torch.randn(512, WIDTH) / WIDTH**0.5
        if kind == "sinusoidal":
            w = 10_000 ** (-2 * torch.arange(WIDTH // 2) / WIDTH)
            angle = torch.arange(512)[:, None] * w
            table = torch.cat([angle.sin(), angle.cos()], 1) / (WIDTH / 2)**0.5
        self.table = nn.Parameter(table, requires_grad=kind == "learned")
        layer = lambda f: nn.ModuleList(f() for _ in range(2))
        self.qkv = layer(lambda: nn.Linear(WIDTH, 3 * WIDTH, bias=False))
        self.out = layer(lambda: nn.Linear(WIDTH, WIDTH, bias=False))
        self.norms = layer(lambda: nn.LayerNorm(WIDTH))
        self.mlps = layer(lambda: nn.Sequential(
            nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(),
            nn.Linear(2 * WIDTH, WIDTH)))
        self.final = nn.LayerNorm(WIDTH)

    def forward(self, tokens, gap=0):
        B, S = tokens.shape
        # A gap moves the position numbers of the second list away from the first.
        position = torch.arange(S) + gap * (torch.arange(S) >= (S + 1) // 2)
        x = self.emb[tokens]
        if self.kind in ("learned", "sinusoidal"):
            x = x + self.table[position]
        mask = torch.full((S, S), -math.inf).triu(1)
        if self.kind == "ALiBi":
            distance = (position[:, None] - position).clamp(min=0)
            slope = 2.0 ** (-8 * torch.arange(1, HEADS + 1) / HEADS)
            mask = mask - slope[:, None, None] * distance
        for qkv, out, norm, mlp in zip(self.qkv, self.out, self.norms, self.mlps):
            q, k, v = (z.view(B, S, HEADS, HEAD).transpose(1, 2)
                       for z in qkv(norm(x)).chunk(3, -1))
            if self.kind == "RoPE":
                q, k = (rotate(z, position, self.theta) for z in (q, k))
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            x = x + out(y.transpose(1, 2).reshape(B, S, WIDTH))
            x = x + mlp(x)
        return 4 * self.final(x) @ self.emb.T

def lists(n, T, g):
    """T different random tokens, and then the same T tokens again."""
    first = torch.rand(n, VOCAB, generator=g).argsort(1)[:, :T]
    return torch.cat([first, first], 1)

def accuracy(net, T, gap=0):
    tokens = lists(64, T, torch.Generator().manual_seed(999))
    with torch.no_grad():
        guess = net(tokens[:, :-1], gap)[:, T:].argmax(-1)
    return (guess == tokens[:, T + 1:]).float().mean().item()

def train(net, steps, longest, seed, rate=4e-3):
    g = torch.Generator().manual_seed(seed)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, rate, weight_decay=0.01)
    for i in range(steps):
        T = int(torch.randint(4, longest + 1, (1,), generator=g))
        opt.param_groups[0]["lr"] = rate * min(1, (i + 1) / 100) * (1 - i / steps)
        tokens = lists(64, T, g)
        logits = net(tokens[:, :-1])[:, T:]
        loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, T + 1:].flatten())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return net

def scaled(net, rule):
    row = []
    for T in TESTS:
        net.theta = speeds(rule, max(1, T / TRAIN_T))
        row.append(accuracy(net, T))
    net.theta = speeds()
    return row

def length_experiment(seeds, steps=3000):
    rows = {}
    for seed in seeds:
        for kind in ("learned", "sinusoidal", "RoPE", "ALiBi", "none"):
            torch.manual_seed(seed)
            net = train(Repeater(kind), steps, TRAIN_T, seed)
            rows.setdefault(kind, []).append([accuracy(net, T) for T in TESTS])
            if kind in ("RoPE", "ALiBi"):
                row = [accuracy(net, TRAIN_T, max(0, T - TRAIN_T)) for T in TESTS]
                rows.setdefault(f"{kind}, 16 tokens, far away", []).append(row)
            if kind == "RoPE":
                for rule in ("PI", "NTK", "parts"):
                    rows.setdefault(f"RoPE + {rule}", []).append(scaled(net, rule))
                for rule in ("none", "parts"):
                    tuned = copy.deepcopy(net)
                    tuned.theta = speeds(rule, 8.0)
                    train(tuned, 300, 128, seed + 1000, rate=1e-3)
                    row = [accuracy(tuned, T) for T in TESTS]
                    rows.setdefault(f"RoPE + {rule}, tuned on long", []).append(row)
    print("trained up to T = 16; tested at T =", TESTS)
    for name, r in rows.items():
        r = torch.tensor(r)
        print(f"{name:29s}", *(f"{m:.2f}" for m in r.mean(0)))

length_experiment(seeds=[0])
```

The program shows one random seed and takes one to two minutes on a CPU. The table shows the mean of five seeds and, in brackets, the smallest and largest value. The numbers are shares of correct predictions. The program also prints $T=8$, which we leave out here.

| Model | T = 16 (trained) | T = 32 | T = 64 | T = 128 |
|---|---|---|---|---|
| Learned table | 0.86 (0.75–0.97) | 0.03 (0.01–0.07) | 0.01 | 0.01 |
| Sinusoidal | 1.00 | 0.39 (0.34–0.46) | 0.17 (0.15–0.19) | 0.08 (0.07–0.10) |
| RoPE | 1.00 | 0.59 (0.42–0.65) | 0.29 (0.17–0.47) | 0.10 (0.06–0.13) |
| RoPE, 16 tokens, far away | 1.00 | 0.81 (0.76–0.86) | 0.68 (0.32–0.84) | 0.52 (0.45–0.58) |
| RoPE + interpolation | 1.00 | 0.12 (0.09–0.15) | 0.02 | 0.01 |
| RoPE + NTK-aware | 1.00 | 0.74 (0.64–0.85) | 0.39 (0.18–0.56) | 0.16 (0.08–0.19) |
| RoPE + by parts | 1.00 | 0.80 (0.14–0.99) | 0.52 (0.06–0.77) | 0.20 (0.04–0.30) |
| ALiBi | 0.89 (0.87–0.90) | 0.78 (0.77–0.80) | 0.66 (0.65–0.67) | 0.50 (0.49–0.52) |
| ALiBi, 16 tokens, far away | 0.89 (0.87–0.90) | 0.95 (0.92–0.97) | 0.74 (0.67–0.77) | 0.69 (0.62–0.74) |
| No positions | 0.15 (0.14–0.15) | 0.05 (0.05–0.06) | 0.02 | 0.01 |
| RoPE, 300 more steps on long lists | 1.00 | 1.00 | 1.00 | 1.00 (0.99–1.00) |
| RoPE + by parts, 300 more steps | 1.00 | 1.00 | 1.00 | 1.00 |

Several observations agree with the theory. The learned table collapses as soon as untrained rows are used, and is already weak at $T=16$, whose last rows it rarely saw. RoPE is perfect inside the trained range and falls quickly outside. Interpolation makes it *worse*, because it destroys the step to the previous token on which the first layer depends. The two rules that keep the fast pairs help. ALiBi falls most gently.

The control shows that both causes are at work. With 16 tokens at new distances, RoPE still gets 0.52 at the largest distance, against 0.10 with 128 tokens. New angles alone cost about half of the accuracy, and the additional rivals cost most of the rest.

Other observations warn against quick conclusions. The rule “by parts” is best on average, but one of the five models got only 0.14 with it where the others got more than 0.9. A single seed could have suggested either result. The model without positions did not learn the task in 3,000 steps, although such models can solve it in principle. And the last two rows contain a control that is easy to forget. After 300 further steps with lists up to $T=128$, the rescaled model is perfect at all lengths, but so is the model that was *not* rescaled. In this toy task the long training data did the work. In a separate run with only 50 further steps, neither model was finished: at $T=128$ the unscaled ones reached 0.08 to 0.20 and the rescaled ones 0.04 to 0.43, and one rescaled model had even lost part of its ability on short lists.

What can this experiment establish? It shows mechanisms in a two-layer network with 256 different tokens. It says nothing about the size of the effects in a language model, where training on long texts is expensive and where a head must cope with natural text. There the ranking of methods can differ.

### Why fine-tuning is still needed

Even with all angles in the known range, a model trained only on 4,096 tokens has never been rewarded for using something 30,000 tokens away. Its heads have learned how much weight distant tokens deserve in short texts. It has never seen how a novel refers back to its first chapter. Therefore context extension includes continued training on long documents.

A common recipe is: train on short texts first, because that is cheap, then raise the length in steps, with a large base from the beginning or a rescaling at each step. Llama 3 is a well documented case. Its base was raised to 500,000 for the whole training. The model learned from 8,000-token texts first. At the end, about 800 billion tokens of training were spent on six stages with growing length, up to 128,000. A stage was finished when the results on short tasks had recovered completely and the model solved needle tests up to the new length. Gemma 3 was trained at 32,000 tokens and extended to 128,000 at the end, with interpolation by a factor of 8 in its global layers.

## The several limits on long context

A provider writes “context length 1 million tokens” on a model card. This number mixes several separate limits, and an interview answer should take them apart. One limit can be solved while another remains.

**Positions.** Can the positional method represent the new positions and distances? This was the subject so far.

**Computation.** Every token compares itself with all earlier ones. For $S$ tokens these are about $S^2/2$ pairs in each head and layer. Doubling the text makes this part four times as expensive. The rest of the network grows only in proportion to $S$. In a standard decoder of width $D$, attention overtakes the matrix products at about $S=12D$ (Chapter 16), which is about 49,000 tokens for $D=4{,}096$. At 128,000 tokens it is 2.6 times the rest. Reading a long prompt is therefore expensive, and in training one long text no longer fits on one device. Chapter 42 describes how it is divided among several.

**Memory.** Generation keeps a key and a value for each token, layer and key-value head. The number of values per token is $2\cdot n_{\text{layers}}\cdot n_{kv}\cdot d$. Take a model like Llama 2 70B with 80 layers, 8 key-value heads and $d=128$. These are 2·80·8·128 = 163,840 numbers, or 320 KiB in bf16, for *every* token. A text of 128,000 tokens needs about 42 GB, more than half of a GPU with 80 GB, for one single user. This is why grouped-query attention, quantized caches and paged caches matter (Chapters 18 and 44).

**Effective use.** A model may accept a long text without using it well. The next sections treat three reasons: many rivals in the softmax, similar wrong candidates, and weak use of the middle.

**Data.** Dependencies over tens of thousands of tokens are rare in ordinary training text, so the ability to use them must be trained deliberately.

### Why more keys can dilute attention

Suppose one relevant key has a score that is $\Delta$ above each of $n$ equally good distractors. Its weight is

```math
a=\frac{e^\Delta}{e^\Delta+n}.
```

Solve for the gap that is needed for a given weight $a$. Multiply by the denominator, collect $e^\Delta$ on one side, and get $e^\Delta(1-a)=an$. Taking logarithms,

```math
\Delta=\ln n+\ln\frac{a}{1-a}.
```

For half of the weight against 100 distractors the gap must be $\ln100=4.6$. For 90 percent it must be $\ln100+\ln9=6.8$. When the number of distractors grows by a factor of 16, the needed gap grows by $\ln16=2.77$, although every distance may be perfectly representable. This is a second mechanism by which a longer text changes the problem, and an explanation that speaks only about positions misses it.

Real distractors have unequal scores, and some contain useful confirmation. So this is no universal law, but it isolates the effect of the normalization. A temperature or a $\log n$ factor can sharpen the attention again. It sharpens high scores of *wrong* keys as well.

### Distractors: a few similar keys are worse than many neutral ones

The next program compares three kinds of rivals for a needle with the score 9. In the first column all others are neutral, with the score 0. In the third, ten of them are near copies of the needle with the score 8.5, such as ten other phone numbers in the text when one is asked for. In the last, the scores of the others are random, normally distributed with standard deviation 2.

```python
import numpy as np

rng = np.random.default_rng(11)

def weight(needle, others, factor=1.0):
    """Attention weight of the needle, with all scores multiplied by factor."""
    s = factor * np.concatenate([[needle], others])
    e = np.exp(s - s.max())
    return e[0] / e.sum()

print("keys      neutral   neutral, x ln n/ln 1000   10 near copies   random scores")
for n in (1_000, 10_000, 100_000, 1_000_000):
    neutral = np.zeros(n)
    copies = np.concatenate([neutral[10:], np.full(10, 8.5)])
    noise = np.mean([weight(9.0, 2 * rng.normal(size=n)) for _ in range(20)])
    print(f"{n:9,d} {weight(9.0, neutral):7.3f}",
          f"{weight(9.0, neutral, np.log(n) / np.log(1000)):15.3f}",
          f"{weight(9.0, copies):22.3f} {noise:15.3f}")

# How large is the largest of n random distractor scores (standard normal)?
for n in (1_000, 1_000_000):
    top = np.mean([rng.normal(size=n).max() for _ in range(50)])
    print(f"n = {n:9,d}: largest score {top:.2f}, sqrt(2 ln n) = "
          f"{np.sqrt(2 * np.log(n)):.2f}")
```

| Keys | Neutral | Neutral, with $\ln n/\ln1000$ | Ten near copies | Random scores |
|---|---|---|---|---|
| 1,000 | 0.890 | 0.890 | 0.139 | 0.531 |
| 10,000 | 0.448 | 0.942 | 0.121 | 0.099 |
| 100,000 | 0.075 | 0.970 | 0.052 | 0.011 |
| 1,000,000 | 0.008 | 0.985 | 0.008 | 0.001 |

At 1,000 keys, ten near copies do more harm than going from 1,000 to 10,000 neutral keys. No scaling by $\ln n$ repairs this, since it stretches the difference between 9 and 8.5 only a little. The head must learn a query that distinguishes them. This is why distractors in a test should resemble the target.

With random scores there is another effect. The largest of $n$ standard normal numbers is close to $\sqrt{2\ln n}$ for large $n$. (The chance that one number exceeds $x$ falls roughly like $e^{-x^2/2}$. With $n$ numbers, about one exceeds the point where $ne^{-x^2/2}=1$, which is $x=\sqrt{2\ln n}$.) Among a million, the largest is typically 4.9, against 3.2 among a thousand. So in a long text the best *wrong* key becomes better, simply because there are more tries. A paper of 2026 ([Ghaffari et al.](https://arxiv.org/abs/2609.22101)) uses this argument to derive that the margin of the evidence must grow at least like $\sqrt{\ln n}$.

Measurements agree that similarity matters more than length. In a study of November 2026 ([Liu](https://arxiv.org/abs/2611.04169)) with five open models of up to 3 billion parameters, neutral filler up to 32,000 tokens cost one of them nothing, with an accuracy of 0.97 or more. Statements in the same format as the evidence, at the same places, reduced it to between 0.16 and 0.33. The attention weight that remained on the evidence explained up to 58 percent of the variation of the loss, and the logarithm of the length at most 8 percent. The popular name for the decline with growing text is “context rot”.

### Lost in the middle

Liu et al. (2024) gave models a question and 10 to 30 documents, of which exactly one contained the answer, and moved this document to different places. Accuracy was often highest when it stood at the beginning or the end, and lower in the middle. Drawn over the position, the result is a U. For GPT-3.5-Turbo the drop was more than 20 percent, and in the worst case the model did worse than without any documents, although the answer was in front of it.

Why the ends? There is no single proven cause, but there are good candidates. The end is near the question, and many heads prefer near tokens: the previous-token heads, the slopes of ALiBi, and everything that was learned from ordinary text, where the recent past matters most. The beginning profits from the causal mask. The first tokens are visible to *all* later tokens, so their content is copied into many intermediate states and reaches the last token on many paths. Wu et al. (2025) make this precise for stacks of attention layers and show that causal masking alone already favours early positions. In addition, many instructions in the training data stand at the start.

The size of the effect depends on the model, the task and the prompt. [Behera et al.](https://arxiv.org/abs/2610.31135) (2026) moved one document through nine distractors and found an advantage of the beginning in their Transformers but not in their state-space models, while both preferred the end. Small changes of the prompt could create the advantage or nearly remove it. So measure it for your own system. A practical consequence for retrieval systems is to put the best passages at the start or at the end, and to pass on few and good passages.

## Local and sparse attention

If each token reads all others, the cost is quadratic. Many designs therefore let it read only some. The question is always the same: how does information from the unread tokens still arrive?

### Windows and the receptive field

In **sliding-window** (local) attention a token reads itself and the $w-1$ tokens before it. The work grows like $S\cdot w$ instead of $S^2$, and the cache keeps only $w$ entries per layer.

Information can travel farther than one window by passing through several layers. In layer 1 a token collects from up to $w-1$ places back. In layer 2 it reads a token $w-1$ places back, which itself has collected from another $w-1$ places. Each layer adds $w-1$, so after $\ell$ layers the last token can depend on at most

```math
1+\ell(w-1)
```

tokens, counting itself. This is the **receptive field**, as for stacked convolutions. Some descriptions define the window as the number of *previous* tokens. Then the formula is $1+\ell w$. State the convention before you multiply. For Mistral 7B, with $w=4{,}096$ and 32 layers, both give about 131,000 tokens.

A path is necessary but not sufficient. The information has to be selected and passed on at every step, and averages over many tokens weaken it. The receptive field says what *can* arrive, not what does. The precise text of a phone number 100,000 tokens back will hardly survive 25 handovers.

### Strided, global and random links

Other patterns shorten the paths. The Sparse Transformer (Child et al., 2019) combines local windows with **strided** attention, which reads every $w$-th earlier token. After one local layer, each of these tokens has collected its own block of $w$ tokens. So one strided layer on top reaches everything, in two steps. With $w\approx\sqrt S$, each token reads about $2\sqrt S$ others and the total work grows like $S\sqrt S$.

Longformer (Beltagy et al., 2020) adds a few **global tokens**, which read all others and are read by all others. Each piece of information needs two steps: to the hub and from the hub. BigBird (Zaheer et al., 2020) adds **random links** as well. Random links shorten paths because the set of reachable tokens is multiplied in each layer, as rumours spread in a town. The authors proved that such a sparse pattern keeps two properties of full attention: it can approximate any continuous function of the sequence, and it is Turing complete. These are statements about what can be represented with suitable weights, not about what training finds.

The program counts how many input tokens can influence the last of 256 tokens after 1 to 6 layers.

```python
import numpy as np

def local(n, w):
    """Each token reads itself and the w - 1 tokens before it."""
    i, j = np.indices((n, n))
    return (j <= i) & (i - j < w)

def strided(n, w):
    """Every w-th earlier token, counted from the token itself."""
    i, j = np.indices((n, n))
    return (j <= i) & ((i - j) % w == 0)

def globals_first(n, g):
    """All tokens read the first g tokens."""
    i, j = np.indices((n, n))
    return (j <= i) & (j < g)

def random_links(n, r, rng):
    links = np.zeros((n, n), bool)
    for i in range(1, n):
        links[i, rng.integers(0, i, size=r)] = True
    return links

def reach(patterns, i):
    """How many input tokens can influence token i after each layer?"""
    path = np.eye(len(patterns[0]), dtype=bool)
    counts = []
    for pattern in patterns:
        path = (pattern.astype(int) @ path.astype(int)) > 0
        counts.append(int(path[i].sum()))
    return counts

n, w, rng = 256, 16, np.random.default_rng(17)
mix = local(n, w) | random_links(n, 2, rng)
hub = local(n, w) | globals_first(n, 2)
i, j = np.indices((n, n))
both_ways = (abs(i - j) < w // 2) | (i < 2) | (j < 2)
full = np.tril(np.ones((n, n), bool))
designs = {
    "local": [local(n, w)] * 6,
    "local, strided, local, ...": [local(n, w), strided(n, w)] * 3,
    "local + 2 random links": [mix] * 6,
    "local + 2 global tokens": [hub] * 6,
    "the same, reading both ways": [both_ways] * 6,
    "5 local, then 1 full": [local(n, w)] * 5 + [full],
}
print(f"{n} tokens, window {w}; tokens that can reach the last one")
for name, layers in designs.items():
    pairs = np.mean([p.sum() for p in layers]) / full.sum()
    print(f"{name:28s}{reach(layers, n - 1)}  share of pairs {pairs:.3f}")
```

| Pattern with $w=16$ | Reach after 1, 2, 3 and 6 layers | Share of all pairs |
|---|---|---|
| Local | 16, 31, 46, 91 | 0.121 |
| Local and strided in turn | 16, 256, 256, 256 | 0.094 |
| Local and 2 random links | 18, 77, 248, 256 | 0.133 |
| Local and 2 global tokens, causal | 18, 33, 48, 93 | 0.135 |
| The same, reading in both directions | 10, 256, 256, 256 | 0.145 |
| 5 local layers, then 1 full layer | 16, 31, 46, 256 | 0.267 |

The fourth and fifth row contain a trap. Global tokens are hubs only if they can read everything. Longformer and BigBird were designed for encoders. In a causal decoder the first tokens cannot read later ones, so as hubs they have nothing to pass on: the reach grows no faster than with windows alone. A causal hub must stand *behind* the text that it summarizes.

### Local and global layers

Current decoders mostly choose a simpler mixture: many layers with a window, and some with full attention. Let a fraction $f$ of the layers be global. At a context of $S$ tokens, a global layer stores $S$ entries and a local one only $\min(w,S)$. Compared with a model that has only global layers, the cache is

```math
f+(1-f)\,\frac{\min(w,S)}{S}
```

times as large. Gemma 3 has five local layers with a window of 1,024 for each global one, so $f=1/6$. At 131,072 tokens the factor is 0.1667 + 0.8333·0.0078 = 0.173. For long texts only $f$ matters. The report of the model also gives a measurement at 32,000 tokens for a smaller model: with global layers only, the cache took 60 percent of the memory, and with one global per three local layers and a window of 1,024 it took less than 15 percent. The perplexity hardly changed when the ratio or the window was changed. The gpt-oss models alternate full layers with layers that read a band of 128 tokens, which halves the long-context cache.

Gemma 3 also uses two bases for RoPE, as the table above shows. A local layer never sees distances above 1,023, so the old base of 10,000 is fine and resolves small distances well. The global layers get 1,000,000.

What is lost? Information from beyond the window must pass through the global layers. Their number limits how many different things can be fetched from far away at the same time. A single needle needs one head in one layer. Collecting twenty facts and comparing them needs more. Perplexity, an average over mostly local predictions, does not show this. The last row of the program's table shows the other point: with one global layer at the top, every token *can* arrive, but only in one step at the end, without further layers to work on it.

A newer family lets each query *choose* its keys by content instead of by distance, as in the sparse attention of DeepSeek-V3.2. Chapter 21 describes it. Linear attention and state-space models replace the stored keys by a state of fixed size (Chapter 19), and Perceivers read the text into a small set of latent vectors (Chapter 21).

## Memory across segments

### Transformer-XL: recurrence across segments

A long document can be cut into segments of $N$ tokens that are processed one after the other. Without a connection between them, the first token of each segment has no context at all, and nothing flows across the borders. Transformer-XL (Dai et al., 2019) adds the connection: each layer keeps the hidden states of the previous segment, and the queries of the current segment may read them too.

Write $h_\tau$ for the input states of a layer in segment $\tau$, as rows of a matrix. The layer calculates

```math
\tilde h_\tau=\big[\mathrm{sg}(h_{\tau-1})\,;\,h_\tau\big],\qquad Q=h_\tau W_Q,\quad K=\tilde h_\tau W_K,\quad V=\tilde h_\tau W_V.
```

The semicolon means that the old rows are put above the new ones. Queries come only from the current segment. The sign $\mathrm{sg}$, **stop-gradient**, means that in training the old states are treated as constants. Without it, the backward pass would run through all previous segments, and the memory for it would grow without limit.

A small example: segments of four tokens, positions 0 to 3 and 4 to 7. In isolation, the token at position 4 sees only itself. With the memory it also sees positions 0 to 3, at the distances 4 to 1. No gradient flows into the calculation of those old states. The matrices $W_K$ and $W_V$ do receive a gradient from them, because they are applied to the old states in the current step.

Here one sees why this model needed relative positions. If the numbering restarted in each segment, token 2 of the old segment and token 2 of the new one would carry the same label, and the layer could not tell how far back a token stood. With distances the question does not arise. This is what the score formula above, with $r_{i-j}$, provides.

How far does information travel? Each layer reaches one segment farther back than the layer below it. So the maximal dependency grows with the depth, to about $\ell N$ tokens for $\ell$ layers. In our next program, two layers with a memory of one segment reproduce the full calculation exactly for the first two segments. In the third segment an error remains, since the first layer can no longer read the first segment directly. With a memory of two segments the result is exact everywhere.

For $N$ current queries and $M$ remembered states, a layer calculates $N(M+N)$ scores. The memory costs $M$ vectors of width $D$ per layer. In training, each row of the batch must be continued by the *next* segment of the same document, and the memory must be cleared when a new document starts. Otherwise its first words read the end of another text. In evaluation the memory is carried forward in the same way, and there is no gradient to stop. A difference to a key-value cache: Transformer-XL stores hidden *states* and applies the matrices again in every segment. A cache for generation stores the finished keys and values. During training the matrices change after each step, so finished keys would be outdated.

A long reach in the calculation is not the same as learning over a long reach. Because of the stop-gradient, a state is never trained to contain what a much later segment will need.

### Compressed memories

When a token leaves the memory, it can no longer be read. What it contributed survives only inside newer states. The **Compressive Transformer** (Rae et al., 2019) therefore does not discard old states but compresses $C$ of them into one, for example by averaging or by a small convolution, and keeps the compressed ones in a second memory. With 1,024 plain slots, each layer reaches 1,024 tokens back. With 512 plain slots and 512 compressed ones at $C=3$, it reaches 512 + 3·512 = 2,048 tokens at the same attention cost. The far half is remembered less exactly.

**Infini-attention** (Munkhdalai et al., 2024) goes further and writes all old keys and values of a head into one matrix of fixed size. It uses the linear attention of Chapter 19. Let $\sigma(k)$ be a key whose coordinates have been made positive. For each old token add $\sigma(k)v^\top$ to a matrix $M$ and $\sigma(k)$ to a vector $z$. A query then reads

```math
\frac{\sigma(q)^\top M}{\sigma(q)^\top z}=\frac{\sum_j\big(\sigma(q)^\top\sigma(k_j)\big)v_j^\top}{\sum_j\sigma(q)^\top\sigma(k_j)},
```

a weighted average of all old values. The right side follows by inserting the sums. The memory does not grow with the text: for $d=128$ it has 128·128 + 128 = 16,512 numbers per head, while a cache for 128,000 tokens has 32.8 million. A learned gate mixes the result with ordinary attention inside the segment.

The price is sharpness. Take two stored pairs with $\sigma(k_1)=(2,1)$, value 3, and $\sigma(k_2)=(1,2)$, value 6. Then $M=(2\cdot3+1\cdot6,\ 1\cdot3+2\cdot6)=(12,15)$ and $z=(3,3)$. Ask with the first key itself, $\sigma(q)=(2,1)$. The answer is (24 + 15)/9 = 4.33 and not 3, because the second pair has the weight 4/9. There is no exponential that would make a good match stand out, and with positive features every key matches a little. The program measures how the recall of random signs falls as more pairs are stored.

```python
import numpy as np

rng = np.random.default_rng(8)

def softmax(s):
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

# 1. A layer with a memory of states gives the same result as the full sequence.
def layer(states, memory, Wq, Wk, Wv, slope=0.1):
    """Current tokens ask; memory and current tokens answer. Distances via ALiBi."""
    everything = np.concatenate([memory, states])
    M, N = len(memory), len(states)
    back = (np.arange(N) + M)[:, None] - np.arange(M + N)[None]
    s = states @ Wq @ (everything @ Wk).T - slope * back
    return softmax(np.where(back >= 0, s, -np.inf)) @ everything @ Wv

d, n, N = 6, 12, 4
W = rng.normal(size=(2, 3, d, d)) * 0.4
x = rng.normal(size=(n, d))
none = np.zeros((0, d))
h1 = layer(x, none, *W[0])
reference = layer(h1, none, *W[1])

def by_segments(segments_kept):
    outputs, memory = [], [none, none]
    for start in range(0, n, N):
        h = x[start:start + N]
        for ell in range(2):
            new = layer(h, memory[ell], *W[ell])
            kept = np.concatenate([memory[ell], h])[-segments_kept * N:]
            memory[ell] = kept if segments_kept else none
            h = new
        outputs.append(h)
    return np.concatenate(outputs)

for kept in (0, 1, 2):
    gap = np.abs(by_segments(kept) - reference).max(axis=1)
    worst = [round(float(gap[a:a + N].max()), 3) for a in range(0, n, N)]
    print(f"memory of {kept} segments: largest error per segment {worst}")

# 2. The compressive memory of Infini-attention: a matrix of fixed size.
sigma = lambda u: np.where(u > 0, u + 1, np.exp(np.minimum(u, 0)))  # ELU + 1

def recall(pairs, width):
    keys = rng.normal(size=(pairs, width)) * 2
    values = rng.choice([-1.0, 1.0], size=(pairs, 8))
    plain, fixed = np.zeros((width, 8)), np.zeros((width, 8))
    z = np.zeros(width)
    for k, v in zip(sigma(keys), values):
        known = k @ fixed / (k @ z) if z.any() else 0
        plain += np.outer(k, v)
        fixed += np.outer(k, v - known)      # store only what is not known yet
        z += k
    read = lambda M: sigma(keys) @ M / (sigma(keys) @ z)[:, None]
    return [float((np.sign(read(M)) == values).mean()) for M in (plain, fixed)]

for pairs in (4, 16, 64, 256):
    a, b = np.mean([recall(pairs, 64) for _ in range(20)], axis=0)
    print(f"{pairs:3d} pairs in 64 x 8 numbers: signs correct {a:.2f}, delta {b:.2f}")
```

With 4 pairs in a memory of 64 by 8, 86 percent of the signs are recalled, and with 256 pairs 55 percent, hardly better than guessing. The delta rule, which stores only the part of a value that the memory does not yet predict, helps a little. These keys are random and untrained. A trained model can learn features that overlap less. But no training can store unlimited exact detail in 16,512 numbers. A fixed-size memory must forget, and the question is only what.

### Attention sinks and streaming

For an endless conversation one would like to keep only the most recent tokens in the cache. Xiao et al. (2024) tried this and found a surprise. With the last 1,024 tokens in the cache, the perplexity of Llama 2 13B on a book was 5,158, a complete breakdown. With the first *four* tokens of the text plus the last 1,020 it was 5.40. When the four tokens were replaced by line breaks, it was still 5.60. So the content of these tokens hardly matters. Their presence does.

The reason is that softmax weights must sum to 1. A head that has nothing to do for the current token must still put its weight somewhere, and trained models put it on the first tokens, whose values contribute almost nothing. These are **attention sinks** (Chapter 16). A small calculation shows what happens when one is removed. Let the sink have the score 5 and the value 0, and three other tokens the scores 1, 0 and 0 and the values 4, 0 and 0. The exponentials are 148.4, 2.72, 1 and 1, with the sum 153.1. The output is 4·2.72/153.1 = 0.07, practically nothing, as intended. Without the sink the sum is 4.72 and the output is 4·2.72/4.72 = 2.30. A head that wanted to stay silent now shouts.

**StreamingLLM** keeps the sinks and a window of recent tokens. The text can then grow without limit at constant memory. The positions need care: the method counts positions *within the cache*, so that the window follows directly after the sinks and no distance ever exceeds the trained length. For RoPE it therefore stores the unrotated keys and turns them anew at each step. The limitation is just as important. The model keeps talking fluently, but whatever has left the window is gone. The method extends the *length of the stream*, not the usable context. Several papers of 2026 try to keep a small summary of the removed tokens, for example [Ledger](https://arxiv.org/abs/2612.21479), which writes them into a fixed number of slots.

The breakdown concerns models that were trained with full attention. A layer that was trained with a window from the start never had the first token available in later text, and had to learn to do without it. If you train a model yourself, a special learned token at the start makes one sink enough, as the same paper shows.

## Position indices in practice

Many errors with positions are not mathematical. They come from a wrong number that is passed to a correct formula.

**Padding.** In a batch, sequences of different lengths are filled up with padding tokens. For generation they are padded on the *left*, so that the last real token of every prompt stands in the last column. The position numbers must then not be the column numbers. They follow from the attention mask, which has a 1 for each real token: take the running sum of the mask along the row and subtract 1. For the mask 0, 0, 1, 1, 1 the sums are 0, 0, 1, 2, 3, and the positions are −1, −1, 0, 1, 2. The real tokens get 0, 1, 2 as they should. The padding tokens get a legal placeholder such as 0, in case the program uses the number to look into a table. The mask must keep them out of attention. A shared position number does not make a padding token harmless.

What happens if one uses the column numbers? With learned absolute positions, the same prompt gets different vectors depending on its padding, and the output changes. With pure RoPE, all positions of the row are shifted by the same amount, all distances stay the same, and the output does not change apart from rounding. The error is hidden. It appears as soon as something mixes the two countings, for example when the prompt was processed with column numbers and the generated tokens are counted from the number of real tokens.

**Packing.** In training, several short documents are put into one row. Their attention mask must isolate them from each other. The positions may restart at each document. With RoPE and a correct mask the restart changes nothing, since inside a document all distances are the same. With learned absolute positions it matters, because otherwise a document that starts in column 3,000 would use the late rows of the table. Restarting the numbers does *not* replace the mask. Without the mask, two documents that both start at 0 read each other as if they were close neighbours.

**Generation.** The position of a new token is the number of real tokens before it, not the number of entries in the cache and not the place where its key is stored. With a rolling buffer, storage places are used again and again, while the positions grow. Beam search and speculative decoding must keep the right count for each branch and set it back when drafted tokens are rejected.

## Cache semantics: logical positions survive physical rearrangement

### Retaining a key is not recomputing its meaning

A stored RoPE key is $R_pk$, a key that was turned for its position $p$ when it was written. Moving it to another place in memory must not turn it again. If a sliding window removes the oldest keys, the others may be moved together, but the next query continues with the next position, not with the current number of keys. Resetting the query's position to the size of the cache, without touching the keys, gives wrong distances.

There is one legal way to reset. Since rotations add up, a stored key can be turned back by a constant $a$: $R_{-a}R_pk=R_{p-a}k$. If *all* stored keys are turned back by $a$, and all later queries also count $a$ less, then all distances and all scores stay the same. Turning only the query is wrong. This is a statement about given vectors. If the removed tokens had never been there, the hidden states of the others would have been different too, so the result is not the same as processing the shortened text from the start.

**Practice.** A cache holds keys at the positions 100 and 101, and the next query is at position 102. In one plane, the query and both keys are (1, 0) before the rotation, and the speed is a quarter turn per position. Find the two scores. Then check what happens if the query starts to count at 2 while the keys keep their rotations.

**Solution.** The distances are 2 and 1, so the scores are $\cos(\pi)=-1$ and $\cos(\pi/2)=0$. A shift of 100 positions is exactly 25 full turns in this plane, so a query at position 2 happens to give the same result. A good test must avoid such a coincidence. With a sixth of a turn per position, $\theta=\pi/3$, the correct scores are $\cos(2\pi/3)=-1/2$ and $\cos(\pi/3)=1/2$. With the query at 2 the distances become −98 and −99, and the scores are $\cos(98\pi/3)=-1/2$ and $\cos(33\pi)=-1$. The second one is wrong. Turning both keys back by 100 positions restores the original distances for every speed.

The program checks these rules on a small attention head: decoding with a cache against the full calculation, the two ways to reset, a change of the speeds in the middle of a text, the position numbers under left padding, and two packed documents.

```python
import torch

def rope(x, positions, speeds):
    angle = positions.to(speeds.dtype)[:, None] * speeds
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * angle.cos() - b * angle.sin(),
                        a * angle.sin() + b * angle.cos()], -1).flatten(-2)

def attention(q, k, v, allowed):
    s = (q @ k.T / q.shape[-1] ** 0.5).masked_fill(~allowed, -torch.inf)
    return s.softmax(-1) @ v

torch.manual_seed(9)
n, d = 12, 16
q, k, v = torch.randn(3, n, d, dtype=torch.float64)
speeds = 10_000.0 ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
places = torch.arange(n)
causal = torch.ones(n, n, dtype=torch.bool).tril()
full = attention(rope(q, places, speeds), rope(k, places, speeds), v, causal)
error = lambda a, b: f"{(a - b).abs().max().item():.1e}"

# 1. One token at a time. The cache holds keys that are already rotated.
def decode(position_of_query):
    cache, rows = torch.zeros(0, d, dtype=torch.float64), []
    for t in range(n):
        cache = torch.cat([cache, rope(k[t:t + 1], torch.tensor([t]), speeds)])
        p = torch.tensor([position_of_query(t)])
        seen = torch.ones(1, t + 1, dtype=torch.bool)
        rows.append(attention(rope(q[t:t + 1], p, speeds), cache, v[:t + 1], seen))
    return torch.cat(rows)

print("cached decoding, right positions:", error(decode(lambda t: t), full))
print("query always at position 0:      ", error(decode(lambda t: 0), full))

# 2. The first four tokens leave the cache. Keep counting, or move everything.
last, kept = torch.tensor([n - 1]), places[4:]
window = torch.ones(1, n - 4, dtype=torch.bool)
old_keys = rope(k[4:], kept, speeds)
truth = attention(rope(q[-1:], last, speeds), old_keys, v[4:], window)
moved_keys = rope(old_keys, torch.full((n - 4,), -4), speeds)
moved_query = rope(q[-1:], last - 4, speeds)
print("everything moved back by 4:      ",
      error(attention(moved_query, moved_keys, v[4:], window), truth))
print("only the query moved back:       ",
      error(attention(moved_query, old_keys, v[4:], window), truth))

# 3. New speeds in the middle of a text: old keys were turned with old speeds.
slower = speeds / 4
fresh = attention(rope(q[-1:], last, slower), rope(k, places, slower), v, causal[-1:])
mixed = attention(rope(q[-1:], last, slower), rope(k, places, speeds), v, causal[-1:])
print("new query with old keys:         ", error(mixed, fresh))

# 4. Left padding, and two documents in one row.
mask = torch.tensor([[0, 0, 0, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
print((mask.cumsum(-1) - 1).clamp(min=0).tolist())
document = torch.tensor([0] * 5 + [1] * 7)
starts = torch.tensor([0] * 5 + [5] * 7)
same = document[:, None] == document[None]
rot = lambda x, p: rope(x, p, speeds)
running = attention(rot(q, places), rot(k, places), v, causal & same)
restart = attention(rot(q, places - starts), rot(k, places - starts), v, causal & same)
leaky = attention(rot(q, places - starts), rot(k, places - starts), v, causal)
print("packed, restart or running count:", error(running, restart))
print("packed, restart without the mask:", error(leaky, restart))
```

| Case | Largest error against the correct result |
|---|---|
| One token at a time with the right positions | about $10^{-16}$ |
| The query is always at position 0 | 1.5 |
| Old tokens removed, everything turned back by 4 | about $10^{-16}$ |
| Old tokens removed, only the query set back | 0.39 |
| New speeds for the query, old keys kept | 0.12 |
| Packed documents, positions restarted or not | about $10^{-16}$ |
| Packed documents, positions restarted, mask forgotten | 1.4 |

None of the wrong versions raises an error message. The second case is a classic: with a cache, the program passes one token at a time, and a position count that starts anew in each call gives every token the position 0. An interviewer who asks for attention with a cache usually waits for this point.

A schedule whose speeds depend on the length, such as dynamic scaling, needs an even stronger agreement between cache and query, as we saw. Updating a configuration field does not change the keys that are already stored.

### Packed batches and padding

Three things must be decided together: which keys a token may read, which position numbers it gets, and from which place the next token is predicted. For left-padded prompts the prediction comes from the last column. For right-padded prompts it comes from the last *real* token of each row, not from the last column. The test for all three is the same. Process one prompt alone, and then the same prompt inside a padded or packed batch. The outputs must agree up to rounding.

Sharing a cached beginning between requests needs more than an equal text. The token numbers, the positions, the model weights and adapters, the mask rules and the rescaling of positions must all agree. The same visible text can give different tokens under another tokenizer or chat template. So a hash of the text alone does not establish that a stored state may be used. Chapter 44 describes how servers manage such caches.

For retrieval systems one would like to store the keys of each document once and put the documents together in any order. The keys of the second document then need other positions than those with which they were stored. With RoPE this is a rotation by a constant per document. Systems of 2026 such as [LazyAttention](https://arxiv.org/abs/2606.04302) store the keys without positions and do the turn inside the attention kernel. The document's states were still calculated without having seen the other documents, so the result is an approximation.

### The angle needs enough digits

The angle of the fastest pair is the position itself, in radians. At position 50,000 the angle is 50,000 radians, but only its remainder within one turn matters. A number format with few digits stores the large part and loses the remainder.

Bf16 has 8 significant bits (Chapter 6). Near 50,000 its neighbouring numbers are 256 apart, and in float16 they are 32 apart. An angle of 50,000.7 is stored as 49,920 in bf16 and as 50,016 in float16. The error is many full turns, and the cosine is wrong by 0.37 and 0.90. In bf16 even the position numbers themselves are wrong above 256: position 257 is stored as 256. The next program gives the largest error of the angle over all pairs of a head.

```python
import math
import torch

def angle_errors(position, dtype, d=128, base=10_000.0):
    """Largest error of the angle over all pairs, compared with float64."""
    c = torch.arange(0, d, 2, dtype=torch.float64)
    exact = position * base ** (-c / d)
    speeds = (base ** (-c / d)).to(dtype)
    angle = torch.tensor(position, dtype=dtype) * speeds
    return float((angle.double() - exact).abs().max())

print("position      bf16    float16    float32")
for p in (100, 4_000, 50_000, 1_000_000):
    row = [angle_errors(float(p), t)
           for t in (torch.bfloat16, torch.float16, torch.float32)]
    print(f"{p:9,d}", *(f"{x:10.2g}" for x in row))

# Rounding only the finished cosine and sine is harmless.
exact = 50_000 * 10_000.0 ** (-torch.arange(0, 128, 2, dtype=torch.float64) / 128)
rounded = exact.cos().to(torch.bfloat16).double()
print("bf16 only at the end, error of the cosine:",
      f"{float((rounded - exact.cos()).abs().max()):.1e}")

# A cached prefix that is quantized after the rotation loses shift invariance.
torch.manual_seed(13)
speeds = 10_000.0 ** (-torch.arange(0, 32, 2, dtype=torch.float64) / 32)
def turn(x, p):
    a, b, angle = x[0::2], x[1::2], p * speeds
    return torch.stack([a * angle.cos() - b * angle.sin(),
                        a * angle.sin() + b * angle.cos()], -1).flatten()
def four_bits(x):
    step = x.abs().max() / 7
    return (x / step).round() * step
q, k = torch.randn(2, 32, dtype=torch.float64)
for name, f in [("exact keys", lambda x: x), ("4-bit keys", four_bits)]:
    s = [float(turn(q, p + 5) @ f(turn(k, p))) for p in range(0, 2000, 7)]
    print(f"{name}: score at distance 5 between {min(s):.3f} and {max(s):.3f}")
```

| Position | bf16 | float16 | float32 |
|---|---|---|---|
| 100 | 0.096 | 0.034 | 0.0000032 |
| 4,000 | 8.4 | 1.9 | 0.00013 |
| 50,000 | 120 | 34 | 0.0026 |
| 1,000,000 | 2,400 | overflow | 0.052 |

An error of 0.1 radians is already 6 degrees. So the table of angles, and its cosines and sines, must be calculated in float32, and for a million tokens better in float64. Rounding the *finished* cosine to bf16 is harmless, with an error of 0.002. The code of the `transformers` library multiplies positions and speeds in float32 for this reason and converts at the end. An error of this kind passes every short test, since at position 100 the model still works.

Wang et al. (2024) studied a remaining effect in training with bf16. The rotated queries and keys are rounded, so a pair at a large position does not give exactly the same score as a pair with the same distance at a small position. The relative property holds only approximately, and the deviation grows with the length. The last two lines of the program show the same effect for a cache that is compressed to 4 bits after the rotation. With exact keys the score at distance 5 is 3.977 at every position. With 4-bit keys it varies between 2.20 and 5.94 when the pair is moved through the text. The rounding acts in fixed coordinates, while the vector turns. A paper of December 2026 ([Feng](https://arxiv.org/abs/2612.27635)) analyses this as a pattern of waves in the output and shows that quantizing in turned coordinates restores the invariance.

## Positions beyond one dimension

### Rows and columns

An image is cut into patches, and a Vision Transformer (Chapter 14) reads them as a list. Suppose the image has 8 patches per row and the patches are simply numbered row by row. The patch at row 0, column 0 has the number 0, and the one at row 1, column 2 has the number 10. The patch at row 0, column 6 has the number 6, and the one at row 2, column 0 has the number 16. Both pairs are 10 numbers apart, but one is “one down, two to the right” and the other is “two down, six to the left”. A distance in the list has no fixed meaning in the picture.

**Two-dimensional RoPE** gives each patch two positions, its row $y$ and its column $x$, and lets some planes turn with the row and the others with the column. In a row plane the score depends on the difference of the rows, $y_i-y_j$. In a column plane it depends on $x_i-x_j$. The proof is the old one, applied in each plane. The sum over all planes depends on the two-dimensional offset only. This is called the *axial* form.

*Example.* Four coordinates, one row plane and one column plane, both with a speed of 30 degrees per step, and $q=k=(1,0,1,0)$. For two patches that are one row and two columns apart, the score is $\cos30°+\cos60°=1.366$, wherever the pair stands in the image. For the second pair above, two rows and six columns apart, it is $\cos60°+\cos180°=-0.5$.

A weakness of the axial form is that each plane sees only one direction. Heo et al. (2024) let a plane turn by $\theta^xx+\theta^yy$, with both speeds learned, so that it can react to diagonal directions. This still depends only on the offset, because the angle is linear in the positions. They report that RoPE models keep their accuracy better when the image at test time is larger than in training. The older way, a learned table with one vector per patch, needs a change of the table for a new image size: the table is treated as a small picture and stretched by interpolation. With new sizes or other aspect ratios, always ask which coordinates the model used, and whether the way of cutting the patches preserves them.

### Text, images and video in one sequence

A multimodal language model reads text and patches in one list. **M-RoPE**, introduced with Qwen2-VL (2024), gives every token three numbers: time, row and column. For text all three are equal to the ordinary position, so the method is then the same as ordinary RoPE. For an image, the time stays constant, and row and column count inside the image, starting from the current position. The text after the image continues with the largest number used so far plus one.

*Example.* Two text tokens, an image with 2 rows and 3 columns, and two more text tokens:

| Token | Time, row, column |
|---|---|
| text 1, text 2 | (0, 0, 0), (1, 1, 1) |
| first row of patches | (2, 2, 2), (2, 2, 3), (2, 2, 4) |
| second row of patches | (2, 3, 2), (2, 3, 3), (2, 3, 4) |
| text 3, text 4 | (5, 5, 5), (6, 6, 6) |

The six patches have used only three new position numbers. A large image with 40 by 40 patches uses 40 instead of 1,600. This keeps the positions small and helps with the length limits of the last sections.

Which plane gets which axis? Qwen2-VL divided the 64 planes of a head into blocks: the 16 fastest for the time, the next 24 for the row, the last 24 for the column. Then time has only fast planes, which is poor for long videos, and columns only slow ones. Qwen3-VL deals them out in turn, so that each axis gets fast and slow planes. The authors name the unbalanced spectrum as the reason for the change. The program shows both.

```python
import torch

def turn(x, angle):
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * angle.cos() - b * angle.sin(),
                        a * angle.sin() + b * angle.cos()], -1).flatten(-2)

def grid_positions(text, frames, rows, columns, more_text):
    """Triples (time, row, column) for text, then an image or video, then text."""
    out = [(p, p, p) for p in range(text)]
    out += [(text + t, text + r, text + c) for t in range(frames)
            for r in range(rows) for c in range(columns)]
    start = max(max(x) for x in out) + 1
    return torch.tensor(out + [(start + p,) * 3 for p in range(more_text)])

def angles(positions, d, sections=None, base=10_000.0):
    """Each plane gets one speed and one of the three axes."""
    c = torch.arange(d // 2)
    speeds = base ** (-2 * c.double() / d)
    # In turn (time, row, column, time, ...), or in blocks of given sizes.
    axis = c % 3 if sections is None else torch.repeat_interleave(
        torch.arange(3), torch.tensor(sections))
    return positions[:, axis].double() * speeds, axis, speeds

p = grid_positions(text=2, frames=1, rows=2, columns=3, more_text=2)
print("positions:", [tuple(x) for x in p.tolist()])

# A score inside an image depends on the row distance and the column distance.
torch.manual_seed(10)
d = 24
q, k = torch.randn(2, d, dtype=torch.float64)
def score(a, b):
    first, second = (angles(torch.tensor([x]), d)[0] for x in (a, b))
    return float(turn(q[None], first) @ turn(k[None], second).T)
print("same offset (0, 1, 2):", round(score((5, 6, 7), (5, 7, 9)), 6),
      round(score((5, 16, 27), (5, 17, 29)), 6))
print("counted along rows of 8, both 10 places apart:",
      "(row 0, col 0) to (1, 2), but (0, 6) to (2, 0)")

# For text all three numbers are equal, so nothing changes against ordinary RoPE.
text = torch.arange(50)[:, None].expand(-1, 3)
assert torch.allclose(angles(text, d)[0], angles(text, d, (4, 4, 4))[0])

# Which speeds does each axis receive? Qwen2-VL: blocks 16, 24, 24 of 64 planes.
for name, sections in [("blocks", (16, 24, 24)), ("in turn", None)]:
    _, axis, speeds = angles(text, 128, sections, base=1_000_000.0)
    text_out = []
    for a, label in enumerate(("time", "row", "column")):
        own = speeds[axis == a]
        text_out.append(f"{label} {own.max():.1e} to {own.min():.1e}")
    print(f"{name:8s}", "; ".join(text_out))
```

With base 1,000,000, the blocks give the time axis the speeds from 1.0 down to 0.039 and the columns from 0.00018 down to 0.0000012. In turn, all three axes cover nearly the whole range. (The program deals out all planes in turn. The released model does this until the row and column shares are used up and gives the rest to the time.)

Open questions remain. Text tokens have no row and column, yet they get such numbers, and this creates accidental spatial preferences between text and patches. A controlled study of November 2026 ([Liu et al.](https://arxiv.org/abs/2611.13334)) found that these effects across modalities bring little and can even hurt, while the spatial structure inside the image is useful. Another problem appears when the row and column numbers restart in each image: patches at the same place in two images then get the same spatial angles.

Graphs have no order at all. Position encodings for graph Transformers use the eigenvectors of a graph matrix or the statistics of random walks (Chapter 49).

## Training for long context

Which training data teach a model to use long texts, and at what price?

**Which documents.** The obvious idea is to add many books. Fu et al. (2024) compared data mixtures for extending a model from 4,000 to 128,000 tokens. The best result came from keeping the original proportions of the domains and giving more weight to long documents *within* each domain. With 0.5 to 5 billion tokens of further training, their models could find information anywhere in 128,000 tokens. Many documents that are concatenated to a long row train nothing over long distances, if the mask isolates them or if they have nothing to do with each other.

**Synthetic tasks.** Retrieval, tracing of variables, and questions about several distant passages can be generated in any length. They train exactly the ability that rare natural examples would teach slowly. The danger is that the model learns the format of the test.

**Long positions in short texts.** One can also show the model large position numbers without paying for long texts. PoSE (Zhu et al., 2023) cuts a short training text into a few pieces and leaves gaps between their position numbers. A text of 2,048 tokens may then use the positions 0 to 700 and 6,000 to 7,346. The model sees large distances at the cost of short attention. Randomized positions (Ruoss et al., 2023) draw a random ordered set of numbers from a large range for every token of the text. Neither shows the model many rivals in the softmax, so they train one of the two difficulties. Our experiment used the same trick, as a test.

**Cost.** The attention work per training token grows in proportion to the length $S$. This is why the long stage comes last, and why the local layers of mixed models also save training time. The activations of one long text can exceed the memory of a device. Then the *sequence* is divided among several devices, which exchange keys and values. This is called context parallelism or sequence parallelism, and Chapter 42 explains the methods.

**What to weight.** Most tokens can be predicted from the last few hundred tokens. Fang et al. (2024) find the others by comparison. They calculate the probability of each token once with the long and once with a short context. The tokens that profit most are the *key tokens*, and giving them more weight in the loss improved long-context results in their experiments.

## Measuring effective context: beyond needle in a haystack

### Why perplexity is not enough

Perplexity is $e$ to the average loss per token. Suppose 99 percent of the tokens can be predicted from nearby text with a loss of 2.0, and 1 percent need something from far away. If the model uses the distant text, the loss of these tokens is 1.0. If it does not, it is 6.0. The averages are 1.99 and 2.04, and the perplexities are 7.32 and 7.69. A model that is blind for everything distant differs by 5 percent in the perplexity, less than many harmless changes. A model may even get *better* with more context although it uses only the last 2,000 tokens. Therefore measure the loss of key tokens separately, or test tasks.

### Needles, and what they miss

In the simplest test, one sentence with a fact is hidden in unrelated text, and the model is asked for it. The place and the length are varied. This is the **needle in a haystack**. It is a useful alarm: a model that fails here has a serious problem. But it is the easiest long-context task. The sentence stands out from the filler, the question often repeats its words, and a single sharp attention head suffices.

RULER (Hsieh et al., 2024) keeps synthetic texts of any length and makes the tasks harder: several keys, values or queries with similar distractors, chains of variable assignments that must be followed, the most frequent words of a text, and questions with distracting documents. Of 17 models that all did nearly perfectly on the simple needle, almost all dropped strongly with the length, and only about half of them were satisfactory at 32,000 tokens, which all of them claimed to support.

NoLiMa (2025) removes the common words of question and needle, so that the model must know that a person who lives next to a certain opera house lives in a certain city. At 32,000 tokens, 11 of 13 models fell below half of their results on short texts. HELMET (2024) and LongBench v2 (2024) use tasks closer to applications.

The tasks help to separate the causes. A failure that begins suddenly beyond a certain length points to positions. A gradual decline with the number of similar distractors points to competition in the softmax. Failure in counting and chains, with good retrieval, points to a narrow path for distant information. These are indications, not proofs.

### A test that can answer a question

A sound test varies four things separately: the total length, the place of the evidence, the number and similarity of the distractors, and the number of facts that must be combined. If length and distractors always grow together, as in most simple tests, one cannot tell them apart. It includes questions whose answer is *not* in the text. It checks that short inputs have not become worse. And it reports uncertainty.

The last point is easily forgotten. With 40 questions per cell and 39 correct ones, the 95 percent interval of the success rate goes from 0.87 to 1.00. The program calculates it for two rows of invented results.

```python
import math

def wilson(successes, n, z=1.96):
    """95% interval for a success rate."""
    p, w = successes / n, z * z / n
    centre = (p + w / 2) / (1 + w)
    half = z * math.sqrt(p * (1 - p) / n + w / (4 * n)) / (1 + w)
    return centre - half, centre + half

# Invented results of one model: correct answers of 40 at each depth of the needle.
depths = ["0%", "25%", "50%", "75%", "100%"]
plain = [40, 40, 39, 40, 40]
rivals = [36, 25, 17, 22, 38]
for name, row in [("filler only", plain), ("20 rival facts", rivals)]:
    cells = []
    for depth, x in zip(depths, row):
        a, b = wilson(x, 40)
        cells.append(f"{depth} {x / 40:.2f} [{a:.2f}, {b:.2f}]")
    print(f"{name:15s}", "  ".join(cells))

# Perplexity hides rare tokens: 1% of the tokens need the distant part.
easy, share = 2.0, 0.01
for distant in (1.0, 6.0):
    mean = (1 - share) * easy + share * distant
    print(f"distant tokens at {distant} nats: mean {mean:.3f}, "
          f"perplexity {math.exp(mean):.3f}")

# Two layers of retrieval: every step must succeed.
for hops in (1, 2, 4, 8):
    print(f"{hops} independent steps at 0.95 each: {0.95 ** hops:.3f}")
```

| Invented results, 40 questions per cell | 0% | 25% | 50% | 75% | 100% |
|---|---|---|---|---|---|
| Filler only | 1.00 | 1.00 | 0.97 | 1.00 | 1.00 |
| 20 rival facts | 0.90 | 0.62 | 0.42 | 0.55 | 0.95 |
| Interval of the second row | 0.77–0.96 | 0.47–0.76 | 0.29–0.58 | 0.40–0.69 | 0.83–0.99 |

In the first row, the value 0.97 in the middle is no evidence for a weak middle. In the second, the interval at 50 percent lies clearly below those at the ends. The last lines of the output show another effect. If a task needs several steps, and each succeeds independently with 0.95, then eight steps succeed together with 0.66. A model with excellent retrieval can therefore be poor at tasks with many facts, without any further defect.

### A worked context-extension investigation

A team extends a model eightfold. The model card says 32,000 tokens, but the accuracy on questions about long documents falls. What do you do?

First repeat the *short* tests with the new configuration. If they became worse, the cause is the new speeds, the temperature or a bug, and not a lack of long training. Next compare generation with a cache against full recalculation on the same tokens. A difference points to positions, masks or a schedule that changed in the middle of the text. Then keep the length and the distractors fixed and move the evidence. After that, keep the place fixed and vary the number of similar distractors. The first series shows effects of the position, the second effects of competition. Finally compare questions that need one passage with questions that need several.

If single passages are found and combinations fail, a larger position range will not help. Report the accuracy for each kind of dependency and keep the exact prompts and tokens. This gives a concrete answer to “Can this model really use its long context?”, and does not confuse an accepted input length with a demonstrated ability.

## Implementation laboratory

Two older programs of this chapter collect further checks. The first tests single statements with plain NumPy: that only the distance matters, that one plane is periodic, that keys and queries can be set back together, the NTK-aware base, the needed gap for 90 percent against 100 distractors, the example with clipped distances, and the end points of interpolation.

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

The second one builds the main methods from scratch in PyTorch. Here `k` numbers the pairs, `rope` uses the split-half layout, and the last lines calculate position numbers for left padding. Look at the lines with “mean score”. They average the score of 2,000 random vectors with themselves at growing distances: 64.1, 47.8, 38.7, 27.6, 22.4 and 16.8. In the *average* over contents there is a decline with the distance, because fewer and fewer slow planes remain near their starting angle. For a single vector there is none that one can rely on, as we saw.

### Sinusoids, RoPE, interpolation, ALiBi and position numbers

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

The line “RoPE relative” prints −8.86664, −8.86664 and −8.86666 for the same distance at positions near 5, 105 and 1,005. The last digit shows the float32 rounding of larger angles.

## Research state at the end of 2026

RoPE is still the standard for text models, but three questions are open again.

*Are explicit positions needed everywhere?* Models with global layers that have no positions are in use. A paper from September 2026 ([Lévy et al.](https://arxiv.org/abs/2609.34556)) replaces the slow planes, whose wavelength exceeds the training length, by coordinates that are learned from the content, and keeps ordinary rotations for the fast ones. Others remove the rotations after or during training, as described above. The comparisons differ in their results, partly because perplexity, retrieval with one target and retrieval among similar keys reward different designs.

*Can one avoid new angles instead of repairing them?* Repeating angles inside windows, giving selected tokens consecutive positions, and content-based addresses for text units all follow this idea. Most evidence comes from small or medium models.

*What limits the use of long texts, if not the positions?* The studies on competition cited above suggest that similar wrong candidates matter more than the bare length. If this holds for large models too, better selection of the text will bring more than a longer window.

For numbers of current models, look at their reports. They change every few months.

## Interview questions with model answers

These are answers as one would say them, in about half a minute each.

**"Why does a Transformer need positional encodings?"** *(Reported: Snapchat, PracHub, 2026, in our wording. A similar question is reported for ByteDance, 2025.)* Self-attention compares each query with a collection of keys and does not use their order. If the words are permuted, the outputs are permuted in the same way, so “dog bites man” and “man bites dog” give the same vectors. A causal mask breaks this symmetry only partly: in one layer a token learns which tokens came before it, not in which order. Positions therefore enter through the input vectors, the scores, or rotations of queries and keys.

**"Derive why RoPE gives relative position."** Take one plane and write query and key as complex numbers. Turn the query by $i\theta$ and the key by $j\theta$. The score is the real part of the query times the conjugate of the key. The conjugate turns the key's angle around, so the angle of the product is $(i-j)\theta$. The absolute positions cancel. With several planes of different speeds, the score is a sum of such terms.

**"Why are values not rotated?"** The rotation is there to influence how well a query matches a key. The values carry the content that is averaged. If they were turned by their own absolute positions, the same phrase at another place would give another output, and the relative property would be lost.

**"Learned, sinusoidal or rotary positions: what is the difference?"** *(Reported: ByteDance, PracHub, 2025, in our wording.)* A learned table has one free vector per position and ends at its last row. Sinusoids give a fixed vector for every position, but they are also added to the content, so scores still depend on absolute positions. RoPE adds nothing. It turns queries and keys, and the score of two given vectors depends only on their distance. None of the three guarantees good results beyond the trained length.

**"Why does RoPE fail to extrapolate, and how do PI, NTK scaling, and YaRN help?"** Slow planes never complete a turn in training, so longer distances give angles that the model has never seen. Position interpolation divides all positions by the extension factor. All angles are then known, but neighbours become hard to separate. NTK-aware scaling raises the base, so that fast planes stay and slow ones are interpolated, but some planes in between still leave their range. YaRN decides plane by plane from the number of turns and also sharpens the attention. All of them profit from fine-tuning on long texts.

**"Does ALiBi solve long context?"** It avoids the explosion of the perplexity beyond the trained length, because its linear penalty continues in a predictable way. But the penalty means that distant tokens get little weight unless they match very well, and heads with steep slopes act like short windows. A stable perplexity does not show that distant information is used.

**"What limits long-context performance?"** Five things that should be tested separately. Unknown positions, attention work that grows with the square of the length, a cache that grows linearly, competition from other tokens in the softmax together with weak use of the middle, and a lack of training texts with long dependencies.

**"With RoPE, do you cache keys before or after the rotation?"** *(Reported: Amazon, PracHub, 2026, in our wording.)* Usually after. A key is turned once by its own position, and this never changes, so the work is not repeated at each step. The new query must use its position in the full sequence, not its index in the current call. Cache unrotated keys if the positions will change later: with dynamic scaling, with a streaming cache that counts positions inside the window, or when stored documents are put together in a new order.

**"What breaks if you drop the oldest tokens from the cache?"** *(Reported: OpenAI, PracHub, 2026, as part of a question on KV caches, in our wording.)* Two things besides the lost content. Models trained with full attention put much weight on the first tokens as sinks. When these disappear, the weight moves to other tokens and the output can break down. So keep a few first tokens and a recent window. And the positions must stay consistent: either the count goes on, or all keys and queries are turned back together.

**"Attention is quadratic. What would you change to handle much longer texts?"** *(Reported: ByteDance, PracHub, 2025, in our wording.)* First ask what limits the system: memory, prefill time or quality. Sliding windows in most layers with a few global ones reduce cache and work. Grouped-query or latent attention shrinks each cache entry. Exact kernels such as FlashAttention save memory but not operations. Linear attention has a state of fixed size and loses exact recall. And often the better answer is to retrieve the right passages and keep the text short.

## Hard interview questions with worked answers

Long-context work is an active area at every laboratory that trains large models, and interviewers use positional encodings to test whether a candidate can reason about frequencies, extrapolation and memory at the same time. Try each question before you read the answer.

**Q1 (math). "With RoPE base 10,000 and head dimension 128, what range of wavelengths do the rotation frequencies cover?"**

*Set up.* Pair $c$ turns by $\theta_c=b^{-2c/d}$ radians per position, for $c=0,\dots,d/2-1$. A full turn takes $2\pi/\theta_c=2\pi b^{2c/d}$ positions.

*Numbers.* The fastest pair has the wavelength $2\pi\approx6.3$ tokens. The slowest has $c=63$ and $2\pi\times10{,}000^{126/128}\approx54{,}000$ tokens.

*Meaning.* Pairs whose wavelength is longer than the training text never complete a turn in training. Longer test texts bring them to angles that the model has never seen, which is the core of the extrapolation problem. This motivates larger bases. With 500,000, as in Llama 3, the slowest wavelength is about 2.6 million tokens. It also motivates the rules of NTK-aware scaling and YaRN, which slow down the slow pairs and leave the fast ones, which carry the local order, as they are.

**Q2 (math). "Show that for sinusoidal position encodings, the encoding of position p + k is a linear function of the encoding of p."**

*One frequency.* The encoding contains the pair $(\sin\omega p,\cos\omega p)$. By the addition formulas, $\sin\omega(p+k)=\sin\omega p\cos\omega k+\cos\omega p\sin\omega k$ and $\cos\omega(p+k)=\cos\omega p\cos\omega k-\sin\omega p\sin\omega k$. So the pair at $p+k$ is the pair at $p$ multiplied by a rotation matrix with the entries $\cos\omega k$ and $\pm\sin\omega k$, which do not contain $p$.

*All frequencies.* Put these 2 by 2 blocks along the diagonal of a matrix $M_k$. Then $\mathrm{PE}(p+k)=M_k\thinspace\mathrm{PE}(p)$ for every $p$.

*What follows.* Vaswani et al. gave this as the reason why a model could learn to attend by relative position. RoPE puts the same rotation directly into the score, so that it depends only on the distance, instead of adding the encoding to the input and hoping that the network learns to use the rotation.

**Q3 (depth). "Can a causal decoder learn positions with no positional encoding at all?"**

*Yes, through the mask.* A query at position $t$ sees exactly $t$ tokens. A head that attends uniformly and reads a value that is 1 only for the first token returns $1/t$. Later layers can calculate with this number.

*Evidence.* Kazemnejad et al. (2023) found that decoders without positions generalized to longer inputs better than those with learned, rotary, ALiBi or T5 positions on their tasks. An encoder without a mask has no such signal. It is fully permutation-equivariant and needs explicit positions.

*Limits.* The code becomes coarse for late positions (Q13), and such models are harder to train. In practice, positions are dropped in some layers of mixed designs, in combination with RoPE layers, sliding windows or recurrent layers that carry the order.

**Q4 (math). "How large is the KV cache for a 128K-token context with a LLaMA-2-70B-like model, and what follows from that?"**

*Per token.* The model has 80 layers, 8 key-value heads and $d=128$. It stores a key and a value: 2·80·8·128 = 163,840 numbers, or 320 KiB in bfloat16.

*Per sequence.* For 131,072 tokens this is 40 GiB. That is half the memory of an 80 GB accelerator for one user, in addition to the 140 GB for the weights.

*Consequences.* Long contexts limit the batch size and therefore the throughput, since each decoding step must read the whole cache. Prefill is limited by computation, which grows quadratically in the attention part. Serving needs many devices, or smaller caches (quantized entries, latent attention, sliding-window layers, eviction), or sharing of common prefixes when many requests use the same document (Chapter 44).

**Q5 (depth). "Mistral 7B uses sliding-window attention with a window of 4,096 and 32 layers. What is its effective context?"**

*Theoretical reach.* In one layer a token reads about 4,096 positions. Each further layer adds one window, so after 32 layers the reach is about 131,000 tokens. Exactly, it is 1 + 32·4,095 = 131,041 if the window includes the token itself.

*Memory.* The cache holds only the last 4,096 positions per layer, in a rolling buffer. Its size stays constant when the text grows. Sliding-window layers bound the growth of the cache.

*Usable reach.* It is much smaller. Information from several windows back must survive a handover in each layer, as the effective receptive field of a CNN is smaller than the nominal one (Chapter 14). Precise retrieval of a detail 100,000 tokens back is unlikely. Many later models therefore mix sliding-window layers with a few full-attention layers.

**Q6 (depth). "Your model passes a needle-in-a-haystack test at 128K tokens. Does that mean it handles long contexts?"**

*No.* The basic test hides one distinctive sentence in unrelated filler and asks for it. An attention head can solve it by matching words.

*What it leaves out.* Real tasks require several items, their combination, tracking of a state through a document, or noticing that the answer is absent. RULER tests such tasks, and most models with perfect needle scores drop far before their nominal length. NoLiMa removes the common words of question and needle, and most models drop too. Quality also degrades in the middle of long contexts: Liu et al. found the best accuracy when the relevant passage stands at the start or the end.

*A better evaluation* uses the actual task, controls the place of the evidence, adds distractors that resemble the target, reports intervals, and compares with a system that retrieves passages first.

**Q7 (math). "Why do learned absolute position embeddings not extrapolate, and why does RoPE extrapolate somewhat better but still poorly?"**

*Learned table.* Position 5,000 has no vector if training stopped at 4,096. The model cannot be run without inventing one.

*RoPE.* It has a formula for every position, and the score depends only on distances. All distances up to the training length are known. Two tokens that are close to each other get a familiar score, even at position one million. But distances above the training length give new angles in the slow planes, and the scores there are unpredictable. Chen et al. report perplexities above 1,000 when a Llama model is simply run on longer text.

*Repairs.* Interpolation divides the positions, at the cost of local resolution, and needs a short fine-tuning. NTK-aware scaling raises the base, so that slow planes are interpolated more than fast ones. YaRN treats each plane by its number of turns and adjusts the temperature. ALiBi's linear penalty extrapolates in perplexity, but it limits attention to nearby text unless a distant match is strong.

**Q8 (debugging). "After extending context, a RoPE model degrades on long inputs only when the position computations run in bfloat16. Why?"**

*The size of the angle.* The fastest plane turns by one radian per position, so at position 50,000 its angle is 50,000 radians. Only the remainder modulo $2\pi$ matters.

*The format.* Bfloat16 has 8 significant bits, so near 50,000 its numbers are 256 apart. In float16 they are 32 apart. The angle 50,000.7 is stored as 49,920 in bfloat16 and as 50,016 in float16, and the cosines are wrong by 0.37 and 0.90. In float32 the error is about 0.001 and grows with the position. Even the position numbers are not exact above 256 in bfloat16 (Chapter 6).

*The repair.* Calculate positions, angles, sines and cosines in float32, or in float64 for very long texts, and convert only the result. The bug passes all short tests. This is why a long-context test must run the real numerical path.

**Q9 (breadth). "Compare T5's relative position bias, ALiBi, and RoPE."**

*T5* adds a learned number to each score. Small distances have their own number, larger ones share logarithmic buckets, and everything beyond the maximum shares the last one. Each head has its own table, and all layers use the same one. It extends to any length, but the bias must be added to the score matrix, which is awkward for fused attention kernels.

*ALiBi* subtracts a fixed penalty that is proportional to the distance, with one slope per head. It has no parameters and extrapolates in perplexity, and it favours near tokens.

*RoPE* turns queries and keys. The distance appears inside the dot product, no term is added to the score matrix, and every attention kernel can be used. It became the default for decoder language models, together with the methods of Q7 for longer texts.

The following older program checks the numbers of Q1 to Q8.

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

**Q10 (math). "How does YaRN rescale a rotary frequency, and what trade-off does it make?"**

*Turns.* Let $L$ be the training length and $s$ the extension factor. Pair $c$ makes $r_c=L\theta_c/(2\pi)$ turns in training.

*Rule.* The new speed is a mixture, $`\theta'_c=(1-\gamma)\theta_c/s+\gamma\theta_c`$, where $\gamma$ rises from 0 at the lower threshold of turns to 1 at the upper one. For few turns the angles stay in the trained range. For many turns the step between neighbours stays as it was.

*Trade-off.* Uniform interpolation blurs neighbours even for the fastest pair. Changing only the base keeps the fastest pair, but lets 17 of 18 slow pairs leave their range in our example with $s=8$. YaRN avoids both, at the price of two thresholds that must fit the model. It also multiplies the scores by $(0.1\ln s+1)^2$, a factor fitted to Llama models.

*What experts add.* The released program ramps over the pair number and not over the turns, so two implementations with the same thresholds can differ. And if the training length is short, no pair may reach 32 turns, and the default thresholds then leave nothing untouched.

**Q11 (depth). "Why do long-context models use RoPE bases of 500,000 or more?"**

*First reason.* Slower planes complete fewer turns, and more of them stay close to angles that a longer text would also use.

*Second reason.* Men et al. (2024) compare the expected score of a similar key with that of a random one at distance $m$. The difference is proportional to $B_m=\sum_c\cos(m\theta_c)$, which must not become negative up to the desired length. For head width 128 this requires a base of about 27,000 for 4K tokens, 640,000 for 32K and 7.8 million for 128K. Our program reproduces the first two within 7 percent. With base 10,000 the sum becomes negative at distance 1,707.

*Judgment.* The bound concerns one layer and random vectors. Released models violate it and work. But the paper also reports that a small base can give low perplexity together with failing retrieval, so check with retrieval tests.

**Q12 (depth). "Does RoPE help because attention decays with distance?"**

Probably not. For fixed vectors in one plane the score is a cosine and returns to its maximum. With many planes, the score of a vector with itself falls to random values of size about $1/\sqrt d$ and stays there. Barbero et al. (2024) found that Gemma 7B uses its fastest planes for heads that read a fixed place, such as the previous token. Most of the norm of queries and keys lies in the slowest planes, which work almost like channels without position. When these were not rotated at all (p-RoPE), the perplexity stayed the same or improved slightly in their experiments. Partial rotation is also used for practical reasons, as in latent attention, or in Qwen3-Next with 64 of 256 coordinates.

**Q13 (depth). "A NoPE model generalises well on short algorithmic tasks but degrades on long documents. Why?"**

*The signal.* Uniform attention to a first-token indicator gives $1/t$. The neighbours $1/t$ and $1/(t+1)$ differ relatively by about $1/t$, and this soon falls below the precision of the activations. In our program they become equal at $t=190$ in bf16 and $t=1{,}464$ in float16. So late positions are ordered only coarsely.

*A second effect.* Attention without any preference for near tokens has all earlier tokens as rivals, so dilution acts fully.

*What to do.* Combine NoPE layers with layers that carry the local order, for example windows with RoPE or recurrent layers, and test tasks that depend on order at the target length.

**Q14 (design). "Design the attention layout of a model that must serve 128K contexts within a fixed memory budget."**

*Start with the formula.* With a share $f$ of global layers and a window $w$, the cache is $f+(1-f)w/S$ of that of a global model. Five local layers with window 1,024 per global layer give 0.17 at 128K.

*Then the size of an entry.* Use grouped-query or latent attention in the global layers (Chapter 18), and a lower-precision cache if tests allow it.

*Then positions.* A base of 10,000 is enough for windows of 1,024. The global layers need a large base, such as 1,000,000, or no positions at all if the local layers carry the order. Extend at the end with interpolation or YaRN and train on long documents.

*Then validation.* Use tests of the RULER type that separate retrieval, chains and counting. A single needle passes even if the path for distant information is too narrow for several facts.

**Q15 (debugging). "Your 128K model scores 100 percent on needle-in-a-haystack and 40 percent on a multi-key retrieval task at the same length. What do you conclude?"**

*Conclude little at first.* The model can find a single needle in this test. The two numbers do not say whether the harder task fails because of positions, competing keys, too few global layers, or missing practice in training.

*Experiments.* Keep the place of the evidence and add distractors. Then keep the number of keys and move the evidence. A drop in the first series suggests competition between keys. A drop in the second points to a position effect or a window. Several causes can act together, so also compare variants that change one suspect at a time, for example a sharper temperature or a different base.

### More questions, with recent results

**Q16 (math). "Prove that a linear, position-dependent map of queries and keys whose scores depend only on the distance must be RoPE."**

*Requirement.* $A_i^\top A_j=G_{j-i}$ for all positions, and $A_0=I$.

*Step 1.* $i=0$ gives $G_j=A_j$. *Step 2.* $i=j$ gives $A_i^\top A_i=I$, so each $A_i$ is orthogonal. *Step 3.* From $A_i^\top A_j=A_{j-i}$ follows $A_j=A_iA_{j-i}$, so $A_j=A_1^j$.

*Structure.* Every orthogonal matrix has the form $A_1=UBU^\top$, where $U$ is orthogonal and $B$ consists of 2 by 2 rotations and entries $\pm1$ on the diagonal. Then $A_j=UB^jU^\top$, and the score is $(U^\top q)^\top B^{j-i}(U^\top k)$. The matrix $U^\top$ can be merged into $W_Q$ and $W_K$.

*Precise statement.* So the solution is RoPE with some choice of speeds, where some coordinates may stay fixed (speed zero) or flip their sign at each step. Two assumptions were used. The map is linear: additive biases such as ALiBi satisfy the relative requirement too, but they are not of this form. And queries and keys use the same matrices: with $\zeta^iA_i$ for queries and $\zeta^{-j}A_j$ for keys, as in xPos, the score has an additional factor $\zeta^{i-j}$ and is still relative.

**Q17 (calculation). "You extend a model from 8K to 128K tokens. By what factor must the logits grow so that a key with half of the weight keeps it?"**

*Gap.* Half of the weight against $n$ equal rivals means $e^\Delta=n$, so $\Delta=\ln8{,}192=9.01$ before and $\ln131{,}072=11.78$ after. The factor is 11.78/9.01 = 1.31.

*Compare.* YaRN with $s=16$ gives $(0.1\ln16+1)^2=1.63$. It corresponds to a key with a gap of about 4.4 points, which has little weight against 8,000 equal rivals, or to a head with fewer effective rivals. A key with a gap of 20 points needs only 1 + 2.77/20 = 1.14.

*Conclusion.* No single factor is right for all heads. A learned factor per head, or $\sigma\ln n$ as in scalable softmax, is more flexible.

**Q18 (implementation). "Implement RoPE. How do you test it?"** *(Reported in similar form as “implement and explain positional encoding”, PracHub, in our wording.)*

*Code.* Calculate the speeds $b^{-2c/d}$ in float32 or better, multiply by the positions, take cosines and sines, and turn the pairs, as in the first function of our program in the RoPE section. Accept positions as an argument. Do not create them inside from the length.

*Tests.* Position 0 leaves the vectors unchanged. Lengths are preserved. Scores do not change when all positions are shifted by the same number, for different $q$ and $k$. The result equals multiplication by explicit rotation matrices. Decoding token by token with a cache equals the full calculation. A left-padded prompt gives the same output as the prompt alone. And scores agree with a reference implementation at positions other than 0, which reveals a wrong layout.

**Q19 (depth). "Why did zero-shot interpolation make your small model worse than doing nothing, although all angles were in range?"**

Position interpolation divides the angle between neighbours. A head that finds the previous token through the fast planes then points several tokens back. In our experiment the task needs exactly such a head, and the accuracy at twice the length fell from 0.59 to 0.12. Methods that leave the fast planes alone reached 0.74 and 0.80. The angle range is one condition and the local resolution is another. After fine-tuning on long lists all variants solved the task, so a statement about zero-shot use does not transfer to a trained model.

**Q20 (systems). "A server uses dynamic NTK scaling and prefix caching. Users report wrong answers in long conversations. What happens?"**

*Cause.* The speeds depend on the current length. Keys that were stored when the text was short were turned with other speeds than the new queries. The angle between them does not correspond to any distance. With shared prefixes it is worse: one request may store a prefix at a short length and another reads it at a long one.

*Test.* Run the same conversation with the cache and with full recalculation, and look for the length at which the results separate. It should be the length where the scaling starts.

*Repairs.* Fix the scale for each request before the prefill, and make it part of the key of the prefix cache. Or store unrotated keys. Or rebuild the cache when the scale changes in a few large steps.

**Q21 (depth). "Global tokens connect everything in two steps in Longformer. Would you use them in a causal language model?"**

Not at the start of the text. In a causal model the first tokens cannot read later ones, so they cannot collect anything. In our count, 2 global tokens in front of the text enlarged the reach per layer only by the 2 tokens themselves. A causal hub must come after the text that it summarizes, for example a special token at the end of each segment that later tokens may read. A few full-attention layers, or random and strided links to the past, also give short paths. In an encoder such as Longformer, tokens read in both directions, and the hub works.

**Q22 (evaluation). "Two context-extension methods give perplexities of 7.32 and 7.35 on long documents. Which one do you ship?"**

*Not decided by this.* The difference is 0.4 percent. If one percent of the tokens depend on distant text, a loss that differs by 0.4 nats on these tokens would produce it, and so would tiny changes on all the others.

*What to measure.* The loss on key tokens, meaning those whose prediction improves with the long context. Retrieval with similar distractors over a grid of lengths and places, with intervals. Tasks with several facts. Short tasks, to see whether something was lost. Then speed and memory, and whether the scale depends on the length, since this complicates caching.

*Uncertainty.* Use the same documents for both methods and compare the differences per document, for example with a bootstrap over documents, not over tokens.

## Exercises

The first nine exercises repeat the main ideas. The others go from easy to hard. The hand calculations are checked by a program at the end.

**Exercise 17.1.** Show that $\mathrm{PE}(p)^\top\mathrm{PE}(p+k)=\sum_j\cos(\omega_jk)$.

*Solution.* The pair with frequency $\omega$ contributes $\sin(\omega p)\sin(\omega(p+k))+\cos(\omega p)\cos(\omega(p+k))$. By the formula $\cos(a-b)=\cos a\cos b+\sin a\sin b$ this is $\cos(\omega k)$. The sum over the pairs gives the claim.

**Exercise 17.2.** For RoPE with head dimension 128 and base 10,000, how many frequency pairs complete at least one rotation within 8,192 positions?

*Solution.* Pair $c$ completes $8192\cdot10000^{-2c/128}/(2\pi)$ turns. This is at least 1 when $10000^{2c/128}\le8192/2\pi\approx1304$. Taking logarithms, $c\le64\cdot\ln1304/\ln10000\approx49.8$. These are the pairs 0 to 49, so 50 of 64.

**Exercise 17.3.** Verify that the NTK-aware base $b'=bs^{d/(d-2)}$ leaves the highest frequency unchanged and divides the lowest by $s$.

*Solution.* The highest frequency is $b'^0=1$. The lowest is $b'^{-(d-2)/d}=b^{-(d-2)/d}\cdot s^{-1}$, because the exponents $d/(d-2)$ and $(d-2)/d$ cancel.

**Exercise 17.4.** A batched generation server left-pads prompts and uses column indices as positions. Two identical prompts in different batches give different outputs. Explain and fix. Does it matter which position method is used?

*Solution.* The same prompt gets different absolute positions, depending on how much padding stands before it. With learned or sinusoidal absolute positions this changes the token vectors and the output. With pure RoPE or ALiBi all distances are the same, so a common shift changes only the rounding. A clear difference with RoPE points to another error: prompt and generated tokens use different countings, the padding is not masked, or the scaling depends on the largest position number. The fix is to calculate the positions from the attention mask (running sum minus one) and pass them explicitly.

**Exercise 17.5.** Transformer-XL with 16 layers and segment length 512: what is the maximum dependency length, and what memory does the cache add per sequence for width 1,024 in fp16?

*Solution.* About 16·512 = 8,192 tokens. The cache stores one segment of hidden states per layer: 16·512·1,024·2 bytes = 16 MiB.

**Exercise 17.6.** For $d=128$, $b=10{,}000$ and $L=4{,}096$, which pair index is the first whose wavelength exceeds the training length?

*Solution.* $\lambda_c=2\pi\cdot10^{4\cdot2c/128}>4096$ requires $2c/128>\log_{10}(4096/2\pi)/4\approx0.7036$, so $c>45.03$. The first is pair 46, and the pairs 46 to 63 are the 18 partially trained ones.

**Exercise 17.7.** Under YaRN with $\alpha=1$, $\beta=32$, a pair completes 8 turns in training. By what factor is its frequency divided for $s=8$?

*Solution.* $\gamma=(8-1)/31=0.226$. The new speed is (0.774/8 + 0.226) = 0.323 times the old one, a division by about 3.1.

**Exercise 17.8.** Compute YaRN's logit multiplier for $s=4$ and $s=32$.

*Solution.* $(0.1\ln4+1)^2=1.296$ and $(0.1\ln32+1)^2=1.813$.

**Exercise 17.9.** A model has 48 layers, of which every fourth is global, and the rest use a 4,096-token window. What fraction of an all-global cache does it need at 32K and at 1M tokens?

*Solution.* $f=0.25$. At 32,768 tokens: 0.25 + 0.75·4,096/32,768 = 0.344. At 1,048,576 tokens: 0.25 + 0.75·4,096/1,048,576 = 0.253. At long lengths the global layers dominate.

### Warm-up

**Exercise 17.10.** Attention without mask and positions processes “the cat saw the dog”. What can you say about the outputs at the two places of “the”?

*Solution.* They are equal, in every layer. Both have the same input vector, so the same query, and they see the same keys. Without positions, two copies of a token cannot be told apart. With a causal mask the outputs differ, because the first “the” sees only itself.

**Exercise 17.11.** Calculate the sinusoidal encodings of the positions 0 and 10 for $D=4$. Which pair separates 0 and 10 better?

*Solution.* Position 0 gives (0, 1, 0, 1). Position 10 gives (sin 10, cos 10, sin 0.1, cos 0.1) = (−0.544, −0.839, 0.0998, 0.995). The first pair has moved by 1.92 on the circle, the second by 0.10. The distance between two points of the unit circle at the angle $\phi$ is $2|\sin(\phi/2)|$.

**Exercise 17.12.** Shaw attention with $K=4$ is used on 10 tokens. How many different offset vectors are used for keys in a causal model, and which offsets share one?

*Solution.* The offsets go from 0 to −9. After clipping there are 0, −1, −2, −3 and −4, so 5 vectors. The offsets −4 to −9 share the last one. The vectors for positive offsets are never used.

**Exercise 17.13.** Find the T5 buckets (causal, 32 buckets, farthest distance 128) of the distances 7, 16, 20, 64 and 1,000.

*Solution.* 7 is below 16 and has its own bucket 7. For 16 the logarithm is 0: bucket 16. For 20: 16·ln(1.25)/ln 8 = 1.72, bucket 17. For 64: 16·ln 4/ln 8 = 10.67, bucket 26. For 1,000 the formula exceeds the table: bucket 31.

**Exercise 17.14.** An ALiBi head has the slope 1/16. How much must the content score of a key at distance 200 exceed that of a key at distance 8 to get the same weight?

*Solution.* The penalties are 12.5 and 0.5. The content score must be 12 points higher.

**Exercise 17.15.** Turn (3, 4) by 90 degrees, first with the matrix and then with a complex number. Which quantity is preserved?

*Solution.* The matrix has the rows (0, −1) and (1, 0), and the result is (−4, 3). The complex number is 3 + 4i, and multiplying by i gives 3i − 4, the same point. The length 5 is preserved.

**Exercise 17.16.** Give the position numbers for the attention mask rows 0 0 0 1 1 and 1 1 0 0 0 (right padding).

*Solution.* Running sums minus one: −1, −1, −1, 0, 1 and 0, 1, 1, 1, 1. After limiting to at least 0: 0, 0, 0, 0, 1 and 0, 1, 1, 1, 1. The numbers of the padding tokens have no meaning and must be masked.

**Exercise 17.17.** A RoPE model has head width 64 and base 100. What are the fastest and slowest wavelengths, and why is this base bad for text?

*Solution.* The fastest is always 6.28. The slowest is $2\pi\cdot100^{62/64}=544$. Beyond a few hundred tokens every plane has completed a turn, and no plane gives a coarse, unique position. In small images, where rows have at most a few dozen patches, such a base is reasonable: the vision part of Gemma 4 uses the base 100.

### Calculations and derivations

**Exercise 17.18.** In one plane, $q=(1,0)$ and $k=(0,1)$ before the rotation, and $\theta=\pi/2$. For which distances $i-j$ is the score maximal?

*Solution.* Before the rotation the key is already a quarter turn ahead of the query. At position $j$ it has the angle of $j+1$ quarter turns, and the query at position $i$ that of $i$ quarter turns. The angle between them is $j+1-i$ quarter turns. The score is maximal, 1, when $i-j=1$, 5, 9 and so on. This head finds the previous token, and it confuses it with the fifth token back, which other planes must exclude.

**Exercise 17.19.** Show that the attention output of a RoPE layer does not change when all positions are shifted, but does change if the values are rotated by their positions as well.

*Solution.* The weights depend on the scores only, and these depend on distances. The output is the weighted sum of unrotated values and stays the same. With rotated values, the output is $\sum_ja_{ij}R_jv_j$. After a shift by $a$ it is $\sum_ja_{ij}R_{j+a}v_j=R_a\sum_ja_{ij}R_jv_j$, the old output turned by $a$. The next layer receives another vector. Turning the output back by the query's position, $R_{-i}$, would repair it.

**Exercise 17.20.** Use the small head ($d=8$, base 10,000) with $L=1{,}000$ and $s=16$. Calculate the factors of the four speeds for interpolation, the NTK-aware base, and YaRN's formula with thresholds 1 and 32.

*Solution.* Interpolation: 0.0625 for all. NTK-aware: $16^{-c/3}$ gives 1, 0.397, 0.157 and 0.0625. YaRN: the ramp values are 1, 0.481, 0.0191 and 0, so the factors are 1, 0.519/16 + 0.481 = 0.513, 0.981/16 + 0.0191 = 0.0804 and 0.0625.

**Exercise 17.21.** After interpolation with factor $s$, a previous-token head that was trained at the angle $\theta$ per step looks for the angle $\theta$. Where does it find it? What does this say about fine-tuning?

*Solution.* The angle per position is now $\theta/s$, so $\theta$ is reached $s$ positions back. For $s=8$ the head reads the eighth token back. Fine-tuning must teach the head to look for $\theta/s$, which means a change of $W_Q$ or $W_K$ by a small rotation in the fast planes. This is easy to learn, and explains why few steps suffice.

**Exercise 17.22.** A key has a gap of 8 over its rivals. What weight does it get against 1,000, 30,000 and 1 million rivals? Which gap keeps the weight 0.75 for a million?

*Solution.* $e^8=2981$. The weights are 2981/3981 = 0.749, 2981/32,981 = 0.090 and 0.0030. For 0.75: $\Delta=\ln10^6+\ln3=13.82+1.10=14.91$.

**Exercise 17.23.** For scalable softmax with all rivals at the score $M$, calculate the weight of the useful key for $n=10{,}000$ and $\sigma\Delta=0.5$, 1 and 1.5.

*Solution.* The weight is $1/(1+(n-1)n^{-\sigma\Delta})$. For 0.5: $n^{-0.5}=0.01$, so 1/(1 + 99.99) = 0.0099. For 1: 1/(1 + 0.9999) = 0.500. For 1.5: $n^{-1.5}=10^{-6}$, so 1/1.01 = 0.990.

**Exercise 17.24.** Derive the number of pairs that a layer computes for $S$ tokens with (a) full causal attention, (b) a causal window of $w$. Evaluate for $S=8{,}192$ and $w=512$.

*Solution.* (a) Token $i$, counted from 1, reads $i$ tokens: $S(S+1)/2=33{,}558{,}528$. (b) The first $w$ tokens read $w(w+1)/2$ together, and the other $S-w$ read $w$ each: 131,328 + 7,680·512 = 4,063,488. The ratio is 0.121.

**Exercise 17.25.** A strided pattern reads every $g$-th token and a local one reads $w$ tokens. Why must $g\le w$ hold for the pair of layers to reach everything? Which $w=g$ minimizes the number of keys per token for $S$ tokens?

*Solution.* After the local layer, a token represents itself and the $w-1$ tokens before it. The strided layer reads representatives that are $g$ apart. Their blocks cover everything only if they leave no gaps, $g\le w$. The number of keys is $w+S/w$. Its derivative $1-S/w^2$ is zero at $w=\sqrt S$, which gives $2\sqrt S$ keys.

**Exercise 17.26.** Patches carry two-dimensional RoPE with one row plane (30 degrees per row) and one column plane (30 degrees per column), and $q=k=(1,0,1,0)$. Calculate the score for the offsets (0, 0), (0, 3), (3, 3) and (6, 6). Can the head distinguish the offset (1, 2) from (2, 1)?

*Solution.* The sum of the two cosines: 2, 1 + 0 = 1, 0 + 0 = 0, and −1 − 1 = −2. The offsets (1, 2) and (2, 1) both give 0.866 + 0.5 = 1.366, so this head cannot distinguish them. With different lengths in the two planes, or several speeds, it could.

### Code and diagnosis

**Exercise 17.27.** This code creates RoPE angles during decoding with a cache: `angle = torch.arange(x.shape[1])[:, None] * speeds`. The model answers well for one token and then writes nonsense. Why?

*Solution.* With a cache, each call contains one new token, so `x.shape[1]` is 1 and the position is always 0. The queries of all generated tokens stand at position 0, and their keys too. The number of tokens in the cache must be added, or better, positions must be passed as an argument.

**Exercise 17.28.** After porting a checkpoint, the outputs agree with the reference for a prompt with one token and differ for longer prompts. What do you suspect first?

*Solution.* The layout of the RoPE planes. At position 0 all rotations are the identity, so the error is invisible for one token. Compare the scores of one head at positions 1 and 5. Other candidates are a different base, an ignored scaling rule, and positions that start at 1.

**Exercise 17.29.** A team sets `max_position_embeddings` from 8,192 to 65,536 in the configuration of a RoPE model and changes nothing else. The program runs. What will they see, and what should they do?

*Solution.* The field only permits longer inputs. Beyond 8,192 tokens the slow planes produce new angles and the scores there are arbitrary. One expects rising loss and failing retrieval at long distances, with unchanged results on short texts. They should choose a scaling rule that fits the training length, train on long documents, and test short and long tasks.

**Exercise 17.30.** A streaming service keeps the last 4,096 tokens and removes the oldest one at each step. After 4,097 tokens the output collapses suddenly. Explain, and describe a test that separates two possible causes.

*Solution.* The first cause is the loss of the attention sink: at token 4,097 the first token disappears. The second is an error in the positions, for example a query that stops at 4,095 while the keys keep their old rotations. Test: calculate the last step on the *full* text without a cache, and let the mask hide the removed token. This contains no cache handling. If the result is bad as well, the sink is missing. If it is good, the cache handling is wrong. Then keep the first four tokens and repeat. (Processing only the shortened text from scratch would not be a fair test: its new first token would become a sink itself.)

**Exercise 17.31.** A colleague shows that a new positional method has 100 percent needle accuracy at 128K, with 20 trials per length, against 95 percent for the old one. What do you answer?

*Solution.* 20 of 20 has a 95 percent Wilson interval from 0.84 to 1.00, and 19 of 20 from 0.76 to 0.99. The intervals overlap almost completely, so nothing has been shown. Ask for more trials, the same prompts for both methods, similar distractors, several depths, tasks beyond copying, and results on short texts.

### Harder questions

**Exercise 17.32.** Prove that one causal attention layer without positions gives the last token the same output for every order of the earlier tokens, and explain why this fails for two layers.

*Solution.* In the first layer the last token's query is fixed by its content. It reads the set of all tokens, and the weighted sum over a set does not depend on its order. In the second layer the last token reads the *outputs* of the first layer. The output of an earlier token depends on which tokens stood before it, so reordering them changes the vectors that are read. The program at the start shows (0.337, 1.663) against (0.375, 1.625).

**Exercise 17.33.** Show that for RoPE with random unit vectors $q=k$ and a very large distance, the variance of the score is $1/d$ if all planes have the same length, and derive the value $2/(d+2)$ for a random direction.

*Solution.* The score is $\sum_cw_c\cos\phi_c$ with shares $w_c$ that sum to 1. For angles that behave like independent uniform ones, the mean is 0 and the variance is $\frac12\sum_cw_c^2$. Equal shares $2/d$ give $\frac12\cdot\frac d2\cdot\frac4{d^2}=\frac1d$. For a random direction, a share is the squared length of two of the $d$ coordinates of a random unit vector. With $m=d/2$ planes, the shares are distributed uniformly over all non-negative numbers with sum 1, and $\mathbb E[w_c^2]=2/(m(m+1))$. So the variance is $\frac12\cdot m\cdot\frac{2}{m(m+1)}=\frac1{m+1}=\frac2{d+2}$. (Taking the angles as independent and uniform is an idealization for very different speeds. The program confirms it for distances around $10^8$ to $10^9$.)

**Exercise 17.34.** ALiBi with slope $m$ and equal content scores is used on an infinitely long past. Calculate the weight of the key at distance $r$, the mean distance, and the effective window. What follows for the slope 1/256?

*Solution.* The weights are proportional to $x^r$ with $x=e^{-m}$. The sum over all $r\ge0$ is $1/(1-x)$, so the weight is $(1-x)x^r$. The mean distance is $x/(1-x)=1/(e^m-1)$, about $1/m$ for small $m$. The share of the first $w$ keys is $1-e^{-mw}$, so 95 percent lie within $3/m$. For $m=1/256$: mean distance 255.5 and 95 percent within 767 tokens. Even the flattest head reads mostly the last 800 tokens when contents are equal. (With 1,000 keys the program gave 235, since the tail is cut.)

**Exercise 17.35.** A model has $\ell$ layers with a causal window $w$ and one full layer. Where would you put the full layer: at the bottom, in the middle or at the top? Argue with the reach and with what the layers can do.

*Solution.* In all three cases every earlier token can reach the last one, because one full layer connects everything directly. At the bottom, the full layer sees raw token vectors without context, so it can match words but not meanings, while all later layers can process what was fetched. At the top, it compares rich vectors but nothing can be done with the result except one MLP. In the middle both are possible to some extent. Tasks with several steps over long distances need several full layers with work in between. This is why released models interleave them, for example one after each five local layers.

**Exercise 17.36.** Design an experiment that tests whether the failure of a RoPE model beyond its training length comes from new angles or from more keys. Use only changes of position numbers and masks.

*Solution.* Take texts of the trained length and spread the position numbers of the evidence and the question, so that the distances are long while the number of keys stays the same. Failure here is caused by the angles. Then take long texts and mask most of the filler, so that the number of visible keys is as in training while the distances are long and natural. Finally compress the position numbers of long texts into the trained range: now the number of keys is new and the angles are old. The loss in each case, compared with the normal long text, separates the two effects and shows whether they add up. Our small experiment used the first manipulation. With 16 tokens at the largest distance the accuracy was 0.52, and with 128 tokens 0.10. A caution: masked filler is itself unusual input for a trained model, so also check that masking harmless tokens in short texts does no damage.

## Check the hand calculations

The program repeats the numbers that were calculated by hand in the text, the answers and the exercises. It stops with an error if one of them is wrong.

```python
from math import ceil, cos, degrees, exp, log, log10, pi, sin, sqrt

def near(x, y, tol=0.006):
    x, y = (v if isinstance(v, (list, tuple)) else [v] for v in (x, y))
    return len(x) == len(y) and all(abs(a - b) <= tol * abs(b) + 1e-9
                                    for a, b in zip(x, y))

deg = lambda a: cos(a * pi / 180)
softmax = lambda s: [exp(x) / sum(map(exp, s)) for x in s]

# Attention without positions, the four terms, sinusoids.
assert near([exp(4), exp(2), exp(4) + exp(2) + 1], [54.60, 7.39, 62.99])
assert near(softmax([4, 2, 0]), [0.867, 0.117, 0.0159], 0.01)
assert 1024 * 768 == 786_432 and (1 * 3, 11 * 13) == (3, 143)
assert near([44 / (2 * pi), 2 * pi * 100], [7.0, 628.3])
assert near([sin(10), cos(10), sin(0.1), cos(0.1)], [-0.544, -0.839, 0.0998, 0.995])
assert near([2 * abs(sin(5)), 2 * sin(0.05)], [1.918, 0.09996])
# Relative methods.
assert near(softmax([log(3), 0]), [0.75, 0.25]) and 0.75 * 2 + 0.25 * 4 == 2.5
def bucket(r):
    return r if r < 16 else min(31, 16 + int(16 * log(r / 16) / log(8)))
assert [bucket(r) for r in (7, 15, 16, 20, 40, 64, 1000)] == [7, 15, 16, 17, 23, 26, 31]
assert near([exp(-9), 16 * log(2.5) / log(8)], [0.000123, 7.05])
assert 200 / 16 - 8 / 16 == 12
# RoPE: one plane, the small head, random directions.
assert near([deg(30 * r) for r in (0, 1, 2, 4, 5, 6, 12)],
            [1, 0.866, 0.5, -0.5, -0.866, -1, 1])
speeds = [10.0**-c for c in range(4)]
score = lambda r: sum(cos(r * w) for w in speeds) / 4
assert near([score(r) for r in (1, 10, 100, 1000, 3142)],
            [0.884, 0.424, 0.390, 0.281, 0.479])
assert near([4 * score(3000), degrees(0.0001 * 80), degrees(0.8)], [-1.83, 0.458, 45.8])
assert near([sqrt(2 / (d + 2)) for d in (32, 128, 512)], [0.243, 0.124, 0.0624])
# Turns, arcs and the rules for longer texts.
turns = [1000 * w / (2 * pi) for w in speeds]
assert near(turns, [159.2, 15.92, 1.592, 0.1592])
assert near([360 * turns[3], 4 * 360 * turns[3], degrees(1), degrees(1) / 4],
            [57.3, 229, 57.3, 14.3])
slowest = 2 * pi * 10_000 ** (126 / 128)
assert near([slowest, 4095 / slowest, 16_000 / slowest], [54_410, 0.0753, 0.294])
assert sum(4096 * 1e4 ** (-c / 64) < 2 * pi for c in range(64)) == 18
assert sum(8192 * 1e4 ** (-c / 64) >= 2 * pi for c in range(64)) == 50
assert near([10_000 * 4 ** (8 / 6)] + [4 ** (c / 3) for c in range(4)],
            [63_496, 1, 1.587, 2.52, 4])
def parts(s, low=1, high=32):
    keep = [min(1, max(0, (t - low) / (high - low))) for t in turns]
    return [(1 - k) / s + k for k in keep]
assert near(parts(4), [1, 0.611, 0.264, 0.25])
assert near(parts(16), [1, 0.513, 0.0804, 0.0625])
assert near([16 ** (-c / 3) for c in range(4)], [1, 0.397, 0.1575, 0.0625])
gamma = 7 / 31
assert near([gamma, (1 - gamma) / 8 + gamma], [0.226, 0.323])
yarn = lambda s: (0.1 * log(s) + 1) ** 2
assert near([yarn(4), yarn(8), yarn(16), yarn(32)], [1.296, 1.459, 1.631, 1.813])
assert near([log(131_072) / log(8192), log(16) / (yarn(16) - 1), 1 + log(16) / 20],
            [1.308, 4.39, 1.139])
assert near([log(8192), log(131_072), exp(5)], [9.01, 11.78, 148.4])
# Costs, dilution, windows, memories.
per_token = 2 * 80 * 8 * 128
assert per_token == 163_840 and per_token * 2 == 320 * 1024
assert near(per_token * 2 * 128_000 / 1e9, 41.9)
assert per_token * 2 * 131_072 == 40 * 2**30
assert near([128_000 / (12 * 4096), log(100), log(900), log(16)], [2.6, 4.6, 6.8, 2.77])
assert near([e / (e + n) for e in [exp(8)] for n in (1e3, 3e4, 1e6)],
            [0.749, 0.0904, 0.00297])
assert near(log(1e6) + log(3), 14.91)
assert near([1 / (1 + 9999 * 1e4**-a) for a in (0.5, 1, 1.5)], [0.0099, 0.5, 0.990])
assert (1 + 32 * 4095, 32 * 4096, 512 + 3 * 512) == (131_041, 131_072, 2048)
assert near([1 / 6 + 5 / 6 / 128, 0.25 + 0.75 / 8, 0.25 + 0.75 / 256],
            [0.173, 0.344, 0.253])
assert 8192 * 8193 // 2 == 33_558_528
assert 512 * 513 // 2 + 7680 * 512 == 4_063_488
assert (128 * 128 + 128, 2 * 128 * 128_000) == (16_512, 32_768_000)
assert near((2 * 12 + 15) / (2 * 3 + 3), 4.33)
sink = [exp(5), exp(1), 1, 1]
assert near([sum(sink), 4 * sink[1] / sum(sink), 4 * sink[1] / sum(sink[1:])],
            [153.1, 0.071, 2.30])
assert 16 * 512 * 1024 * 2 == 16 * 2**20
# Caches, precision, images, evaluation, exercises.
assert near([cos(98 * pi / 3), cos(99 * pi / 3), cos(2 * pi / 3)], [-0.5, -1, -0.5])
assert near([deg(30) + deg(60), deg(60) + deg(180)], [1.366, -0.5])
assert near([0.99 * 2 + 0.01, exp(1.99), exp(2.04), 0.95**8], [1.99, 7.32, 7.69, 0.663])
assert near(100 * log(7.35 / 7.32), 0.409)
assert near(2 * pi * 100 ** (62 / 64), 544) and 701 + 1347 == 2048
assert ceil(64 * log10(4096 / (2 * pi)) / 4) == 46
def wilson(k, n, z=1.96):
    p, w = k / n, z * z / n
    h = z * sqrt(p * (1 - p) / n + w / (4 * n))
    return [(p + w / 2 - h) / (1 + w), (p + w / 2 + h) / (1 + w)]
assert near(wilson(20, 20), [0.84, 1.0]) and near(wilson(19, 20), [0.764, 0.991])
m = 1 / 256
assert near([1 / (exp(m) - 1), log(20) / m, 1 - exp(-3)], [255.5, 767, 0.95])
print("small examples ok")
```

## Fundamentals and follow-up

### Position and order

**Fundamentals.** The tokens A and B have identical content embeddings. If attention sees those embeddings and no position-dependent input or mask, can a query distinguish them by their keys?

**Follow-up.** A rotary position encoding in two dimensions uses a rotation $R_i$ through angle $i\theta$ at position $i$. Show that the dot product of $R_iq$ and $R_jk$ depends on $j-i$.

### Worked solutions

**Fundamentals.** The query sees two keys. The same matrix $W_K$ is applied to equal inputs, so the two keys are equal, and so are the two scores. The softmax gives equal scores equal weights. The query therefore cannot prefer A over B or tell which one came first. It can do so only if something else differs: a position vector in the input, a position-dependent score, a rotation, or a mask that hides one of the two.

**Follow-up.** Here $q$ and $k$ are the vectors before the rotation. The dot product is $(R_iq)^\top(R_jk)=q^\top R_i^\top R_jk$. The transpose of a rotation turns back, so $R_i^\top$ is the rotation through $-i\theta$. Two rotations after each other add their angles, so the matrix in the middle is the rotation through $(j-i)\theta$. The positions enter only through $j-i$.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Deep Learning (Fall 2026)](source:C02); [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes. *Foundations of Large Language Models* ([B09](source:B09)) discusses positional encodings and long-context modelling, and *Dive into Deep Learning* ([B02](source:B02)) implements sinusoidal encodings. These four were not opened again for this edition.

*Added in December 2026.* What was read, and how far. Links to arXiv lead to the abstract. For every paper named here the abstract was read and compared with the sentences of this chapter. Where the text gives more than the abstract, we name the section that was looked up in the full text. No full paper was read from beginning to end, and no experiment of these works was repeated. Works of 2026 are mostly preprints.

**Position methods.** Vaswani et al., ["Attention is all you need"](https://arxiv.org/abs/1706.03762) (2017); Shaw, Uszkoreit and Vaswani, ["Self-attention with relative position representations"](https://arxiv.org/abs/1803.02155) (2018); Raffel et al., [the T5 paper](https://arxiv.org/abs/1910.10683) (2020), whose abstract does not mention the buckets, so the rule was taken from the [source code of the library](https://github.com/huggingface/transformers/blob/main/src/transformers/models/t5/modeling_t5.py); Press, Smith and Lewis, ["Train short, test long"](https://arxiv.org/abs/2108.12409) (2022), with the paragraphs on slopes; Schröder et al., ["When attention goes blind"](https://arxiv.org/abs/2608.03994) (2026), with the section on underflow. For RoPE: Su et al., ["RoFormer"](https://arxiv.org/abs/2104.09864) (2021), with the section on long-term decay; Barbero et al., ["Round and round we go!"](https://arxiv.org/abs/2410.06205) (2024), with the table on p-RoPE; Zilberman and Rosset, ["On the long-range decay of RoPE inner products"](https://arxiv.org/abs/2612.34444) (2026); Khan et al., ["Fractional rotation, full potential?"](https://arxiv.org/abs/2603.11611) (2026); Sun et al., ["A length-extrapolatable transformer"](https://arxiv.org/abs/2212.10554) (2022), with the definition of xPos. The derivation of RoPE from the requirement and the variance calculation are ours. A more general view of position methods as group actions is Zhang et al., ["Group representational position encoding"](https://arxiv.org/abs/2512.07805) (2025). A survey is Li, ["Position encoding in transformers"](https://arxiv.org/abs/2608.10021) (2026).

**Without positions.** Haviv et al., ["Transformer language models without positional encodings still learn positional information"](https://arxiv.org/abs/2203.16634) (2022); Kazemnejad et al., ["The impact of positional encoding on length generalization in transformers"](https://arxiv.org/abs/2305.19466) (2023), with the construction in the appendix; Gelberg et al., [DroPE](https://arxiv.org/abs/2512.12167) (2025); Kimi Team, ["Kimi Linear"](https://arxiv.org/abs/2510.26692) (2025), with the paragraph on positions; Bhatia et al., ["Gordian"](https://arxiv.org/abs/2612.18111) (2026); Dawes et al., ["How local mixing encodes relative position in global NoPE attention"](https://arxiv.org/abs/2609.38109) (2026); Enouen and Galhotra, ["Shifting mechanisms"](https://arxiv.org/abs/2609.38530) (2026); Lévy et al., ["RoPE is dead, long live RoPE"](https://arxiv.org/abs/2609.34556) (2026); Godavarti, ["Content-based addressing for long context"](https://arxiv.org/abs/2609.07314) (2026).

**Longer texts.** Chen et al., ["Extending context window of large language models via positional interpolation"](https://arxiv.org/abs/2306.15595) (2023), with the results on perplexity; Peng et al., ["YaRN"](https://arxiv.org/abs/2309.00071) (2023), with Sections 3.2 to 3.4, compared with the [released program](https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py) and with [`modeling_rope_utils.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_rope_utils.py) of `transformers` (main branch, 25 December 2026); Ding et al., ["LongRoPE"](https://arxiv.org/abs/2402.13753) (2024), with the section on initial tokens; Shang et al., ["LongRoPE2"](https://arxiv.org/abs/2502.20082) (2025); Nakanishi, ["Scalable-softmax is superior for attention"](https://arxiv.org/abs/2501.19399) (2025); Men et al., ["Base of RoPE bounds context length"](https://arxiv.org/abs/2405.14591) (2024), with the table of bounds; Liu, ["Rotary positional embeddings as phase modulation"](https://arxiv.org/abs/2602.10959) (2026); Wu, Du and Peng, ["RoPE at the end of its rope?"](https://arxiv.org/abs/2609.39929) (2026); Tang et al., ["Jet-Long"](https://arxiv.org/abs/2607.07740) (2026); Huo and Li, ["Periodic and harmonic periodic RoPE"](https://arxiv.org/abs/2605.27980) (2026); Zhu et al., ["Native position reindexing for sparse attention"](https://arxiv.org/abs/2611.37952) (2026).

**Configurations,** read as files on 25 December 2026: [Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json), [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json), [DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json), [Kimi K2](https://huggingface.co/moonshotai/Kimi-K2-Instruct/blob/main/config.json), [gpt-oss 120b](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json), [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json), [Phi-3.5 mini](https://huggingface.co/microsoft/Phi-3.5-mini-instruct/blob/main/config.json), [Mistral 7B](https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/main/config.json), [Qwen3-Next](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json), [SmolLM3](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/main/config.json), [GPT-NeoX](https://huggingface.co/EleutherAI/gpt-neox-20b/blob/main/config.json), [Qwen2-VL](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct/blob/main/config.json) and [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/config.json). The files of Llama 3.1, Llama 4 and Gemma 3 were read from copies on the account `unsloth`, because the original pages require a login. From reports: [Llama 3](https://arxiv.org/abs/2407.21783) (2024), the section on long-context pretraining; [Gemma 3](https://arxiv.org/abs/2503.19786) (2025), the sections on architecture and on local and global layers; [gpt-oss](https://arxiv.org/abs/2508.10925) (2025), the paragraph on attention; [Qwen3](https://arxiv.org/abs/2505.09388) (2025), the abstract.

**Windows, sparse patterns, memory.** Child et al., ["Generating long sequences with sparse transformers"](https://arxiv.org/abs/1904.10509) (2019); Beltagy, Peters and Cohan, ["Longformer"](https://arxiv.org/abs/2004.05150) (2020); Zaheer et al., ["Big Bird"](https://arxiv.org/abs/2007.14062) (2020); Jiang et al., ["Mistral 7B"](https://arxiv.org/abs/2310.06825) (2023); Dai et al., ["Transformer-XL"](https://arxiv.org/abs/1901.02860) (2019); Rae et al., ["Compressive transformers"](https://arxiv.org/abs/1911.05507) (2019), with the section on temporal range; Munkhdalai et al., ["Leave no context behind"](https://arxiv.org/abs/2404.07143) (2024), with the equations of the memory; Xiao et al., ["Efficient streaming language models with attention sinks"](https://arxiv.org/abs/2309.17453) (2024), with Table 1 and the paragraphs on positions; Sharma et al., ["Write before you evict"](https://arxiv.org/abs/2612.21479) (2026). On sinks see also Gu et al., ["When attention sink emerges in language models"](https://arxiv.org/abs/2410.10781) (2024).

**Use of long texts.** Liu et al., ["Lost in the middle"](https://arxiv.org/abs/2307.03172) (2024), with the introduction; Wu et al., ["On the emergence of position bias in transformers"](https://arxiv.org/abs/2502.01951) (2025); Behera et al., ["Mixing matters"](https://arxiv.org/abs/2610.31135) (2026); Liu, ["Length is cheap, competition is not"](https://arxiv.org/abs/2611.04169) (2026); Ghaffari et al., ["Context poisoning as extreme-value attention interference"](https://arxiv.org/abs/2609.22101) (2026); Hsieh et al., ["RULER"](https://arxiv.org/abs/2404.06654) (2024); Modarressi et al., ["NoLiMa"](https://arxiv.org/abs/2502.05167) (2025); Yen et al., ["HELMET"](https://arxiv.org/abs/2410.02694) (2024); Bai et al., ["LongBench v2"](https://arxiv.org/abs/2412.15204) (2024); Fang et al., ["What is wrong with perplexity for long-context language modeling?"](https://arxiv.org/abs/2410.23771) (2024).

**Training.** Fu et al., ["Data engineering for scaling language models to 128K context"](https://arxiv.org/abs/2402.10171) (2024); Zhu et al., ["PoSE"](https://arxiv.org/abs/2309.10400) (2023); Ruoss et al., ["Randomized positional encodings"](https://arxiv.org/abs/2305.16843) (2023); Xiong et al., ["Effective long-context scaling of foundation models"](https://arxiv.org/abs/2309.16039) (2023), not used further in the text.

**Precision and caches.** Wang et al., ["When precision meets position"](https://arxiv.org/abs/2411.13476) (2024); Feng, ["Predictable output harmonics when key quantization breaks RoPE shift invariance"](https://arxiv.org/abs/2612.27635) (2026), whose abstract says that part of the raw data is still being audited; Xia et al., ["LazyAttention"](https://arxiv.org/abs/2606.04302) (2026).

**Images and video.** Heo et al., ["Rotary position embedding for vision transformer"](https://arxiv.org/abs/2403.13298) (2024), with the introduction; Wang et al., ["Qwen2-VL"](https://arxiv.org/abs/2409.12191) (2024) and Bai et al., ["Qwen3-VL"](https://arxiv.org/abs/2511.21631) (2025), with their sections on M-RoPE and with the code in `transformers`; Liu et al., ["Disentangling multimodal rotary positional embedding"](https://arxiv.org/abs/2611.13334) (2026); Patil, ["Pair-decoupled rotary position embeddings"](https://arxiv.org/abs/2612.06572) (2026), on repeated coordinates in several images.

The programs of this chapter were run on a CPU with PyTorch 2.8 and NumPy 1.26. The table of the small experiment comes from five seeds, 0 to 4. The program in the text runs seed 0. The results with 50 further steps come from a changed copy of it. Nothing was run on a GPU, and no released language model was run.

The questions marked as reported come from PracHub: [positional encodings and longer contexts, ByteDance](https://prachub.com/interview-questions/transformer-attention-math-multi-head-attention-and-masked-vs-causal-lm-objectives), [attention with a cache, Amazon](https://prachub.com/interview-questions/implement-multi-head-attention-with-a-kv-cache-and-cached-grouped-query-attention), [the KV cache, OpenAI](https://prachub.com/interview-questions/explain-kv-cache-in-transformer-inference), [an interview at Snapchat](https://prachub.com/interview-experiences/snapchat-machine-learning-engineer-interview-experience-ml-fundamentals-transformers-and-a-botched-course-schedule) and [a list for vision transformers](https://prachub.com/resources/vision-transformer-interview-questions-patch-embeddings-token-counts-and-input-resolution). The first four were seen as summaries of the pages, the last one only as a search extract. The wording and the answers are ours. Whether and where these questions were really asked was not verified.
