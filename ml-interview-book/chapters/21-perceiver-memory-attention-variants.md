# Perceiver, memory, and efficient attention variants

A photograph of 224 by 224 pixels has 50,176 pixels. In ordinary self-attention (Chapter 16) each pixel compares itself with every other one, and a single head calculates about 2.5 billion scores for one layer. Now suppose that only 512 learned vectors read the picture. Each of them can still look at every pixel, but the result has 512 rows instead of 50,176, and everything that follows is cheap. The question is whether these rows still contain what the task needs.

This is the pattern of the whole chapter. Attention can be made cheaper in many ways, and each way gives something up. Some methods force the information through a few vectors. Some replace the softmax by a formula that is easier to calculate. Some let each query read only a selection of the keys. Some throw old keys away. For each of them we ask the same three questions. What exactly is calculated instead of full attention? What can no longer be represented or found? And when does this matter in practice?

| Part | The question that it answers |
|---|---|
| Four pixels and two readers | What does a small number of readers keep, and what does it lose? |
| The Perceiver | How does one build a whole network on this idea? |
| Sets and inducing points | How does attention summarize a set without an order? |
| Approximate attention | Low rank, landmarks, kernel features and hashing: what does each assume? |
| Lower bounds | Can any clever algorithm calculate attention in less than quadratic time? |
| Trainable sparse attention | How do current large models choose the tokens that they read? |
| Memory of the context | Associative memories, segments, stored records and retrieved text |
| Memory as parameters | Product keys, memory layers and lookup tables for short word groups |
| Fewer tokens | Pruning, merging, eviction from the cache, and units that are learned from bytes |
| What to use | A comparison, what released models do, and a design example |

These symbols are used throughout. There are $N$ inputs and $M$ latents, with $M$ much smaller than $N$. A latent has the width $D$. One attention head works with vectors of width $d$. A query, a key and a value are $q$, $k_j$ and $v_j$, all written as columns, and $j$ counts the inputs. The matrices $Q$, $K$ and $V$ hold them as rows. Unless we say otherwise, the division by $\sqrt d$ has already been absorbed into the queries, so a score is simply $q^\top k_j$. The logarithm $\ln$ has base $e$. The word *latent* means that the vector stands for something that is not given in the data: it is a slot which the network fills. A few older formulas of this chapter use other letters, and the text says so.

## Four pixels and two readers

### Reading by hand

Take a strip of four pixels with the brightness values 8, 16, 0 and 8. Two latents shall read it. In attention, each latent is a query. Each pixel offers a key, which says what it is, and a value, which is what it passes on.

Let the keys say on which side the pixel lies. The two pixels on the left have the key (1, 0), the two on the right have (0, 1). The values are the brightnesses. The first latent has the query (ln 3, 0), so it is interested in the left side. The second has (0, ln 3).

For the first latent the four scores are the dot products ln 3, ln 3, 0 and 0. The softmax takes exponentials, which gives 3, 3, 1 and 1, and divides by their sum 8. The weights are 3/8, 3/8, 1/8 and 1/8. The latent collects (3·8 + 3·16 + 1·0 + 1·8)/8 = 80/8 = 10. The second latent has the weights 1/8, 1/8, 3/8 and 3/8 and collects (8 + 16 + 0 + 24)/8 = 6. So the strip (8, 16, 0, 8) has become the two numbers (10, 6): “brighter on the left”.

Three observations follow from this small calculation, and they will come back all the time.

*The order in which the pixels are listed does not matter.* If we shuffle the pixels together with their keys, the sums contain the same terms, and the result is (10, 6) again. If we shuffle the brightness values but leave the keys, the picture has really changed, and so does the result. And if all keys are equal, because nobody told the network where the pixels are, both latents get the plain average 8. Position must be written into the inputs. Attention does not supply it.

*Different pictures can give the same latents.* Take the strip (12, 12, 4, 4). The first latent collects (36 + 36 + 4 + 4)/8 = 10 and the second (12 + 12 + 12 + 12)/8 = 6. This strip is smooth on both sides, the first one was not, and the two latents cannot tell them apart. No later layer, however large, can repair this, because it sees only (10, 6).

*We can say in advance which differences are invisible.* The two strips differ by (4, −4, 4, −4). Moving brightness from the first pixel to the second changes nothing, because both have the same weight in each latent. The same holds for the third and the fourth pixel. With these keys the readers know only the total of each side.

```python
import numpy as np

def softmax(s):
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def read(queries, keys, values):
    """Cross-attention of one head: each query averages all values."""
    weights = softmax(queries @ keys.T)
    return weights, weights @ values

a = np.log(3)
latents = np.array([[a, 0.0], [0.0, a]])
keys = np.array([[1.0, 0], [1, 0], [0, 1], [0, 1]])     # left, left, right, right
strip = np.array([8.0, 16, 0, 8])
P, z = read(latents, keys, strip)
print("weights\n", P)
print("the two latents:", z)

order = [2, 0, 3, 1]
print("pixels in another order:", read(latents, keys[order], strip[order])[1])
print("values moved, keys not :", read(latents, keys, strip[order])[1])
print("all keys equal         :", read(latents, np.ones((4, 2)), strip)[1])

smooth = np.array([12.0, 12, 4, 4])
print("another strip:", smooth, "gives", read(latents, keys, smooth)[1])
print("rank of the weights:", np.linalg.matrix_rank(P), "of", len(strip), "pixels")
for change in ([1, -1, 0, 0], [0, 0, 1, -1]):
    print("invisible change", change, "->", P @ np.array(change))
```

### What is lost, in general

Write the weights of our example as a table with one row per latent:

```math
P=\frac18\begin{pmatrix}3&3&1&1\cr1&1&3&3\end{pmatrix},\qquad z=Pv .
```

Here $v$ is the column of the four values and $z$ the column of the two results. A table with $M$ rows can map onto at most $M$ independent directions. So there are at least $N-M$ independent changes of $v$ that $P$ maps to zero. In the example $N-M=2$, and we have found both: (1, −1, 0, 0) and (0, 0, 1, −1). In the language of linear algebra, the rank of $P$ is at most $M$ and its null space has at least the dimension $N-M$ (Chapter 1).

This argument is exact, but we must read it with care. It holds for *fixed* weights and one number per value. A real layer has three ways to do better. First, each value is a vector with many coordinates, so a latent carries many numbers. Secondly, a layer has several heads. One latent with four heads can point each head at another pixel and store all four brightnesses. In general, $M$ latents with $H$ heads collect $MH$ different averages. And thirdly, the keys may depend on the content. If the brightness is part of the key, a latent can search for “the brightest pixel”, and then the weights themselves tell something about the picture.

So the right question is not whether information is lost. If $N$ is much larger than $MH$, something is lost. The question is whether the network can learn to lose the right things. That depends on whether it knows, at the moment of reading, what will be asked later. We test this with an experiment below.

## The Perceiver

### Cross-attention as a learned compressor

The Perceiver ([Jaegle et al., 2021](https://arxiv.org/abs/2103.03206)) turns the two readers into an architecture. The input is a large array $X$ with $N$ rows. A row can be a pixel, a sample of a sound, a point in space, or a mixture of them. The network has a small array $Z$ with $M$ rows of width $D$, the latents. Their initial values are learned in training and are the same for every input. In the first step, the latents ask and the inputs answer:

```math
Z\leftarrow Z+\mathrm{CrossAttn}\big(Q=ZW_Q,\ K=XW_K,\ V=XW_V\big).
```

This is **cross-attention**: queries and keys come from different arrays. After this step the values of the latents depend on the input. Then a stack of ordinary self-attention blocks works on the latents alone. In these blocks the two readers of our example could compare notes, for example calculate that the left is brighter by 4.

**Complexity example.** Count the scores of one head. The first step needs $MN$ of them, each later layer $M^2$, and the later layers do not depend on $N$ at all. For the photograph with $N$ = 50,176 pixels, $M$ = 512 latents and 24 layers:

| Step | Calculation | Scores |
|---|---|---|
| One cross-attention | 512 · 50,176 | 25.7 million |
| 24 latent layers | 24 · 512 · 512 | 6.3 million |
| Together | | 32.0 million |
| One layer of full self-attention over pixels | 50,176 · 50,176 | 2,518 million |

The whole Perceiver needs about 79 times fewer scores than a *single* full layer over the pixels. The most important point is not the factor but what it depends on. In a Transformer, depth multiplies the quadratic cost. Here depth and input size are separated: one can add latent layers without touching the large input again.

Each score is a dot product of width $d$, and all heads together have the width $D$, so the cross-attention costs about $MND$ multiplications for the scores and the same again for the weighted sums. The keys and values must also be calculated once per input, which costs about $N$ times the input width times $2D$. This last part grows with $N$ even if $M$ is small, and with small $M$ it can be the larger one.

**Reading again.** One look may not be enough. The first latents ask the same questions of every picture, since their start values are fixed. After some processing they know something about the picture and can ask better ones. The Perceiver therefore repeats the cross-attention several times with latent blocks in between, which the authors call *iterative attention*. In our example, a second reading could let the first latent, which now holds “left is bright”, look for the brightest single pixel on the left. The repeated blocks may share their weights. Then the model looks like a recurrent network that reads the same input at every step. For ImageNet the authors shared the weights of all repetitions except the first, because models of this size overfitted without sharing.

### Positional and modality information

The first observation of our example holds for the whole Perceiver: it treats the input as a set. All order in space or time must be written into the rows of the input.

**Why not simply use the coordinate?** One could append the position $x$ of a pixel, a number between −1 and 1. But neighbouring pixels of a wide image then differ by only 2/224, less than one hundredth. A dot product with such keys changes very slowly from pixel to pixel, so a query can hardly pick out one pixel and leave its neighbour. We need coordinates in which small steps are visible.

**Fourier features** provide them. For a list of frequencies $f_1,f_2,\dots$ one appends

```math
\sin(\pi f_bx),\quad\cos(\pi f_bx)\qquad\text{for each }b .
```

Each pair is the hand of a clock. While $x$ moves from −1 to 1, the hand makes $f_b$ full turns. A slow clock says roughly where we are, and a fast clock separates neighbours. This is the idea of sinusoidal positions from Chapter 17, applied to coordinates instead of token numbers.

Try it with our strip. The centres of the four pixels are at $x$ = −0.75, −0.25, 0.25 and 0.75. With $f=1$ the sines are −0.71, −0.71, 0.71 and 0.71. That is exactly the information “left or right” that we used as a key. The cosines are −0.71, 0.71, 0.71 and −0.71, which says “outside or inside”. Together, the two numbers are different for all four pixels.

**Which frequencies?** With $f=2$ the sines are 1, −1, 1 and −1. Neighbours are now as different as possible, and this is the fastest useful clock. With $f=4$ all four pixels get the same values (0, −1), because the hand makes one full turn from each pixel to the next. The highest useful frequency is the one that makes half a turn per pixel. It is called the **Nyquist frequency**. For $\mu$ pixels along the axis it is $\mu/2$, here 4/2 = 2 and for the photograph 112. The Perceiver takes frequencies in equal steps from 1 to $\mu/2$ and also appends $x$ itself. With 64 frequencies and two axes, each pixel gets 2·(2·64 + 1) = 258 extra numbers.

```python
import numpy as np

def fourier(x, freqs, raw=True):
    """Positions x in [-1, 1] -> sin(pi f x), cos(pi f x) for each f, and x itself."""
    angles = np.pi * np.outer(x, freqs)
    parts = [np.sin(angles), np.cos(angles)] + ([x[:, None]] if raw else [])
    return np.concatenate(parts, axis=1)

centres = np.array([-0.75, -0.25, 0.25, 0.75])
print("four pixels, f = 1 (sin, cos)\n", fourier(centres, [1.0], raw=False).round(3))
print("four pixels, f = 2 (sin, cos)\n", fourier(centres, [2.0], raw=False).round(3))
print("four pixels, f = 4 (sin, cos)\n", fourier(centres, [4.0], raw=False).round(3))

n = 224
x = (np.arange(n) + 0.5) / n * 2 - 1
def nearest_gap(freqs):
    """Smallest distance between two rows, and between direct neighbours."""
    F = fourier(x, freqs, raw=False) / np.sqrt(len(freqs))
    D = np.linalg.norm(F[:, None] - F[None], axis=-1)
    return (D + 9 * np.eye(n)).min(), np.linalg.norm(F[1:] - F[:-1], axis=1).min()

sets = {"1 band, f = 1": [1.0], "1 band, f = 112": [112.0],
        "1 band, f = 224": [224.0], "4 bands up to 112": np.linspace(1, 112, 4),
        "64 bands up to 112": np.linspace(1, 112, 64)}
for name, freqs in sets.items():
    closest, neighbours = nearest_gap(freqs)
    print(f"{name:20s} closest pair {closest:.3f}, neighbours {neighbours:.3f}")
```

The last lines compare several sets of frequencies for 224 pixels. The numbers are distances between the feature vectors, where 2 is the largest possible distance for one clock.

| Frequencies | Closest pair of pixels | Closest direct neighbours |
|---|---|---|
| Only 1 | 0.028 | 0.028 |
| Only 112 | 0.000 | 2.000 |
| Only 224 | 0.000 | 0.000 |
| 4 between 1 and 112 | 0.105 | 1.419 |
| 64 between 1 and 112 | 1.297 | 1.420 |

The slow clock alone cannot separate neighbours, and the fast clock alone gives the same reading at many places. With 64 clocks each pixel has its own address. There is a second reason for such features. [Tancik et al. (2020)](https://arxiv.org/abs/2006.10739) showed that a plain network learns functions with fine detail of its input coordinates only very slowly, and that Fourier features remove this difficulty.

**Several kinds of input.** Images and sound can be put into one array. Each row then also needs a label that says which kind it is, a learned *modality embedding*, since otherwise a pixel and a sound sample could look alike. Rows of different kinds are padded to the same width.

**What this costs in quality.** A convolution knows from the beginning that neighbouring pixels belong together. The Perceiver has to learn it from the features. One might expect that it needs much more data for images. The authors report 78.0 percent on ImageNet from raw pixels, against 73.5 for a ResNet-50 and 76.7 for a ViT-B/16 that received the same Fourier features. Then they shuffled the pixels of all images in the same way, after the features had been attached. The Perceiver stayed at 78.0, ViT fell to 61.7 and the ResNet to 39.4. This shows both sides. The Perceiver does not depend on a built-in grid, and it does depend on the features: with learned position vectors instead, it reached only 70.9.

### Perceiver IO: outputs through queries

The first Perceiver averaged its latents and made one classification. Many tasks need an output with a structure of its own, for example a movement vector for every pixel, or a word for every masked place. **Perceiver IO** ([Jaegle et al., 2022](https://arxiv.org/abs/2107.14795)) solves this with the same trick in the opposite direction. There are $K_o$ **output queries**. Each one describes what is wanted at one place of the output, and reads the latents by cross-attention. The cost is $K_oM$ scores.

An output query is a question. For the movement of a pixel it contains the pixel's position and its input features. For a masked word it contains the place in the sentence. For classification it is one learned vector per task. So input size, latent size and output size can all be chosen freely, and outputs can be calculated only where they are needed.

Continue our example. The latents hold 10 (left) and 6 (right). Ask for the first pixel with a query that gives the left latent the weight 3/4 and the right one 1/4. The answer is 0.75·10 + 0.25·6 = 9. A query for the third pixel, with the weights reversed, gives 7. The best that any query can do with convex weights is something between 6 and 10. The true values 8, 16, 0 and 8 cannot come back, because the two latents do not contain them.

The authors used 256 latents of width 1,280 to read 2,048 bytes of text without a tokenizer, and reached 81.0 points on average on the language benchmark GLUE, as much as a BERT model of comparable cost with a tokenizer. For a decoder that writes text there is a version with a causal mask, **Perceiver AR** ([Hawthorne et al., 2022](https://arxiv.org/abs/2202.07765)). Its latents are the last $M$ positions of the text. Each of them may read all inputs up to its own place, and then only the latents are processed further. In this way it reads more than a hundred thousand tokens directly.

### The latent bottleneck has a rank

What can the output side express? Consider one head of the decoder. Let $A$ be its table of weights with $K_o$ rows and $M$ columns, and let $U$ hold the $M$ values of width $d_v$. The output is $AU$. Each of its columns is a combination of the $M$ columns of $A$. So the rank of the output is at most the smallest of $K_o$, $M$ and $d_v$.

What does this mean for an image? Look at one output coordinate as a picture, with one number per output pixel. This picture is a weighted sum of $M$ fixed patterns, the columns of $A$. With two latents, every output picture of this head is a mixture of two patterns.

The bound has limits that an interviewer likes to hear. Different heads use different tables $A$, so together they can exceed the rank $M$. If the query is added to the result, as in a residual connection, or if an MLP follows, the rank can also be larger. And rank counts independent patterns. It does not count details. The size $M\times D$ tells how many numbers the latents can hold, but not whether training puts the useful ones there.

The input side has the corresponding limit: one head gives each latent *one* average of the inputs. If two small objects far apart must both be represented and all heads of a latent are busy with other things, they compete for slots. The object queries of DETR (Chapter 50) and the slots of [slot attention](https://arxiv.org/abs/2006.15055) have the same limit in a visible form. The number of queries bounds the number of things that are represented separately.

### Measure what the latent bottleneck loses

A bound does not tell how many latents a task needs. An experiment does. For 256 latents of width 1,024 the state has 256·1,024 = 262,144 numbers per input. With 512 latents it has twice as many. The table of scores between latents and inputs also doubles, and the one between latents and latents grows by a factor of four.

A good test separates two kinds of questions. Some need a summary, such as “which object is this?” Others need one detail from an arbitrary place, such as “what is written on the third button?” We build the smallest version of this test. The input has 16 places, and at each place stands one of 8 symbols. One symbol is made more frequent: every place shows it with probability 0.4, and otherwise a random symbol. The question is either “which symbol is at place p?” or “which symbol is the most frequent?” The model is a tiny Perceiver IO with latents of width 32 and 4 heads. The output query contains the question. The latents do *not* know it while they read.

```python
import torch
import torch.nn as nn

N, SYMBOLS, WIDTH = 16, 8, 32

class TinyIO(nn.Module):
    """N tokens -> M latents -> one answer to one question."""
    def __init__(self, M, question_first=False, depth=1):
        super().__init__()
        self.symbol = nn.Embedding(SYMBOLS, WIDTH)
        self.place = nn.Embedding(N, WIDTH)
        self.question = nn.Embedding(N + 1, WIDTH)       # places 0..15, or "count"
        self.latents = nn.Parameter(torch.randn(M, WIDTH))
        self.encode = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.think = nn.ModuleList(nn.TransformerEncoderLayer(
            WIDTH, 4, 64, dropout=0.0, batch_first=True, norm_first=True)
            for _ in range(depth))
        self.decode = nn.MultiheadAttention(WIDTH, 4, batch_first=True)
        self.head = nn.Sequential(nn.Linear(WIDTH, 64), nn.GELU(),
                                  nn.Linear(64, SYMBOLS))
        self.question_first = question_first

    def forward(self, tokens, asked):
        x = self.symbol(tokens) + self.place.weight
        q = self.question(asked)[:, None]
        z = self.latents.expand(len(tokens), -1, -1)
        if self.question_first:
            z = z + q
        z = z + self.encode(z, x, x, need_weights=False)[0]
        for block in self.think:
            z = block(z)
        return self.head((q + self.decode(q, z, z, need_weights=False)[0])[:, 0])

def batch(size, generator):
    """Half of the questions ask for the symbol at a place, half for the winner."""
    tokens = torch.randint(SYMBOLS, (size, N), generator=generator)
    winner = torch.randint(SYMBOLS, (size,), generator=generator)
    mark = torch.rand(size, N, generator=generator) < 0.4
    tokens = torch.where(mark, winner[:, None], tokens)
    counts = nn.functional.one_hot(tokens, SYMBOLS).sum(1)
    asked = torch.randint(2 * N, (size,), generator=generator).clamp(max=N)
    lookup = tokens.gather(1, asked.clamp(max=N - 1)[:, None])[:, 0]
    return tokens, asked, torch.where(asked < N, lookup, counts.argmax(1))

def train(M, seed=0, steps=1500, **kw):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 100)
    model = TinyIO(M, **kw)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    for _ in range(steps):
        tokens, asked, answer = batch(256, g)
        loss = nn.functional.cross_entropy(model(tokens, asked), answer)
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
    with torch.no_grad():
        tokens, asked, answer = batch(8192, torch.Generator().manual_seed(9999))
        right = model(tokens, asked).argmax(-1) == answer
    place = asked < N
    return right[place].float().mean().item(), right[~place].float().mean().item()

if __name__ == "__main__":
    torch.set_num_threads(2)
    for M in (1, 2, 4, 8, 16):
        a, b = train(M)
        print(f"{M:2d} latents: symbol at a place {a:.2f}, most frequent {b:.2f}")
    a, b = train(1, question_first=True)
    print(f" 1 latent that knows the question: {a:.2f}, {b:.2f}")
```

The program takes about 45 seconds on two CPU cores and trains with one seed. The table shows the mean of five seeds, with the smallest and the largest value in brackets.

| Latents | Symbol at a given place | Most frequent symbol |
|---|---|---|
| 1 | 0.479 (0.478 to 0.480) | 1.000 |
| 2 | 0.495 (0.489 to 0.508) | 0.992 |
| 4 | 0.601 (0.548 to 0.627) | 0.993 |
| 8 | 0.843 (0.766 to 0.913) | 0.996 |
| 16 | 0.985 (0.959 to 1.000) | 0.998 |
| 1, but it knows the question while reading | 1.000 (1.000 to 1.000) | 1.000 |

Look at the first line. The summary question is solved perfectly with one latent. For the detail question the model reaches 0.479. Can this be guessing? If one always answers with the most frequent symbol, one is right with the probability 0.4 + 0.6/8 = 0.475. So the single latent stores the winner and nothing else that helps. With more latents, details come back step by step.

A caution belongs here. The bound does not say that one latent must fail. A vector of 32 real numbers has room for 16 symbols of 3 bits each. The network did not learn to use the room. We also trained four times as long with three seeds. Then 8 latents reached 0.985, 4 latents 0.787 and 2 latents 0.573, but one latent stayed at 0.482. So a part of the gap is slow learning. The bottleneck makes details hard to learn, not only hard to store.

The last line is the most useful one. If the latent receives the question *before* it reads, one latent is enough for everything. The bottleneck hurts when one must decide what to keep without knowing the question. This explains many observations in this chapter: why image compressors that know the user's question can use fewer tokens, and why a cache that is cut down before the question arrives loses the answer.

For a real system the test has the same form. Train otherwise equal models with 128, 256 and 512 latents, and evaluate each on a broad classification and on questions about single details. Keep the width, the depth and the number of training examples fixed at first, report memory and step time, and count the added parameters. If the larger model could win merely because it computes more, repeat the comparison with equal training compute. If classification stops improving at 128 and detail questions still improve at 512, the two tasks need different amounts of detail. Neither result proves that the latents could reconstruct every input.

### Relation to other architectures

A small number of learned queries that read a large array appears in many models. The names differ, the operation is the same.

**Flamingo's Perceiver resampler** connects an image encoder to a language model ([Alayrac et al., 2022](https://arxiv.org/abs/2204.14198)). The encoder gives a varying number of feature vectors, depending on the number of video frames. The resampler reads them with learned queries and always returns 64 vectors, to which the language model attends (Chapter 26). It differs from the Perceiver in one detail: keys and values are calculated from the image features *and* from the latents themselves, so in one step the latents can read the image and each other. The time of each frame is added as a learned vector.

**The Q-Former of BLIP-2** ([Li et al., 2023](https://arxiv.org/abs/2301.12597)) uses 32 learned queries of width 768. It is a small Transformer with 188 million parameters, started from BERT. The queries talk to each other by self-attention, and in every second block they read the frozen image features by cross-attention. For a picture with 257 features of width 1,024 the bottleneck leaves 32·768 = 24,576 of 263,168 numbers. In the first training stage it is trained with image and caption pairs, so that the queries learn to extract what is related to text.

**DETR's object queries** read image features and return one possible object each. **Slot attention** normalizes the softmax over the slots and not over the inputs, so that the slots compete for each pixel. **An encoder-decoder Transformer** also uses cross-attention, but its queries come from the target text. And **global average pooling** is the extreme case: one reader with equal weights for all inputs.

A calculation that is often asked: a video system takes 20 frames with 1,024 image tokens each, so 20,480 tokens. A resampler that returns 512 vectors reduces the number of tokens that the language model must read and keep in its cache by a factor of 40. The resampler itself still reads all 20,480 inputs. Test whether short events survive, such as a label that is visible in only one frame. As our experiment suggests, such details are the first to go.

Many recent multimodal models use no resampler. They pass the image tokens to the language model after a small MLP that joins groups of four neighbours. This keeps the place of every detail, costs more tokens and is simple to train. The configuration files of [MiniMax-M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash) of 2026, for example, name “patch_merge” with a merge size of 2. Learned queries remain attractive when many images or long videos must fit into a fixed budget.

## Attention over sets with inducing points

Our strip of pixels was a set as far as attention was concerned. We supplied positions because an image has them. But some data really are sets: the points of a laser scan, the patients of a hospital ward, the images in one bag of a medical slide. Then the independence of the order is what we want.

Two words must be kept apart. A function is **permutation invariant** if its output does not change when the elements are listed in another order. The total brightness is invariant. A function is **permutation equivariant** if there is one output per element and the outputs are reordered in the same way as the inputs. “Brightness minus the mean of the set” is equivariant. Self-attention without positions is equivariant (Chapter 16). Reading with fixed queries is invariant, as we saw.

**Deep Sets** (Chapter 13) gives the simplest invariant network: apply the same network to each element, add up, and apply a second network to the sum. For sets of bounded size it can approximate every continuous invariant function in principle. Its weakness is that each element is processed without knowing the others. Suppose the question is whether two elements of the set are equal. Before the sum, no element can check this. The sum has to carry enough information about all elements for the second network to find out.

The **Set Transformer** ([Lee et al., 2019](https://arxiv.org/abs/1810.00825)) lets the elements see each other. Its building block is the multihead attention block $\mathrm{MAB}(A,B)$: the rows of $A$ ask, the rows of $B$ answer, and a residual connection, layer normalization and a small network applied to each row follow. Full self-attention is $\mathrm{MAB}(X,X)$ and costs $N^2$ scores. For large sets the authors use $M$ learned **inducing points** $I$, which are exactly our latents:

```math
H=\mathrm{MAB}(I,X),\qquad\mathrm{ISAB}(X)=\mathrm{MAB}(X,H).
```

In the first step the inducing points summarize the set. In the second step each element reads the summary. The result has again $N$ rows, so one can stack such blocks. The cost is $2NM$ scores. For 500 elements and 8 inducing points that is 8,000 instead of 250,000. The name comes from Gaussian processes, where a few inducing points represent a large data set. ISAB stands for *induced set attention block*.

For the output, **pooling by multihead attention** (PMA) uses learned *seed* vectors $S$ and calculates $\mathrm{MAB}(S,X)$. Compare this with the mean. The mean gives each element the same weight. A seed can give a rare but important element a large weight. With several seeds one obtains several outputs, for example one for each cluster in the set, and a further attention block lets these outputs take note of each other, so that two seeds do not describe the same cluster.

**Why is the result invariant?** Go through the steps. $\mathrm{MAB}(I,X)$ sums over the rows of $X$ with weights that depend only on their content, so $H$ does not depend on the order. $\mathrm{MAB}(X,H)$ treats each row of $X$ separately, so its rows move with the rows of $X$: equivariant. PMA sums again: invariant. An invariant function of an equivariant one is invariant. The program checks both statements.

```python
import math
import torch
import torch.nn as nn

class MAB(nn.Module):
    """Multihead attention block: rows of A ask, rows of B answer."""
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.out = (nn.Linear(width, width) for _ in range(4))
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, width))

    def forward(self, A, B):
        def split(x):
            return x.unflatten(-1, (self.heads, -1)).transpose(-3, -2)
        q, k, v = split(self.q(A)), split(self.k(B)), split(self.v(B))
        weights = (q @ k.mT / math.sqrt(q.shape[-1])).softmax(-1)
        H = self.norm1(A + self.out((weights @ v).transpose(-3, -2).flatten(-2)))
        return self.norm2(H + self.mlp(H))

class ISAB(nn.Module):
    """N elements -> M inducing points -> N elements."""
    def __init__(self, width, heads, points):
        super().__init__()
        self.points = nn.Parameter(torch.randn(points, width))
        self.collect, self.distribute = MAB(width, heads), MAB(width, heads)

    def forward(self, X):
        summary = self.collect(self.points.expand(len(X), -1, -1), X)
        return self.distribute(X, summary)

class PMA(nn.Module):
    """Pooling by multihead attention: a few learned seeds read the whole set."""
    def __init__(self, width, heads, seeds):
        super().__init__()
        self.seeds = nn.Parameter(torch.randn(seeds, width))
        self.block = MAB(width, heads)

    def forward(self, X):
        return self.block(self.seeds.expand(len(X), -1, -1), X)

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
encoder, pool = ISAB(32, 4, points=8), PMA(32, 4, seeds=2)
X = torch.randn(3, 500, 32)
perm = torch.randperm(500)
E, E_perm = encoder(X), encoder(X[:, perm])
print("ISAB equivariant:", torch.allclose(E[:, perm], E_perm))
print("PMA  invariant  :", torch.allclose(pool(E), pool(E_perm)), pool(E).shape)
print("scores for 500 elements: full", 500 * 500, " induced", 2 * 500 * 8)

# The answer of one element depends on the others, unlike in a sum of phi(x).
changed = X.clone()
changed[:, 7] += 1.0
difference = (encoder(changed)[:, 0] - E[:, 0]).norm().item()
print("element 0 notices element 7:", difference > 0)
torch.set_default_dtype(torch.float32)
```

The three checks print True, and the last line confirms that element 0 notices a change of element 7, which is impossible in Deep Sets before the sum. The Set Transformer can also approximate every continuous invariant function. The proof is short: with suitable weights, PMA can calculate a sum, and then Deep Sets is a special case. As always, such a theorem says what suitable weights could do and not what training finds.

Compare ISAB with the Perceiver. Both send the set through $M$ vectors. The Perceiver stays in the small array for many layers and never returns. ISAB returns to $N$ rows in every block, so its elements keep their own state, and only the exchange between them passes through the narrow place.

**A question of masks.** In a batch, sets have different sizes and are filled up with padding rows. The padding must be hidden with a mask in every step where $X$ gives keys. If one forgets it, the summary depends on the amount of padding, so the same set gives different results in different batches.

## Approximate attention

In this part we keep the attention layer as it is, with $N$ queries and $N$ keys, and look for a cheaper way to calculate nearly the same result. Call the table of softmax weights $P$, with $N$ rows and $N$ columns. The output is $PV$. Every method here assumes something about $P$.

| Family | Assumption about the table $P$ | Example |
|---|---|---|
| Low rank | its rows are mixtures of a few patterns | Linformer, Nyström |
| Kernel features | the exponential can be written as a product of two short vectors | linear attention, Performer |
| Hashing | only a few entries matter, and they belong to similar vectors | Reformer |
| Fixed sparsity | the entries that matter lie at known places | windows, strides, global tokens |

### Low rank: Linformer

**Low rank (Linformer).** Suppose neighbouring pixels have similar keys, as in our strip. Then a query need not see all keys. It would be enough to offer the average key of the left side and the average key of the right side. [Wang et al. (2020)](https://arxiv.org/abs/2006.04768) learn such averages. Two matrices $E$ and $F$ with $M$ rows and $N$ columns mix the keys and the values along the sequence:

```math
\mathrm{softmax}\big(Q(EK)^\top\big)(FV).
```

The table of scores now has the size $N\times M$, so the cost is linear in $N$ for fixed $M$. In our strip we could take $E$ with the rows (1/2, 1/2, 0, 0) and (0, 0, 1/2, 1/2), and $F=E$. The mixed keys are (1, 0) and (0, 1), the mixed values are 12 and 4. The first latent has the scores ln 3 and 0, the weights 3/4 and 1/4, and gets 0.75·12 + 0.25·4 = 10. This is the exact result, because the two keys on each side were equal.

The authors observed that the attention tables of trained models are close to low rank, and reported that a model with sequences of 1,024 tokens nearly reached the perplexity of a normal Transformer with $M$ = 256. Three limits follow from the construction. The mixing puts keys from all positions into each mixed key. In a decoder, a query would therefore see the future, and no mask can undo this, because the mixing happens before the scores. Secondly, $E$ and $F$ have one column per position, so the model has a fixed maximal length. And thirdly, the rank of the table is bounded by $M$. An attention head in which each token looks at one other token, for example the previous one, has a table of full rank.

### A low-rank score matrix can produce a full-rank attention matrix

A tempting argument goes like this: the score table $S=QK^\top$ is a product of an $N\times d$ and a $d\times N$ matrix, so its rank is at most $d$. With $d$ = 64 and $N$ = 10,000 it has low rank. So attention has low rank. The first sentence is right and the conclusion is wrong. The softmax takes the exponential of *each entry*, and this can raise the rank up to $N$.

Take the smallest case, $d=1$. The queries are the numbers 0, 1 and 2, and so are the keys. The scores are products of two numbers, and their table has rank 1:

```math
S=\begin{pmatrix}0&0&0\cr0&1&2\cr0&2&4\end{pmatrix},\qquad e^S=\begin{pmatrix}1&1&1\cr1&e&e^2\cr1&e^2&e^4\end{pmatrix}.
```

Row $i$ of the second table is $1,x_i,x_i^2$ with $x_i=e^{q_i}$, so $x$ takes the values 1, $e$ and $e^2$. This is a **Vandermonde matrix**, whose determinant is the product of all differences: $(e-1)(e^2-1)(e^2-e)=51.3$. It is not zero, so the rank is 3. In general, for different $q_i$ and different $k_j$ the table $e^{q_ik_j}$ always has full rank. Dividing each row by its sum does not change the rank. The program at the end of the chapter confirms rank 8 for a table of size 8 by 8 with $d=1$.

So low rank of $P$ is a property of particular trained heads and data. It does not follow from the head width. When the attention is diffuse, meaning that weights are spread over many keys, the exponentials are close to 1, and the table is nearly of low rank. When it is sharp, it is not. The table below shows this.

### Landmarks: the Nyström method

The Nyström method approximates a large table from a few of its rows and columns. Choose $M$ **landmark** queries and keys, for example the averages of neighbouring segments. Calculate three small tables: all queries against the landmark keys ($F$, size $N\times M$), the landmark queries against the landmark keys ($A$, size $M\times M$) and the landmark queries against all keys ($B$, size $M\times N$). Then

```math
P\approx F\,A^{+}B ,
```

where $A^+$ is the pseudoinverse, the inverse on the part of the space where $A$ is not zero. To see why this can work, let the table have rank 1, with entries $P_{ij}=a_ib_j$, and take one landmark at row $r$ and column $c$. Then $F=a_ib_c$, $A=a_rb_c$ and $B=a_rb_j$, and the product is $a_ib_c\cdot a_rb_j/(a_rb_c)=a_ib_j$. One row and one column determine the whole table. For rank $M$, the same holds with $M$ suitable rows and columns.

The **Nyströmformer** ([Xiong et al., 2021](https://arxiv.org/abs/2102.03902)) applies this to the softmax table. The product is evaluated from the right, first $BV$, so no $N\times N$ table appears. One must be careful with the inverse: if two landmarks are similar, $A$ is almost singular and small errors are multiplied by large numbers. Like Linformer, the method uses averages over the whole sequence and is meant for encoders.

### Kernel features and linear attention

**Kernel feature maps.** Look again at the strip. The first latent gave the weights 3, 3, 1 and 1 before the division. Since the keys are (1, 0) or (0, 1), we can write each of them as a dot product: (3, 1)·(1, 0) = 3 and (3, 1)·(0, 1) = 1. So the exponential has been replaced by an ordinary dot product between a changed query (3, 1) and the key. And with a dot product, we may change the order of the sums. Sum the values per side first: 8 + 16 = 24 and 0 + 8 = 8. Count the pixels per side: 2 and 2. The first latent then calculates (3·24 + 1·8)/(3·2 + 1·2) = 80/8 = 10, and the second (1·24 + 3·8)/(1·2 + 3·2) = 48/8 = 6. Neither of them looked at single pixels.

This is **linear attention**. In general, one looks for a function $\phi$ such that the weight is $\phi(q)^\top\phi(k_j)$. Let $\phi$ have positive outputs, so that the sum of the weights cannot be zero. Then

```math
\frac{\sum_j[\phi(q)^\top\phi(k_j)]\,v_j^\top}{\sum_j\phi(q)^\top\phi(k_j)}
=\frac{\phi(q)^\top\bigl(\sum_j\phi(k_j)v_j^\top\bigr)}
{\phi(q)^\top\bigl(\sum_j\phi(k_j)\bigr)} .
```

The step from left to right only takes $\phi(q)$ out of the sums, since it does not depend on $j$. The two sums in brackets contain no query. We calculate them once and use them for all queries. With $r$ features and values of width $d_v$, the work is proportional to $Nrd_v$ instead of $N^2$. The denominator must not be forgotten: without it, doubling all weights would double the output.

[Katharopoulos et al. (2020)](https://arxiv.org/abs/2006.16236) used $\phi(x)=\mathrm{elu}(x)+1$ in each coordinate, which is $x+1$ for positive $x$ and $e^x$ for negative $x$. This does not approximate the softmax. It defines another attention, and the model is trained with it. In a decoder, the two sums become running totals, so generation needs a state of fixed size. This view as a recurrence is the subject of Chapter 19.

```python
import torch

def elu1(x):
    return torch.nn.functional.elu(x) + 1

def slow(q, k, v, causal):
    """Every weight is written out: one loop per query and key."""
    out = torch.zeros(len(q), v.shape[1], dtype=q.dtype)
    for i in range(len(q)):
        total = 0.0
        for j in range(i + 1 if causal else len(k)):
            w = elu1(q[i]) @ elu1(k[j])
            out[i] += w * v[j]
            total += w
        out[i] /= total
    return out

def linear(q, k, v):
    """Sums over keys first; the N x N table never exists."""
    q, k = elu1(q), elu1(k)
    return (q @ (k.T @ v)) / (q @ k.sum(0))[:, None]

def linear_causal(q, k, v):
    """The same sums as running totals."""
    q, k = elu1(q), elu1(k)
    table = torch.cumsum(k[:, :, None] * v[:, None, :], dim=0)
    total = torch.cumsum(k, dim=0)
    return torch.einsum("nd,ndv->nv", q, table) / (q * total).sum(-1)[:, None]

torch.manual_seed(5)
q, k = torch.randn(2, 40, 8, dtype=torch.float64)
v = torch.randn(40, 3, dtype=torch.float64)
print("full  :", torch.allclose(slow(q, k, v, False), linear(q, k, v)))
print("causal:", torch.allclose(slow(q, k, v, True), linear_causal(q, k, v)))

# The strip: keys are left or right, so the features k itself reproduce exp(q.k).
keys = torch.tensor([[1.0, 0], [1, 0], [0, 1], [0, 1]])
values = torch.tensor([[8.0], [16], [0], [8]])
phi_q = torch.tensor([[3.0, 1], [1, 3]])                 # exp(q.k) for the two latents
table, count = keys.T @ values, keys.sum(0)
print("sums per side", table.flatten().tolist(), "counts", count.tolist())
print("latents:", (phi_q @ table).flatten() / (phi_q @ count))

# How sharp can the weights be? One matching key among 1,000 random unit keys.
K = torch.nn.functional.normalize(torch.randn(1000, 64), dim=-1)
for scale in (1, 4, 16):
    q0 = scale * K[0]
    soft = (K @ q0).softmax(0)[0]
    lin = elu1(K) @ elu1(q0)
    print(f"scale {scale:2d}: softmax {soft:.4f}, ELU + 1 {lin[0] / lin.sum():.4f}")
```

The first two lines confirm that the sums in the other order give the same result as the double loop, with and without a causal mask. The last lines show the price. One key matches the query, 999 do not, and we make the query longer to sharpen the attention.

| Length of the query | Softmax weight of the matching key | Weight with ELU + 1 |
|---|---|---|
| 1 | 0.0027 | 0.0010 |
| 4 | 0.0453 | 0.0011 |
| 16 | 0.9993 | 0.0011 |

The softmax finds the key as soon as the query is long enough. With the simple feature map, the weight stays near 1/1,000 however long the query is. The reason is the missing exponential: a longer query multiplies all weights by nearly the same factor, and the division removes it. Models with linear attention must therefore learn features that make keys nearly perpendicular, or correct their memory, as the delta rule of Chapter 19 does.

### Positive random features: unbiased, but with exponentially large variance for sharp attention

Can one choose $\phi$ so that $\phi(q)^\top\phi(k)$ really is close to $e^{q^\top k}$? **Performer** ([Choromanski et al., 2021](https://arxiv.org/abs/2009.14794)) does this with random numbers. Draw a vector $\omega$ of $d$ independent standard normal numbers and define

```math
\phi_\omega(x)=\exp\big(\omega^\top x-\tfrac12\Vert x\Vert^2\big).
```

This is one positive number. The claim is that the product of two such numbers is right *on average*: $\mathbb E[\phi_\omega(q)\phi_\omega(k)]=e^{q^\top k}$.

**Proof in three steps.** *Step 1.* The product is $\exp(\omega^\top u)\cdot\exp(-\frac12\Vert q\Vert^2-\frac12\Vert k\Vert^2)$ with $u=q+k$. The second factor is not random. *Step 2.* The number $\omega^\top u$ is a sum of independent normal numbers, so it is normal with mean 0 and variance $\sigma^2=\Vert u\Vert^2$. For such a number $g$ we need the mean of $e^g$:

```math
\mathbb E[e^{g}]=\int\frac{1}{\sqrt{2\pi}\sigma}e^{\,g-g^2/(2\sigma^2)}\,dg=e^{\sigma^2/2},
```

because $g-\frac{g^2}{2\sigma^2}=\frac{\sigma^2}2-\frac{(g-\sigma^2)^2}{2\sigma^2}$ (complete the square), and what remains is the integral of a normal density around $\sigma^2$, which is 1. *Step 3.* So the mean of the product is $\exp(\frac12\Vert q+k\Vert^2-\frac12\Vert q\Vert^2-\frac12\Vert k\Vert^2)$. Since $\Vert q+k\Vert^2=\Vert q\Vert^2+2q^\top k+\Vert k\Vert^2$, only $e^{q^\top k}$ is left.

With $r$ independent vectors $\omega_1,\dots,\omega_r$ one uses the $r$ features $\phi_{\omega_i}(x)/\sqrt r$. Their dot product is the average of $r$ estimates.

**How large is the error?** We need the mean of the square. The square of the product is $\exp(2\omega^\top u-\Vert q\Vert^2-\Vert k\Vert^2)$. By step 2 with $2u$ instead of $u$, the mean of $e^{2\omega^\top u}$ is $e^{2\Vert u\Vert^2}$. The variance is the mean of the square minus the square of the mean. Divide it by $e^{2q^\top k}$ to get the relative variance of one feature:

```math
\frac{\mathrm{Var}}{e^{2q^\top k}}=e^{2\Vert u\Vert^2-\Vert q\Vert^2-\Vert k\Vert^2-2q^\top k}-1=e^{\Vert q+k\Vert^2}-1 .
```

The last step uses that the three subtracted terms are again $\Vert u\Vert^2$. For $r$ features, divide by $r$.

Put in numbers. For a query and a key of length 2 in the same direction, $q^\top k=4$ and $\Vert q+k\Vert^2=16$. The relative variance is $e^{16}-1\approx8.9$ million per feature. Even 10,000 features leave a relative standard deviation of $\sqrt{8.9\cdot10^6/10^4}\approx30$, thirty times the value itself. The error depends on $\Vert q+k\Vert$, not only on the score. For two *perpendicular* vectors of length 2 the score is 0 and the exact weight is 1, but $\Vert q+k\Vert^2=8$, and 100 features still give a relative standard deviation of $\sqrt{(e^8-1)/100}=5.5$.

So the method works for short vectors, meaning diffuse attention, and fails where one key should clearly win. This is the opposite of what a retrieval task needs.

**Why positive features?** There is an older formula with sines and cosines, which also has the right mean. Its products can become negative, and a sum of weights near zero then destroys the ratio. For small weights its error is much larger, as the program shows for vectors that point in opposite directions. **Orthogonal draws** reduce the variance: if the vectors $\omega_i$ are perpendicular to each other instead of independent, they cover the directions more evenly. The authors proved an improvement for up to $d$ features and called the whole method FAVOR+.

```python
import numpy as np

rng = np.random.default_rng(6)

def draws(r, d, orthogonal):
    """r Gaussian directions, or blocks of d perpendicular ones."""
    W = rng.normal(size=(r, d))
    if orthogonal:
        for s in range(0, r, d):
            Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
            lengths = np.linalg.norm(rng.normal(size=(d, d)), axis=1)
            W[s:s + d] = (Q * lengths[:, None])[:len(W[s:s + d])]
    return W

def positive(X, W):
    return np.exp(X @ W.T - (X**2).sum(-1, keepdims=True) / 2) / np.sqrt(len(W))

def trigonometric(X, W):
    grow = np.exp((X**2).sum(-1, keepdims=True) / 2) / np.sqrt(len(W))
    return np.concatenate([np.sin(X @ W.T), np.cos(X @ W.T)], -1) * grow

d, r, repeats = 16, 64, 4000
print("relative standard deviation of the estimate of exp(q.k), 64 draws")
for size, angle in [(1.0, 0), (1.0, 90), (1.0, 180), (1.5, 0), (1.5, 90)]:
    q, k = np.zeros((2, 1, d))
    q[0, 0] = size
    a = np.radians(angle)
    k[0, :2] = size * np.cos(a), size * np.sin(a)
    exact = np.exp((q @ k.T).item())
    out = []
    for feature, orth in [(positive, False), (positive, True), (trigonometric, False)]:
        est = [(feature(q, W) @ feature(k, W).T).item()
               for W in (draws(r, d, orth) for _ in range(repeats))]
        out.append(np.sqrt(np.mean((np.array(est) - exact) ** 2)) / exact)
    s2, t2 = ((q + k) ** 2).sum(), ((q - k) ** 2).sum()
    theory = np.sqrt((np.exp(s2) - 1) / r)
    trig = np.sqrt(np.exp(s2) / (2 * r)) * (1 - np.exp(-t2)) / exact**2
    print(f"length {size}, angle {angle:3d}: positive {out[0]:.3f} "
          f"(formula {theory:.3f}), orthogonal {out[1]:.3f}, "
          f"sin/cos {out[2]:.3f} (formula {trig:.3f})")
```

| Length of $q$ and $k$, angle | Positive features | Formula | Orthogonal | Sines and cosines |
|---|---|---|---|---|
| 1.0, same direction | 0.99 | 0.92 | 0.96 | 0.00 |
| 1.0, 90 degrees | 0.31 | 0.32 | 0.28 | 0.21 |
| 1.0, opposite | 0.00 | 0.00 | 0.00 | 0.65 |
| 1.5, same direction | 5.18 | 11.25 | 4.99 | 0.00 |
| 1.5, 90 degrees | 0.96 | 1.18 | 1.06 | 0.83 |

The numbers are relative standard deviations for 64 features, measured with 4,000 repetitions. In the fourth line, measurement and formula disagree by a factor of two. The formula is right. The variance comes from extremely rare and extremely large products, and 4,000 repetitions hardly ever meet them. This is a useful warning: with such heavy tails, a simulation can look much better than the truth. The sines and cosines are perfect for equal vectors, because $\sin^2+\cos^2=1$, and bad for opposite ones, where the true weight is small.

One more point is often asked. Each weight is estimated without bias, but the attention output is a *ratio* of two estimates, and a ratio is in general biased. The laboratory shows this with one line of algebra.

### Why angular hashing finds large dot products

**Hashing (Reformer).** If only a few keys matter for a query, one could look only at those. But how does one find them without comparing the query with all keys? By sorting the vectors into buckets such that similar vectors usually fall into the same bucket. This is **locality-sensitive hashing**, LSH.

**The simplest version.** Draw a random line through the origin and note for each vector on which side it lies. Take two vectors with the angle $\theta$ between them. They are separated exactly if the line passes between them. All directions of the line are equally likely, and the directions between the two vectors make up the share $\theta/\pi$ of all possible ones. So

```math
P(\text{same side})=1-\frac\theta\pi .
```

For 45 degrees it is 1 − 45/180 = 0.75. In more dimensions the line becomes a plane, and the formula stays the same, because only the plane spanned by the two vectors matters. With $b$ independent planes, a vector gets $b$ bits, and all bits agree with probability $(1-\theta/\pi)^b$. For four planes, a pair at 20 degrees shares a bucket with probability 0.62 and a pair at 90 degrees with 0.06. More planes make the buckets smaller and purer, but they also separate more good pairs.

**What Reformer does.** [Kitaev et al. (2020)](https://arxiv.org/abs/2001.04451) use a different hash with the same idea. Multiply the vector $x$ by a random matrix $R$ with $b/2$ columns, put the results and their negatives into one list, and take the place of the largest entry as the bucket: $h(x)=\arg\max([xR;-xR])$. The buckets are the directions $\pm$ of the random axes, and each vector goes to the nearest one. This scheme goes back to [Andoni et al. (2015)](https://arxiv.org/abs/1509.02897). The formula with signs explains the principle, but it is not the hash of this paper.

Then the vectors are sorted by bucket, and each query attends within its own chunk and the one before it. Sorting costs $N\log N$. A single hash can separate two similar vectors by bad luck. So one repeats it with fresh random matrices and joins the candidates of all rounds.

**Why must queries and keys be shared?** Hashing brings vectors together that are *similar to each other*. A query and its best key need not be similar in ordinary attention, because $W_Q$ and $W_K$ are different matrices and the lengths of the keys also count. Reformer therefore uses the same projection for both and normalizes the length of the keys. For vectors of length 1, the largest dot product belongs to the smallest angle: $\Vert q-k\Vert^2=2-2q^\top k$. Two consequences follow. A token is always most similar to itself, so it would mostly attend to itself. The authors forbid this unless there is no other valid target. And within a decoder, positions must be sorted along so that the causal mask can still be applied. In their experiments the shared projection did not reduce the quality of a Transformer.

```python
import numpy as np

rng = np.random.default_rng(8)

def sign_hash(X, planes):
    """One bit per random plane; b bits give 2^b buckets."""
    bits = (X @ planes.T > 0).astype(int)
    return bits @ (1 << np.arange(planes.shape[0]))

def rotation_hash(X, R):
    """Reformer: the largest of the coordinates of xR and -xR names the bucket."""
    Y = X @ R
    return np.argmax(np.concatenate([Y, -Y], axis=-1), axis=-1)

d, trials = 32, 20_000
print("angle  one plane  1 - angle/180   4 planes   argmax, 16 buckets")
for angle in (0, 20, 45, 60, 90, 135):
    q, k = np.eye(d)[0], np.zeros(d)
    k[:2] = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    pair = np.stack([q, k])
    hits = np.zeros(3)
    for _ in range(trials):
        G = rng.normal(size=(d, 8))
        a, b = sign_hash(pair, G[:, :1].T), sign_hash(pair, G[:, :4].T)
        c = rotation_hash(pair, G)
        hits += [a[0] == a[1], b[0] == b[1], c[0] == c[1]]
    print(f"{angle:5d}  {hits[0] / trials:9.3f}  {1 - angle / 180:13.3f}"
          f"  {hits[1] / trials:9.3f}  {hits[2] / trials:12.3f}")

def coverage(Q, K, rounds, buckets=16):
    """Share of the true attention weight that lies in the visited buckets."""
    S = Q @ K.T
    P = np.exp(S - S.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    seen = np.zeros_like(P, dtype=bool)
    for _ in range(rounds):
        R = rng.normal(size=(K.shape[1], buckets // 2))
        seen |= rotation_hash(Q, R)[:, None] == rotation_hash(K, R)[None]
    return (P * seen).sum(axis=1).mean(), seen.mean()

K = rng.normal(size=(512, d))
K *= 4 / np.linalg.norm(K, axis=1, keepdims=True)
noise = rng.normal(size=K.shape)
Q = K + 1.5 * noise / np.linalg.norm(noise, axis=1, keepdims=True)
long = K.copy()
long[::8] *= 3                                           # every eighth key is longer
for rounds in (1, 4, 8):
    a, b = coverage(Q, K, rounds), coverage(Q, long, rounds)
    print(f"{rounds} rounds: weight found {a[0]:.2f} from {a[1]:.2f} of the keys; "
          f"keys of unequal length {b[0]:.2f}")
```

| Angle | One plane, measured | Formula | Four planes | Hash of Reformer, 16 buckets |
|---|---|---|---|---|
| 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| 20 | 0.892 | 0.889 | 0.628 | 0.678 |
| 45 | 0.749 | 0.750 | 0.315 | 0.380 |
| 60 | 0.667 | 0.667 | 0.196 | 0.233 |
| 90 | 0.499 | 0.500 | 0.061 | 0.060 |
| 135 | 0.249 | 0.250 | 0.004 | 0.001 |

With the same number of buckets, the second hash keeps similar pairs together a little more often. The last lines of the output measure what counts for attention, the share of the softmax weight that lies in the visited buckets. One round finds 0.68 of the weight in 6 percent of the keys, four rounds find practically all of it in 24 percent. Then we make every eighth key three times longer. The angles do not change, so the buckets are the same. But the long keys now have large dot products with many queries at larger angles, and four rounds find only 0.63 of the weight. This is why the keys must have equal length.

### Fixed patterns and exact kernels

**Sparse patterns.** One can decide in advance which pairs interact: windows, every $w$-th token, a few global tokens, random links. Chapter 17 explains the Sparse Transformer, Longformer and BigBird, with a program that counts how far information travels. These methods are exact within the pattern and rely on several layers to connect distant tokens.

**Exact but IO-aware.** FlashAttention ([Dao et al., 2022](https://arxiv.org/abs/2205.14135)) belongs in every answer about efficient attention, although it is no approximation. It calculates the exact result in small tiles and never writes the $N\times N$ table to the main memory of the GPU, so the memory grows only linearly (Chapters 16, 18 and 39). The number of operations stays quadratic. Its authors point out that approximate methods often save operations but no time. A GPU multiplies dense blocks very fast and collects scattered numbers slowly. As soon as exact attention was fast enough for the usual lengths, most approximations lost their purpose there.

So “efficient attention” is three things that should be separated in an answer. *Approximations* change the function: low rank, kernels, hashing, fixed or chosen sparsity. *Architectural changes* reduce what must be stored: grouped-query and latent attention (Chapter 18), windows. *Kernels* calculate the same function faster.

### Which approximation fails when?

The families can be compared on one task. We build 256 queries and keys, where neighbours resemble each other as in an image, and where query $i$ matches key $i-40$. The length of the vectors controls how sharp the attention is. Each method may keep 32 numbers per query: 32 mixed keys, 32 landmarks, 32 random features, or the 32 largest scores. As a yardstick, the last column ignores the queries and always returns the plain mean of the values.

```python
import numpy as np

rng = np.random.default_rng(7)
N, d, m = 256, 16, 32                                    # 32 = numbers kept per query

def softmax(s):
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def svd(S, Q, K):
    """The best table of rank m. It needs the full table: a reference, no method."""
    U, s, Vt = np.linalg.svd(softmax(S))
    return U[:, :m] * s[:m] @ Vt[:m]

def segments(X):
    """Means of 8 neighbours; in Linformer this mixing would be learned."""
    return X.reshape(m, N // m, -1).mean(axis=1)

def linformer(S, Q, K):
    return np.repeat(softmax(Q @ segments(K).T), N // m, axis=1) / (N // m)

def nystrom(S, Q, K):
    q, k = segments(Q), segments(K)
    middle = np.linalg.pinv(softmax(q @ k.T), rcond=1e-2)
    return softmax(Q @ k.T) @ middle @ softmax(q @ K.T)

def performer(S, Q, K):
    W = rng.normal(size=(m, d))
    phi = lambda X: np.exp(X @ W.T - (X**2).sum(-1, keepdims=True) / 2)
    A = phi(Q) @ phi(K).T
    return A / A.sum(axis=1, keepdims=True)

def topk(S, Q, K):
    """The m largest scores of each row, found exactly."""
    cut = np.partition(S, -m, axis=1)[:, -m][:, None]
    return softmax(np.where(S >= cut, S, -np.inf))

def smooth(width):
    """Rows that resemble their neighbours, like patches of an image."""
    X = rng.normal(size=(N, width))
    for t in range(1, N):
        X[t] = 0.9 * X[t - 1] + np.sqrt(1 - 0.9**2) * X[t]
    return X

methods = [svd, linformer, nystrom, performer, topk]
print("relative output error; last column: every query gets the plain mean")
names = "".join(f"{f.__name__:>10s}" for f in methods)
print(f"size  largest weight {names}   mean")
for size in (0.5, 1, 2, 4, 8):                           # length of queries and keys
    rows = []
    for _ in range(10):
        K, V = smooth(d), smooth(8)
        Q = np.roll(K, 40, axis=0)                       # query i looks for key i - 40
        Q, K = [size * X / np.linalg.norm(X, axis=1, keepdims=True) for X in (Q, K)]
        S = Q @ K.T
        exact = softmax(S) @ V
        error = lambda A: np.linalg.norm(A @ V - exact) / np.linalg.norm(exact)
        errors = [error(f(S, Q, K)) for f in methods]
        errors.append(error(np.full((N, N), 1 / N)))
        rows.append([softmax(S).max(axis=1).mean()] + errors)
    r = np.mean(rows, axis=0)
    print(f"{size:4g}  {r[0]:14.3f} " + "".join(f"{x:10.2f}" for x in r[1:-1])
          + f"{r[-1]:7.2f}")
```

| Length | Largest weight | Rank 32 | Segments (Linformer) | Nyström | Random features | 32 largest scores | Plain mean |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.005 | 0.00 | 0.01 | 0.01 | 0.06 | 1.72 | 0.06 |
| 1 | 0.010 | 0.01 | 0.03 | 0.02 | 0.24 | 1.70 | 0.26 |
| 2 | 0.074 | 0.10 | 0.15 | 0.13 | 0.74 | 0.60 | 0.81 |
| 4 | 0.563 | 0.39 | 0.40 | 0.40 | 0.93 | 0.00 | 0.97 |
| 8 | 0.971 | 0.57 | 0.48 | 0.54 | 1.03 | 0.00 | 0.97 |

The numbers are errors of the output relative to its size, averaged over ten random tasks. Read the table from top to bottom. In the first rows the attention is diffuse. Then every weight is close to 1/256, averages work very well, and choosing the 32 largest scores is a disaster, because it throws away most of the weight. In the last rows the attention is sharp. Now the 32 largest scores contain everything, and all methods that rely on averages lose about half of the output. The random features are hardly better than the plain mean in any row, for the reason derived above.

Two honest remarks. The column “rank 32” takes the best table of rank 32 in the sense of squared error. This does not guarantee the best *output*, and in the last row the segments are slightly better. And our data favour averages, since neighbours are similar. With independent keys the two methods with segments would be worse.

The table also suggests to combine both kinds: take the largest scores exactly and approximate the rest by an average. Scatterbrain ([Chen et al., 2021](https://arxiv.org/abs/2110.15343)) does this with hashing plus kernel features. A paper of December 2026 ([“Skipped tokens are not a random sample”](https://arxiv.org/abs/2612.38347)) replaces all skipped tokens by *one* additional token and calculates its weight and value from the known cut. It reports that 256 tokens plus this one come closer to full attention than 1,024 tokens without it.

## Lower bounds: when sub-quadratic attention is impossible

All approximations above had trouble with sharp attention. Is this bad luck, or is there a reason that no clever idea can remove? There is a theorem. To understand it we need three things: a hard problem, a way to express it as attention, and a precise reading of the conditions.

### A hard problem: is there a perpendicular pair?

Given are two lists of $n$ vectors whose entries are 0 or 1. The question: is there a vector $a$ in the first list and a vector $b$ in the second with $a^\top b=0$? Such vectors have no common place with a 1. For example, 1100 and 0011 are perpendicular in this sense, and 1100 and 0111 are not. The direct method compares all $n^2$ pairs.

Nobody knows an essentially faster method if the vectors are much longer than $\log n$. The belief that none exists is supported by a more famous one. The **Strong Exponential Time Hypothesis**, SETH, is about formulas of logic. A formula has $m$ variables that can be true or false, and it consists of clauses such as “$x_1$ or not $x_3$ or $x_7$”, all of which must be satisfied. Trying all assignments takes $2^m$ steps. SETH says that there is no fundamentally better method: for every $\varepsilon>0$ there is a clause length for which no algorithm solves all such formulas in time $2^{(1-\varepsilon)m}$. This is a conjecture. If somebody refuted it, that would be a sensation in theoretical computer science, but it has not been proved.

**From formulas to vectors.** Here is why the two problems are connected. Split the $m$ variables into two halves. Each half has $2^{m/2}$ possible assignments. For each assignment of the first half write down a vector with one coordinate per clause: 0 if this half already satisfies the clause, and 1 if it does not. Do the same for the second half. A pair of assignments satisfies the whole formula exactly if for each clause at least one of the two entries is 0, so exactly if the two vectors are perpendicular. We have $n=2^{m/2}$ vectors in each list. An algorithm that finds a perpendicular pair in time $n^{2-\delta}$ would solve the formula in time $2^{(m/2)(2-\delta)}=2^{(1-\delta/2)m}$, against SETH.

A tiny example. The formula is “($x_1$ or $x_2$) and (not $x_1$ or $x_2$)”. The first half is $x_1$, the second is $x_2$. The assignment $x_1$ = true satisfies the first clause but not the second: vector 01. For $x_1$ = false we get 10. The assignment $x_2$ = true satisfies both: 00. For $x_2$ = false we get 11. The pair 01 and 00 is perpendicular, so the formula can be satisfied. And 01 with 11 is not, so $x_1$ = true with $x_2$ = false fails, as one can check directly.

### From perpendicular vectors to attention

Now we show that whoever calculates sharp attention quickly can also find perpendicular pairs quickly. Use the vectors $a$ as queries and $-Cb$ as keys, with a constant $C$. The score is $-Ca^\top b$. For a perpendicular pair it is 0, and the unnormalized weight is $e^0=1$. For all other pairs $a^\top b\ge1$ and the weight is at most $e^{-C}$. Choose $C=\ln(4n)$. Then even $n$ wrong keys together weigh at most $n\cdot\frac1{4n}=\frac14$.

Attention does not give us the weights but a normalized average. Therefore add $n$ further keys that are zero, with the weight 1 each. Give the real keys the value 1 and the additional ones the value 0. If $s$ is the total weight of the real keys, the output is $s/(n+s)$, which grows with $s$. If the query has a perpendicular partner, then $s\ge1$ and the output is at least $1/(n+1)$. If not, then $s\le\frac14$ and the output is at most $0.25/(n+0.25)$, about one quarter of it. So we look at the $n$ outputs and see whether one of them is large. That takes only $n$ steps. If the attention itself could be calculated in time $n^{2-\delta}$ with an error clearly below $1/n$, the whole question would be answered in this time.

```python
import numpy as np

rng = np.random.default_rng(15)

def perpendicular_pair(A, B):
    """Direct search over all pairs."""
    return bool((A @ B.T == 0).any())

def ask_attention(A, B, C):
    """The same question, answered from attention outputs only."""
    n = len(B)
    keys = np.concatenate([-C * B, np.zeros((n, B.shape[1]))])     # n dummy keys
    values = np.concatenate([np.ones(n), np.zeros(n)])
    s = A @ keys.T
    w = np.exp(s)
    out = w @ values / w.sum(axis=1)                               # softmax attention
    return bool((out > 0.75 / (n + 1)).any()), out.max()

n, d = 64, 20
C = np.log(4 * n)
print(f"scores between 0 and {-C * d:.0f}; one factor exp(-C) = 1/{np.exp(C):.0f}")
right = 0
for trial in range(400):
    A, B = (rng.random((2, n, d)) < 0.62).astype(float)
    right += ask_attention(A, B, C)[0] == perpendicular_pair(A, B)
print("agreement with the direct search:", right, "of 400")
yes = sum(perpendicular_pair(*(rng.random((2, n, d)) < 0.62)) for _ in range(400))
print("share of random instances with a perpendicular pair:", yes / 400)
```

The program answers 400 of 400 random questions correctly from the attention outputs alone. About 16 percent of the instances contain a perpendicular pair, so always answering “no” would not have been enough. Look at the first line of the output: the scores reach from 0 down to −111. The construction needs a large range of scores. That is the crucial point.

### The theorem of Alman and Song

Our construction uses scores of size $d\ln n$. [Alman and Song (2023)](https://arxiv.org/abs/2302.13214) did this much more economically and found the exact border. They study

```math
\mathrm{Att}(Q,K,V)=\mathrm{diag}(A\mathbf 1)^{-1}AV,\qquad A=\exp(QK^\top/d)\ \text{entry by entry},
```

for $n$ tokens and a head width $d$ proportional to $\log n$. The factor $\mathrm{diag}(A\mathbf 1)^{-1}$ only divides each row by its sum. All entries of $Q$, $K$ and $V$ have at most the size $B$. The task is to calculate the output with an additive error of at most $1/n^c$. The result has two halves.

If $B$ grows more slowly than $\sqrt{\log n}$, there is an algorithm with time $n^{1+o(1)}$, nearly linear. The sign $o(1)$ stands for something that goes to zero. If $B$ is a sufficiently large constant times $\sqrt{\log n}$, no algorithm with time $n^{2-\delta}$ exists for any fixed $\delta>0$, unless SETH is false.

A dot product of two vectors with $d$ entries of size $B$ is at most $dB^2$. Divided by $d$, the scores have at most the size $B^2$. So the border lies at scores of the size $\log n$. This number is familiar. A single key can only win against $n$ others if its score is larger by about $\ln n$ (Chapter 16). So the theorem says, roughly: attention that is too flat to pick out one key is easy to calculate, and attention that can pick out one key is not.

An independent paper by [Keles, Wijewardena and Hegde (2023)](https://arxiv.org/abs/2209.04881) also proved under SETH that self-attention needs quadratic time, for several variants and also approximately. It adds a linear-time approximation with Taylor series whose cost grows exponentially with the degree.

### Why small scores are easy

The fast algorithm for flat attention is linear attention with carefully chosen features. The exponential is a power series, $e^s=1+s+\frac{s^2}2+\dots$, and for small $s$ a few terms are enough. The important fact is that a power of a dot product is again a dot product. For two coordinates,

```math
(q_1k_1+q_2k_2)^2=q_1^2k_1^2+2q_1q_2k_1k_2+q_2^2k_2^2=\begin{pmatrix}q_1^2\cr\sqrt2q_1q_2\cr q_2^2\end{pmatrix}^\top\begin{pmatrix}k_1^2\cr\sqrt2k_1k_2\cr k_2^2\end{pmatrix}.
```

The same works for each power. Put all these products of coordinates, up to the degree $g$, into one long vector $\phi(q)$. Then $\phi(q)^\top\phi(k)$ is the truncated series, and we can sum over the keys first, exactly as before.

How long is the vector? It has one entry for each product of at most $g$ coordinates, where the order does not matter. The number of such products is $\binom{d+g}{g}$. For $d=2$ and $g=2$ these are 1, $q_1$, $q_2$, $q_1^2$, $q_1q_2$ and $q_2^2$: six, and $\binom42=6$.

Now the two conditions play together. A larger range of the scores needs a higher degree, and the number of features explodes with the degree. The laboratory of this chapter calculates the degree that gives a relative error of 1 percent for all scores between $-R$ and $R$, and the number of features for head width 16:

| Range $R$ | Degree | Features for $d=16$ |
|---|---|---|
| 0.5 | 3 | 969 |
| 1 | 5 | 20,349 |
| 2 | 8 | 735,471 |
| 4 | 15 | 301 million |
| 8 | 30 | 991 billion |

With a range of 1 and millions of tokens this can pay off. With a range of 8 it cannot. When $R$ is of the size $\log n$, the degree has this size too, the number of features grows like a power of $n$, and the advantage is gone. The lower bound says that no other idea helps in the worst case. The laboratory also checks the factorization itself for $d=3$ and degree 6, with 84 features. The largest output error is 5 in ten million when the scores lie between −1 and 1, and 5 in a thousand between −4 and 4.

### What the theorem says and what it does not say

An interviewer will usually ask for the limits. There are six.

*It is conditional.* It rests on SETH, which is believed and not proved.

*It is about the worst case.* There are inputs on which every fast algorithm fails. A trained model sees other inputs. If most heads are diffuse, they can be approximated. A trained indexer can find the right tokens on real text and still fail on constructed input.

*It is about small errors.* The error must be below a power of $1/n$. A model may live with much more.

*It is about the exact function “softmax attention”.* A model with another operation, such as a linear recurrence, is not concerned. It pays elsewhere, for example with a limited memory.

*It depends on the dimension.* For a *constant* head width $d$, [Gupta et al. (2025)](https://arxiv.org/abs/2505.14840) give an algorithm with time about $n^{2-1/d}$ for scores of any size. For $d=64$ the exponent would be 1.984, which has no practical use, but it shows that the condition on $d$ belongs to the statement. The same paper shows that even a very slowly growing $d$ brings the quadratic bound back.

*It says nothing about constant factors.* Reading 2,048 selected tokens after a cheap quadratic preselection is still quadratic, and it can be ten times faster.

Two newer results go further. [Saha et al. (2026)](https://arxiv.org/abs/2603.11332) ask whether $L$ layers with $H$ heads can be calculated together more cheaply than one after the other. For small widths they show, again under SETH, that $LHn^2$ is essentially optimal. And a preprint of November 2026, [“Average-case lower bounds for sparse-attention LLMs”](https://arxiv.org/abs/2611.39147), proves a limit for models with top-$`k`$ sparse attention *without* any conjecture and even for random inputs. It constructs a function that a small two-layer full-attention model calculates perfectly, while sparse models of constant depth with a limited number of bits per state are hardly better than guessing. The conditions matter here too: the function is artificial, and the number of selected tokens must stay below a certain power of $n$ that shrinks with the depth. The title suggests that this explains differences between open and closed models. The paper does not measure this, and the proof does not show it.

**The practical reading.** Methods that survived at scale do not approximate the softmax everywhere. They calculate it exactly on a subset of keys that some other mechanism has chosen, or they replace it from the start by a different operation (Chapter 19). The next section is about the first way.

## Trainable sparse attention (2025)

Windows and strides are cheap, but they do not look at the content. The phone number that the user asks for may stand anywhere. One can also take a finished dense model and, while it runs, drop the entries that seem unimportant. This looks at the content, but the model never learned to work with it. Since 2025, large models are *trained* with a selection step inside: for each query, a cheap mechanism picks a small set of keys, and then exact softmax attention runs on this set.

Two questions define each design. **What is selected**, single tokens or blocks of neighbouring tokens? And **who selects**, a fixed formula or a trained part of the network?

Blocks have a practical reason. A GPU reads long contiguous pieces of memory much faster than scattered small ones, and its matrix units work on dense tiles. So reading 16 blocks of 128 tokens is cheaper than reading 2,048 tokens from 2,048 places, although the count is the same.

Our strip gives the smallest example. Its two blocks are the left and the right pair. A query that wants only the brightest pixel needs one block: the left one, which contains 16. But if the block is judged by its average key, a single special pixel is mixed with its neighbour, and its signal is halved. This dilution is the main theme of this section.

### Mixture of block attention

**Mixture of block attention (MoBA)** ([Lu et al., 2025](https://arxiv.org/abs/2502.13189)) borrows the routing idea of mixture-of-experts models (Chapter 20). The context is cut into blocks of $B$ tokens. Each query calculates one score per block, the dot product with the *mean of the block's keys*. It keeps the best few blocks and attends to all their tokens. Its own block is always included, with a causal mask inside. Why always? The mean of the current block contains later tokens, so using it for the choice would leak the future. And the most recent tokens are usually needed.

There are no new parameters. A model can therefore switch between full attention and MoBA, or use both in different layers. In the experiments with 32,768 tokens, 3 blocks of 512 tokens were read, a share of 1,536/32,768 = 4.7 percent. The authors call this a sparsity of 95.31 percent. They report a prefill that is up to 6.5 times faster at one million tokens, and the use of the method for long requests in Kimi.

### Native sparse attention

**Native sparse attention (NSA)** ([Yuan et al., 2025](https://arxiv.org/abs/2502.11089)) gives each query three views of the past and adds them with learned gates.

The *compression* view replaces each block of 32 neighbouring keys by one summary, calculated by a small learned network, and the blocks overlap with a step of 16. The query attends to all summaries. This is a blurred view of everything. The *selection* view uses the attention weights on the summaries to find the important regions. It reads the best 16 blocks of 64 tokens at full resolution. (These 16 always include the first block and the two latest ones.) Query heads that share keys, as in grouped-query attention, also share the choice, because a key block that has been loaded for one of them is then available for all. The *window* view reads the latest 512 tokens.

Count what is loaded for one new token with 65,536 tokens in the cache: 65,536/16 = 4,096 summaries, 16·64 = 1,024 selected tokens and 512 from the window, together 5,632. Full attention loads 65,536. The ratio is 11.6, and since the speed of generation is limited by loading, the authors expect about this speed-up. A model with 27 billion parameters, trained from the beginning with NSA on 270 billion tokens, was on average better than its dense twin in their general tests.

### DeepSeek sparse attention

**DeepSeek Sparse Attention (DSA)**, introduced with [DeepSeek-V3.2 (2025)](https://arxiv.org/abs/2512.02556), selects single tokens. A small extra network, the *lightning indexer*, gives every earlier token $s$ a score for the query token $t$:

```math
I_{t,s}=\sum_{j}w_{t,j}\,\mathrm{ReLU}\big((q^I_{t,j})^\top k^I_s\big).
```

The indexer has a few small heads, counted by $j$. Each has its own short query $q^I_{t,j}$, and there is one short key $k^I_s$ per token. The ReLU sets negative products to zero, and the weights $w_{t,j}$, calculated from the query token, say how much each head counts. A small example with two heads: the products of one token are 2 and −1 and the weights are 0.5 and 3. The score is 0.5·2 + 3·0 = 1. The second head cannot veto the token with its negative product, it can only stay silent.

The query then reads the 2,048 tokens with the highest scores by the normal latent attention of the model (Chapter 18). Here all heads read the *same* tokens, for the reason given above.

Is this still quadratic? Yes. The indexer looks at each pair of tokens once. But compare the work per pair. The released configuration has 64 indexer heads of width 128 in low precision, and the main attention has 128 heads with larger keys and values. More important, the main attention itself now costs $2{,}048$ entries per token at any length. For the last token of a text with 128K tokens this is 1/64 of its keys.

**Training in two stages.** The method starts from a dense model. If one switched on a random indexer, it would choose useless tokens. So in the first stage the model stays dense and frozen, and only the indexer learns. Its teacher is the attention of the model: add up the weights of all heads for each query and divide by the total. Call this distribution $p_t$. The indexer minimizes the Kullback–Leibler divergence between $p_t$ and the softmax of its own scores, summed over the query tokens. This took only 1,000 steps with 16 texts of 128K tokens each, together 2.1 billion tokens. In the second stage the selection is switched on, and the whole model adapts, 15,000 steps with 480 texts each, 943.7 billion tokens. The indexer continues to imitate the attention on the selected tokens. Its input is *detached*, so the language loss does not reach the indexer and the indexer loss does not reach the model. The selection step itself has no useful derivative: a slightly higher score of a token that is not selected changes nothing.

The authors report similar results for the dense and the sparse model in their tests. The team of GLM-5 ([2026](https://arxiv.org/abs/2602.15763)) repeated the recipe with only 20 billion tokens in the second stage and also found similar quality. In the same report they compared other ways to make a dense model cheaper after training. With half of the layers changed to a window of 4,096 tokens in simple alternation, and after continued training, the score on the long-context test RULER at 128K tokens fell from 75.3 to 44.9. With an improved linear attention it fell to 67.0. A smaller model with DSA had 78.9 against 79.2. These are results of one laboratory, but they explain why token selection spread so quickly.

### Compressed sparse attention

DSA reduces the reading, not the storing. The cache still holds every token. **Compressed sparse attention (CSA)** of [DeepSeek-V4 (2026)](https://arxiv.org/abs/2606.19348) shortens the cache first. Each group of $m=4$ tokens becomes one entry, a weighted average. The weights come from a softmax over the tokens of the group *and* of the group before it, and they are calculated separately for each coordinate. For one coordinate with the values 8, 16, 0 and 8 and equal weights, the entry is 8. If the network learns the weights 0, 1, 0 and 0 for this coordinate, the entry is 16. So the entry can keep different tokens in different coordinates. An indexer as in DSA then selects 512 or 1,024 of these entries, depending on the model.

Every second layer is of another kind, *heavily compressed attention* (HCA): 128 tokens become one entry, and there is no selection. At one million tokens this leaves 1,048,576/128 = 8,192 entries, and all of them are read. A CSA layer has 262,144 entries and reads at most 1,024. A query cannot see the entry of its own unfinished group, since it would contain later tokens. Therefore each layer also reads the latest 128 tokens uncompressed. The authors state that, at one million tokens, the larger model needs 27 percent of the operations per token and 10 percent of the cache of DeepSeek-V3.2.

### What block selection can miss

How much does averaging hurt? Suppose the dot products of a query with ordinary keys behave like independent random numbers with mean 0 and standard deviation 1. One special key, the *needle*, has a dot product that is larger by the margin $m$. The score of a block is the mean of its $B$ dot products, because the dot product with a mean is the mean of the dot products.

For the block with the needle, the mean is larger by $m/B$. The noise of a mean of $B$ independent numbers has the standard deviation $1/\sqrt B$. So the signal is $m/B$ divided by $1/\sqrt B$, that is $m/\sqrt B$ standard deviations. **The margin that is needed grows with the square root of the block size.** The block must also beat the others. If $k$ of $n/B$ blocks are kept, the needle's block competes with the $k$-th largest of many random numbers, which lies roughly $\sqrt{2\ln(n/(Bk))}$ standard deviations above zero. Together, one needs about

```math
m\gtrsim\sqrt B\,\sqrt{2\ln\frac{n}{Bk}} .
```

For 4,096 keys and a budget of 512 tokens, the second root is $\sqrt{2\ln8}=2.04$. The rule gives margins of about 8, 16 and 33 for blocks of 16, 64 and 256. The laboratory measures how often the needle's block is found:

| Block size | Blocks kept | Margin 4 | Margin 8 | Margin 16 | Margin 32 |
|---|---|---|---|---|---|
| 16 | 32 of 256 | 0.45 | 0.80 | 1.00 | 1.00 |
| 64 | 8 of 64 | 0.28 | 0.44 | 0.79 | 0.99 |
| 256 | 2 of 16 | 0.18 | 0.25 | 0.39 | 0.76 |
| Single tokens | 512 of 4,096 | 1.00 | | | |

At the margin of the rule, the needle is found in about 80 percent of the trials, so for reliable recall one needs roughly twice as much. Selecting tokens finds a needle of margin 4 every time.

This shows the trade-off between the designs. MoBA with a plain mean is cheap and dilutes most. NSA learns its summaries. DSA looks at every token and pays with a quadratic, though light, step. A trained model can do better than this calculation. It can learn keys that make important tokens stand out, and [Xiao et al. (2025)](https://arxiv.org/abs/2511.11571), who analyse MoBA with the same signal-to-noise argument, recommend small blocks and a short convolution on the keys, which spreads the signal of a relevant token to its neighbours. Another cure is to judge a block by its *best* key instead of the mean. The released configuration of [MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3) does this: 128 tokens per block, 16 blocks per query, score type “max”.

### Implement it and compare

The next program contains the three selection rules. The function `gathered` calculates the attention as a fast kernel would, by loading only the chosen rows, and it must agree with the masked calculation. Then we build a head that copies: each query must find one earlier token. Seven other heads attend to other tokens. We ask how often the wanted token can still be read.

```python
import torch

def softmax_over(scores, allowed):
    return scores.masked_fill(~allowed, float("-inf")).softmax(-1)

def visible(N):
    return torch.ones(N, N, dtype=torch.bool).tril()

def by_blocks(q, k, B, keep, score="mean"):
    """MoBA style: a query reads its own block and the best `keep` older blocks."""
    N = len(k)
    blocks = k.unflatten(0, (N // B, B))
    if score == "mean":
        rank = q @ blocks.mean(1).T
    else:
        rank = (q @ k.T).unflatten(1, (N // B, B)).max(-1).values
    own = torch.arange(N) // B
    older = torch.arange(N // B)[None] < own[:, None]
    rank = rank.masked_fill(~older, float("-inf"))
    chosen = torch.zeros_like(older)
    chosen.scatter_(1, rank.topk(min(keep, N // B), dim=1).indices, True)
    chosen = (chosen & older) | (torch.arange(N // B)[None] == own[:, None])
    return chosen.repeat_interleave(B, dim=1) & visible(N)

def by_tokens(index_scores, keep):
    """DSA style: a query reads the `keep` earlier tokens of highest index score."""
    N = len(index_scores)
    s = index_scores.masked_fill(~visible(N), float("-inf"))
    chosen = torch.zeros(N, N, dtype=torch.bool)
    chosen.scatter_(1, s.topk(keep, dim=1).indices, True)
    return chosen & visible(N)

def gathered(q, k, v, allowed):
    """What a kernel does: load only the chosen rows, one query at a time."""
    return torch.stack([(k[row] @ q[i]).softmax(0) @ v[row]
                        for i, row in enumerate(allowed)])

torch.manual_seed(13)
N, d, H = 1024, 32, 8
k = torch.randn(H, N, d) * 0.8
v = torch.randn(H, N, 4)
q = torch.randn(H, N, d) * 0.8
target = (torch.rand(N) * torch.arange(N)).long()        # an earlier place per query
q[0] = 0.45 * k[0, target] + 0.4 * torch.randn(N, d)     # head 0 copies from there
scores = q @ k.mT
exact = softmax_over(scores, visible(N))
# Judge only queries with a long past.
late = torch.arange(N) >= 512

m = by_tokens(scores[0], 64)
print("masked = gathered:", torch.allclose(softmax_over(scores[0], m) @ v[0],
                                           gathered(q[0], k[0], v[0], m), atol=1e-5))
print("weight of the copying head on its target:",
      round(exact[0, late, target[late]].mean().item(), 2))

teacher = exact.sum(0)                                   # DSA: all heads added up
print("share of targets that are still readable, and attention kept")
for budget in (32, 128):
    B = budget // 4
    choices = {f"4 blocks of {B}, mean key": by_blocks(q[0], k[0], B, 3),
               f"4 blocks of {B}, best key": by_blocks(q[0], k[0], B, 3, "max"),
               "tokens, chosen for head 0": by_tokens(scores[0], budget),
               "tokens, chosen for the sum of heads": by_tokens(teacher, budget)}
    for name, allowed in choices.items():
        found = allowed[late, target[late]].float().mean()
        mass = (exact * allowed)[:, late].sum(-1).mean(1)
        print(f"  {budget:3d} keys, {name:36s} {found:.2f}; head 0 {mass[0]:.2f}, "
              f"others {mass[1:].mean():.2f}")
```

| Rule | Budget 32: target readable | Head 0 keeps | Other heads keep | Budget 128: target readable | Head 0 keeps | Other heads keep |
|---|---|---|---|---|---|---|
| 4 blocks, mean key | 0.26 | 0.23 | 0.04 | 0.31 | 0.29 | 0.15 |
| 4 blocks, best key | 0.90 | 0.62 | 0.03 | 0.92 | 0.66 | 0.14 |
| Tokens chosen for head 0 | 0.99 | 0.83 | 0.05 | 1.00 | 0.94 | 0.17 |
| Tokens chosen for the sum of heads | 0.90 | 0.62 | 0.69 | 0.99 | 0.82 | 0.89 |

“Keeps” means the share of the head's attention weight that falls on the chosen tokens. Compare the first two rows: the same number of tokens is read, but the best key finds the target three times as often as the mean. In the last two rows the choice is ideal, first for one head and then for all heads together. Sharing one choice among all heads costs the copying head something: with a budget of 32, its target is lost in 10 percent of the cases instead of 1 percent. With 128 the loss is small. In return the shared choice serves the other heads, which the third row ignores.

This is a real concern. A paper of December 2026, [“Does sparse attention fail the heads that copy?”](https://arxiv.org/abs/2612.40731), trained such indexers on Qwen3 models. When many similar wrong sequences competed for the budget, sharing one choice and imperfect imitation each cost 20 to 30 points of accuracy in a copying task, while the perplexity hardly changed. So perplexity is not a sufficient test for sparse attention. Test copying with distractors.

### Making the indexer cheaper

At one million tokens, the quadratic indexer becomes the largest cost. Work of 2026 attacks it from four sides. *Across layers:* neighbouring layers choose nearly the same tokens. [IndexCache](https://arxiv.org/abs/2603.12201) lets a few layers search and the others reuse the result, and reports that 75 percent of the indexer work can be saved with negligible loss. *Across tokens:* score a coarse summary first and refine only the promising region, as in [LongCat Sparse Attention](https://arxiv.org/abs/2608.01662). *Across queries:* neighbouring queries share one scan, as in [GroupIndex](https://arxiv.org/abs/2612.37542). *With a tree:* [Zyphra's hierarchical attention](https://arxiv.org/abs/2610.42112) descends from summaries of summaries, so that the search itself grows more slowly than the length. By our calculation above, each step from tokens to summaries risks dilution. A coarse stage needs good summaries and a generous first budget.

DeepSeek-V4.1-Flash ([2026](https://arxiv.org/abs/2609.19969)) combines several of these ideas. Some layers calculate compressed keys, indexer keys and a choice. Others reuse the keys and choose anew, and others reuse both. In the second half of the network, the first of these layers scans the whole past and collects a pool of 2,048 blocks with 8 positions each, 16,384 candidates. Later layers search only this pool.

### What released models use

The following table was read from configuration files and model cards on 25 December 2026. It shows how quickly the field has moved from papers to products. The numbers describe what one query may read in a sparse layer.

| Model | Kinds of layers | Selection | One query reads |
|---|---|---|---|
| [DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) | all layers sparse | tokens | 2,048 tokens |
| [GLM-5](https://huggingface.co/zai-org/GLM-5) | all layers sparse | tokens | 2,048 tokens |
| [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) | all 78 sparse, 21 of them search, 57 reuse | tokens | 2,048 tokens |
| [MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3) | 57 of 60 sparse | blocks of 128, best key | 16 blocks |
| [DeepSeek-V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) | CSA and HCA in turn | groups of 4 tokens | 1,024 entries |
| [Kimi-K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | 24 sparse, 69 linear (gated delta rule) | tokens | 2,048 tokens |
| [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 10 sparse, 30 linear | groups of 4 tokens | 512 groups, 2,048 tokens |
| [Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) | 12 sparse, 30 with a window of 512 | groups | up to 2,048 tokens |

A pattern is visible. A budget of about 2,000 tokens per query is common, whatever the length. Many models combine a few sparse layers with many cheap layers, either windows or linear attention. None of these models uses random features, hashing or a Linformer projection. What providers of closed models use is not public.

Do the savings appear in practice? Counts of operations are not enough. For [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392), the authors report 28.4 times fewer attention operations per token at one million tokens, and measured speed-ups of 14.2 times for reading the prompt and 7.6 times for generation, on H800 GPUs with their own kernel. Between the first number and the last lies the work of kernel engineers.

## Memory-augmented and retrieval-augmented models

So far, attention read the tokens of the present context. A Transformer has no other place for them: what is not in the context is gone. Several designs add a memory. They differ in three points: does the memory keep *records* or a *summary*, does a gradient flow into it, and is it filled by the model or by a search in a collection of texts?

### Attention as an associative memory

An **associative memory** stores pairs of a key and a value and returns the value when it is given the key, or something similar to the key. A dictionary needs the exact key. An associative memory should also answer to a damaged one.

The oldest version adds everything into one matrix. For each pair, multiply the key as a column with the value as a row, and add up:

```math
S=\sum_jk_jv_j^\top,\qquad \text{read with } q:\quad q^\top S=\sum_j(q^\top k_j)v_j^\top .
```

This is linear attention without a feature map and without the division. Softmax attention keeps all pairs and weights them with $e^{q^\top k_j}$. The difference between the two is the topic of this part.

### How key overlap affects associative memory

Ask the matrix memory with a stored key $k_i$ and separate the wanted term from the rest:

```math
k_i^\top S=\Vert k_i\Vert^2v_i^\top+\sum_{j\ne i}(k_i^\top k_j)v_j^\top .
```

The first part is the right value, for keys of length 1. The second part is **interference**: every other value comes along, multiplied by the overlap of its key with ours. If all keys are perpendicular, it disappears. But in $d$ dimensions at most $d$ vectors can be perpendicular to each other.

*By hand.* Store the values 2 and −1 under two keys of length 1 whose dot product is 1/2. Ask with the first key. The first pair contributes 1·2, the second (1/2)·(−1). The memory returns 1.5 instead of 2.

**How strong is it typically?** Let the $N$ keys be independent random directions. Take a fixed key $k_i$ and look at the overlap $k_i^\top k_j$ with a random one. Its mean is 0, because $k_j$ and $-k_j$ are equally likely. For the variance, turn the coordinate system so that $k_i$ is the first axis. Then the overlap is the first coordinate of a random vector of length 1. The $d$ squared coordinates sum to 1 and all have the same mean, so the mean of each is $1/d$. The products of different keys are independent, so the variances add up. If all values have length 1, the mean squared interference is

```math
\frac1d\sum_{j\ne i}\Vert v_j\Vert^2=\frac{N-1}{d},
```

and its typical size is $\sqrt{(N-1)/d}$. Compare this with the value itself, which has length 1. With $d=64$ and 17 pairs the interference is about 0.5. With 65 pairs it is as large as the value. So about $d$ pairs is the useful capacity, no matter how long the text is. For keys that share a common direction it is much worse, because then the overlaps no longer have the mean 0 and all errors add up in the same direction.

**Can one repair it?** Instead of adding the value, one can add only the *error*, the difference between the value and what the memory returns for this key. This is the delta rule (Chapter 19). In our example, first write 2 under $k_1$. For $k_2$ the memory then returns (1/2)·2 = 1, but −1 is wanted, so the error is −2. Add $-2k_2$. Now $k_2$ returns 1 − 2 = −1, which is right. But $k_1$ returns 2 + (1/2)(−2) = 1. The newest pair is stored correctly at the expense of the older one. With keys that are linearly independent, repeated corrections find a matrix that is right for all pairs. With more than $d$ keys in $d$ dimensions there is in general no such matrix.

### Modern Hopfield networks: keep the records and sharpen

Chapter 16 derives that one step of softmax attention is one step of a **modern Hopfield network** ([Ramsauer et al., 2020](https://arxiv.org/abs/2008.02217)). Here we look at what the network does with a damaged query, by hand.

A Hopfield network stores patterns $x_1,\dots,x_N$ and has a state $\xi$. It replaces the state by an average of the patterns, weighted by similarity, and repeats this:

```math
\xi\leftarrow\sum_ja_jx_j,\qquad a=\mathrm{softmax}(\beta\,x_1^\top\xi,\dots,\beta\,x_N^\top\xi).
```

This is attention where the patterns are both keys and values, and $\beta$ controls the sharpness. Store two patterns, $x_1=(1,1)$ and $x_2=(1,-1)$. They agree in the first coordinate and differ in the second. Let the state be $(u,w)$. The two scores are $\beta(u+w)$ and $\beta(u-w)$, and their difference is $2\beta w$. For two scores with the difference $2\beta w$, the softmax weights differ by $\tanh(\beta w)$. So the new state is

```math
u_{\text{new}}=1,\qquad w_{\text{new}}=\tanh(\beta w).
```

The first coordinate is right after one step. Everything depends on the second. Start with the damaged query (0.8, 0.3), which is closer to $x_1$. With $\beta=4$ the second coordinate becomes tanh(1.2) = 0.834, then 0.997, then 0.999: the network completes the pattern. With $\beta=0.5$ it becomes tanh(0.15) = 0.149, then 0.074, then 0.037, and goes to 0. The network ends at (1, 0), the average of the two patterns. The reason is the slope of $\tanh(\beta w)$ at 0, which is $\beta$. If it is above 1, small differences grow. If it is below 1, they die out.

The paper describes three kinds of end states: single patterns, averages over a group of similar patterns, and one average over everything. Our tiny case shows the first and the last. It also explains the role of the logit scale. A head with small $\beta$ blends and a head with large $\beta$ retrieves.

**Capacity.** Classical Hopfield networks add outer products, like the matrix memory, and can store a number of patterns proportional to $d$. [Demircigil et al. (2017)](https://arxiv.org/abs/1702.01929) proved that with an exponential in the energy the number grows exponentially with $d$. This is not magic. The network keeps every pattern as a record, so the memory grows with $N$. What grows exponentially is the number of random directions in $d$ dimensions that can still be told apart by the sharp softmax. The condition is the one that we know: $\beta$ times the lead of the right pattern must exceed about $\ln N$.

```python
import numpy as np

rng = np.random.default_rng(9)

def softmax(s):
    e = np.exp(s - s.max())
    return e / e.sum()

def energy(x, X, beta):
    s = beta * X @ x
    return x @ x / 2 - (s.max() + np.log(np.exp(s - s.max()).sum())) / beta

# By hand: two stored patterns and a damaged query, for a soft and a sharp temperature.
X = np.array([[1.0, 1.0], [1.0, -1.0]])
for beta in (0.5, 4.0):
    x = np.array([0.8, 0.3])
    for step in range(4):
        text = f"({x[0]:.3f}, {x[1]:.3f})"
        print(f"beta {beta}: step {step} state {text} energy {energy(x, X, beta):.4f}")
        x = softmax(beta * X @ x) @ X

# Correlated keys: one shared direction makes all records look alike.
def recall(N, d, shared, beta):
    keys = np.sqrt(1 - shared) * rng.normal(size=(N, d)) / np.sqrt(d)
    common = rng.normal(size=d) / np.sqrt(d)
    keys = keys + np.sqrt(shared) * common
    values = rng.normal(size=(N, 8))
    asked = keys + 0.3 * rng.normal(size=(N, d)) / np.sqrt(d)
    added = asked @ (keys.T @ values)                    # one matrix of sums
    kept = np.array([softmax(beta * s) for s in asked @ keys.T]) @ values
    same = lambda out: (((out[:, None] - values[None])**2).sum(-1).argmin(1)
                        == np.arange(N)).mean()
    return same(added), same(kept)

print("   records  overlap   sums in a matrix   softmax over records")
for N in (8, 32, 128, 512):
    for shared in (0.0, 0.5):
        a, b = np.mean([recall(N, 64, shared, 40.0) for _ in range(5)], axis=0)
        print(f"{N:10d} {shared:8.1f} {a:18.2f} {b:22.2f}")
```

The first part prints the two hand calculations and the energy, which never increases. The second part stores pairs with keys of width 64 and asks with slightly noisy keys. We count how often the nearest stored value is the right one.

| Pairs | Keys overlap | Matrix of sums | Softmax over records |
|---|---|---|---|
| 8 | no | 1.00 | 1.00 |
| 8 | common direction | 0.30 | 1.00 |
| 32 | no | 0.71 | 1.00 |
| 32 | common direction | 0.06 | 1.00 |
| 128 | no | 0.18 | 1.00 |
| 512 | no | 0.02 | 1.00 |
| 512 | common direction | 0.00 | 0.99 |

The softmax hardly minds the common direction: it adds nearly the same number to all scores, and the division removes it. (What such averages do with noisy *examples* of a pattern, and at which temperature a layer generalizes or memorizes, is analysed by [Alemanno (2026)](https://arxiv.org/abs/2610.22191).)

### Recurrent memory across segments

**Recurrent memory.** A long text can be processed in segments that hand something over. Chapter 17 explains the details and contains a program. Here is the overview, ordered by what is handed over.

Transformer-XL (Dai et al., 2019) keeps the hidden states of the previous segment in every layer. The current segment may read them. No gradient flows into them, so the cost of a training step stays bounded. The Compressive Transformer (Rae et al., 2019) does not discard the oldest states but squeezes several into one. The [Recurrent Memory Transformer](https://arxiv.org/abs/2207.06881) (Bulatov et al., 2022) adds a few special memory tokens to each segment. Their final states are placed in front of the next segment. These tokens are latents that summarize the past. Since everything passes through them, they have the bottleneck of our first experiment: the segment must decide what to keep before it knows the later questions.

Whether a gradient flows backwards across the segments matters. If it is stopped, the model learns to *use* what is there but never to *write* what will be needed later. If it is allowed to pass, a training step must store all segments that it passes through, as in backpropagation through time (Chapter 15). The usual compromise lets it pass through a few segments.

## Compressive memories are linear attention

**Infini-attention** ([Munkhdalai et al., 2024](https://arxiv.org/abs/2404.07143)) combines two memories. Within a segment it uses ordinary softmax attention. For the older segments each head keeps one matrix $M$ and one vector $z$ and updates them after every segment:

```math
M\leftarrow M+\sum_t\sigma(k_t)v_t^\top,\qquad z\leftarrow z+\sum_t\sigma(k_t).
```

Here $\sigma$ is ELU plus one, and $t$ runs over the tokens of the segment. A query reads $\sigma(q)^\top M/(\sigma(q)^\top z)$. This is exactly the linear attention from above. A learned gate per head mixes the result with the local attention. A second version writes only the error, like the delta rule. Chapter 17 calculates an example.

So everything we derived about interference applies. A head with keys of width $d$ can store about $d$ well separated pairs, however long the text is. The authors report the retrieval of a hidden passkey in one million tokens and summaries of books with 500,000 tokens, with models of 1 and 8 billion parameters. The passkey is *one* unusual fact among filler, the easiest case for such a memory. A task that asks for many different facts from the distant past tests its capacity. Note also what positive features do: with $\sigma(k)>0$ all overlaps are positive, so keys can never be perpendicular unless some of their coordinates are nearly zero.

## Stored records and retrieval

### Records without gradients

**Non-differentiable external memory.** Instead of a summary one can keep all old keys and values and search in them. The **Memorizing Transformer** ([Wu et al., 2022](https://arxiv.org/abs/2203.08913)) does this in one layer. For each query it finds the best few entries among up to 262,000 stored ones with an approximate nearest-neighbour search and attends to them. A learned number per head, $g$ between 0 and 1, mixes the two results: $g$ times the memory plus $1-g$ times the local attention.

No gradient flows into the memory. This has two sides. Old entries need not be recalculated, so the memory can be large. But during training the matrices $W_K$ and $W_V$ change, while the stored entries were calculated with older versions. They become *stale*. The authors normalize the length of queries and keys, so that old and new entries at least have the same size.

### Nearest neighbours of whole contexts

The **kNN-LM** ([Khandelwal et al., 2020](https://arxiv.org/abs/1911.00172)) places the memory at the output. Run a trained language model over a collection of texts once. For every position store the hidden vector and the word that followed. When the model later predicts a word, it looks for the $k$ stored vectors nearest to its present one, and lets them vote for their words. The votes are weighted by $e^{-\text{distance}/T}$ with a temperature $T$. The final probability is a mixture:

```math
p(w)=\lambda\,p_{\text{store}}(w)+(1-\lambda)\,p_{\text{model}}(w).
```

*By hand.* The present vector is (1, 0.1). The two nearest entries, (1, 0) and (0.9, 0.2), were both followed by the word 2. So the store gives this word the probability 1. The model alone gives it 0.1. With $\lambda=0.25$ the mixture gives 0.25 + 0.75·0.1 = 0.325. If word 2 is right, the loss falls from 2.30 to 1.12. If instead word 0 is right, to which the model gave 0.6, the mixture gives only 0.45, and the loss rises from 0.51 to 0.80.

```python
import numpy as np

# kNN-LM by hand: the store holds (context vector, next token) of old text.
store = np.array([[1.0, 0.0], [0.9, 0.2], [0.0, 1.0]])
next_token = np.array([2, 2, 0])                         # token numbers in a list of 3
h = np.array([1.0, 0.1])                                 # vector of the current context
p_model = np.array([0.6, 0.3, 0.1])

distance = ((store - h) ** 2).sum(axis=1)
k = 2
near = np.argsort(distance)[:k]
w = np.exp(-distance[near] / 0.1)
w /= w.sum()
p_store = np.bincount(next_token[near], weights=w, minlength=3)
for lam in (0.0, 0.25, 0.8):
    p = lam * p_store + (1 - lam) * p_model
    print(f"lambda {lam:4.2f}: p = {p.round(3)}, "
          f"loss if token 2 follows {-np.log(p[2]):.3f}, "
          f"if token 0 follows {-np.log(p[0]):.3f}")

# Memorizing Transformer: local attention and retrieved records, mixed by a gate.
def attend(q, K, V):
    s = K @ q
    e = np.exp(s - s.max())
    return e @ V / e.sum()

rng = np.random.default_rng(11)
old_K, old_V = rng.normal(size=(5000, 16)), rng.normal(size=(5000, 4))
new_K, new_V = rng.normal(size=(50, 16)), rng.normal(size=(50, 4))
q = 2 * old_K[123]                                       # the useful record is old
top = np.argsort(-old_K @ q)[:32]
local, memory = attend(q, new_K, new_V), attend(q, old_K[top], old_V[top])
print("32 records against all 5,000:", np.abs(memory - attend(q, old_K, old_V)).max())
for b in (-3.0, 3.0):
    g = 1 / (1 + np.exp(-b))
    out = g * memory + (1 - g) * local
    miss = np.linalg.norm(out - old_V[123])
    print(f"gate {g:.2f}: distance to the stored value {miss:.2f}")
```

The authors improved the perplexity on WikiText-103 to 15.79, by 2.9 points, without any training. The gains are largest for rare patterns such as facts, and a store with texts of a new domain adapts the model to it. A later study adds an important warning. [Wang et al. (2023)](https://arxiv.org/abs/2305.14625) found that such mixtures do *not* improve freely generated text. For most words the mixture is slightly worse, and the better average comes from a small number of words with a large gain. During generation the model's own text is the query, and the search becomes less reliable. The example shows both effects in small. So a better perplexity and better texts are two different claims.

The last part of the program checks the idea of the Memorizing Transformer. If one stored key fits very well, attention over the best 32 entries equals attention over all 5,000 up to rounding.

### Retrieval of text

**Retrieval of text.** **RETRO** ([Borgeaud et al., 2022](https://arxiv.org/abs/2112.04426)) does not store vectors of its own but searches in a collection of text. The input is cut into chunks. For each chunk, a frozen BERT model finds similar chunks in a database of 2 trillion tokens. An encoder processes the neighbours and their continuations, and the language model reads them by cross-attention in some of its layers. With a 25 times smaller number of parameters the model reached a performance comparable to GPT-3 on the test collection of the paper.

Most systems today use a simpler interface: search passages, write them into the prompt, and let any language model read them. This is retrieval-augmented generation, RAG, with its own chapter (34).

**Retrieval inside the model or in the system?** The question is asked often. Compare the properties.

| | Inside the model (Memorizing Transformer, RETRO, sparse attention) | In the system (RAG) |
|---|---|---|
| What is searched | keys of the model's own layers, or chunks chosen during training | documents, with any search engine |
| How often | per token or per chunk, in some layers | once or a few times per question |
| Training | the model learns to use the memory | the parts can be exchanged separately |
| Update of knowledge | stored vectors depend on the model version | add or delete a document |
| Showing sources, access rights | difficult, a vector is not a citation | natural, documents have names and owners |
| Typical failure | stale entries, dilution, crowded budget | the right document was not found or was ignored |

The two answer different needs. Attention over the context is a very fine retrieval over the last million tokens. A search engine covers billions of documents. In both cases the model must learn to use what it finds and to ignore misleading results.

### Neural Turing machines

**Neural Turing machines and differentiable memory.** The [Neural Turing Machine](https://arxiv.org/abs/1410.5401) (Graves et al., 2014) gave a recurrent network a matrix as external memory. A read head calculates weights over the rows, partly by comparing a key with each row, which is attention, and partly by shifting to the next row, like a pointer. A write head has the same kind of weights and first erases, then adds. All steps can be differentiated, so the network learned small algorithms from examples: copying, sorting, recalling pairs. Training was fragile, also for the improved version of 2016, the differentiable neural computer. Transformers kept the reading by content, replaced the writing by appending a new row for each token, and thereby removed the most difficult part.

## Parametric memory: product keys and memory layers

All memories so far stored the *context*. A model also needs memory for *knowledge*: the capital of Mongolia should not have to stand in the prompt. In a Transformer this knowledge sits in the weights, mainly of the feed-forward layers, and in a dense layer all weights take part in the calculation for every token. A lookup would be cheaper: many stored values, of which each token reads only a few.

A **memory layer** has $N$ learned keys and $N$ learned values. The hidden state gives a query, the $k$ best keys are found, and the output is the softmax-weighted average of their values. This is top-$`k`$ attention whose keys and values are parameters. The values cost memory but hardly any calculation. The keys are the problem. With one million keys, comparing them all for each token is much more expensive than the feed-forward layer that we want to save.

### Product keys

**Product keys** ([Lample et al., 2019](https://arxiv.org/abs/1907.05242)) solve this with a trick from vector search. Build the large key set from two small lists. The first contains $n$ half-keys $c_1,\dots,c_n$ and the second $n$ half-keys $`c'_1,\dots,c'_n`$. Every pair is a key: the concatenation $`[c_i;c'_j]`$. So 1,024 + 1,024 half-keys form more than one million keys. Cut the query into two halves as well. The score of a pair is a sum:

```math
q^\top[c_i;c'_j]=q_1^\top c_i+q_2^\top c'_j .
```

Take a small example with three half-keys per list. The first scores are 5, 2 and 1, the second 4, 3 and 0. The nine pairs have the scores 9, 8, 5; 6, 5, 2; 5, 4, 1. The two best are 9 and 8. To find them we needed only the top two of each list, 5 and 2 with 4 and 3, and their four sums.

**This is always exact.** Claim: a pair among the $k$ best consists of a first half among the $k$ best first halves and a second half among the $k$ best second halves. Proof: suppose the pair $(i,j)$ is among the $k$ best, but at least $k$ first halves have a larger score than $c_i$. Combine each of them with the *same* second half $`c'_j`$. This gives at least $k$ pairs that are all better than $(i,j)$. So $(i,j)$ is not among the $k$ best, a contradiction. The same argument holds for the second half. (With ties, one can choose the winners such that the statement stays true.)

So the search takes $2n$ half-scores and $k^2$ sums, instead of $n^2$ scores.

```python
import torch
import torch.nn as nn

class ProductKeyMemory(nn.Module):
    """n * n records, found with 2n half-scores."""
    def __init__(self, width, n, half, k):
        super().__init__()
        self.n, self.k = n, k
        self.query = nn.Linear(width, 2 * half)
        self.halves = nn.Parameter(torch.randn(2, n, half) / half**0.5)
        self.values = nn.EmbeddingBag(n * n, width, mode="sum", sparse=True)

    def search(self, x):
        q = self.query(x).unflatten(-1, (2, -1))                   # (B, 2, half)
        scores = torch.einsum("bsh,snh->bsn", q, self.halves)
        top, where = scores.topk(self.k, dim=-1)
        pairs = top[:, 0, :, None] + top[:, 1, None, :]            # k * k candidates
        best, flat = pairs.flatten(1).topk(self.k, dim=-1)
        first = where[:, 0].gather(1, flat // self.k)
        second = where[:, 1].gather(1, flat % self.k)
        return best, first * self.n + second

    def forward(self, x):
        best, index = self.search(x)
        return self.values(index, per_sample_weights=best.softmax(-1))

torch.manual_seed(10)
memory = ProductKeyMemory(width=64, n=256, half=16, k=8)
x = torch.randn(32, 64)
best, index = memory.search(x)

q = memory.query(x).unflatten(-1, (2, -1))
slow = (torch.einsum("bh,nh->bn", q[:, 0], memory.halves[0])[:, :, None]
        + torch.einsum("bh,nh->bn", q[:, 1], memory.halves[1])[:, None, :]).flatten(1)
print("same as scoring all 65,536 keys:", torch.equal(slow.topk(8).indices, index))

loss = memory(x).square().sum()
loss.backward()
gradient = memory.values.weight.grad.coalesce()
total = sum(p.numel() for p in memory.parameters())
print(f"parameters {total:,}, of which values {memory.values.weight.numel():,}")
rows = gradient.indices().shape[1]
print(f"value rows with a gradient: {rows} of 65,536 (at most 32 * 8 = {32 * 8})")
```

The program compares the search with scoring all 65,536 keys, and the results are identical. The value table has 4.19 of the 4.20 million parameters, but a batch of 32 inputs that read 8 values each touches only 250 of its 65,536 rows. All other rows get no gradient. This has consequences. Optimizers must handle sparse updates, since a normal Adam step would change or at least visit millions of untouched rows. And rows that are never chosen never learn. The authors measured this: in a memory with one million slots, a batch normalization of the query raised the share of used slots from 25.8 to 80.3 percent. Several heads with separate queries help as well.

### At scale

[Lample et al.](https://arxiv.org/abs/1907.05242) found that a model with 12 layers and a memory was better than a normal one with 24 layers, and twice as fast. [Berges et al. (2024)](https://arxiv.org/abs/2412.09764) scaled this up. They replaced some feed-forward layers in models of up to 8 billion parameters by memory layers with up to 128 billion parameters and trained with up to 1 trillion tokens. The models with memory were better than dense ones with more than twice the calculation, and better than mixture-of-experts models with equal calculation and parameters. The gains were largest on questions about facts. [Stefaniak et al. (2026)](https://arxiv.org/abs/2611.37471) fitted scaling laws to 421 training results and give a map: memory layers are predicted to be best when there is much room for parameters and little calculation, mixtures of experts in between, and dense models when calculation is plentiful.

A memory layer can be seen as the extreme case of Chapter 20: a million tiny experts, each a single vector, with a router that is a search. [PEER](https://arxiv.org/abs/2407.04153) (He, 2024) makes this literal and uses product keys to choose among more than a million small experts. The cost moves from calculation to memory traffic, since the selected values lie scattered over a huge table that is often distributed over many devices.

### Lookup by the words themselves

There is an even simpler search: none. **Engram** ([Cheng et al., 2026](https://arxiv.org/abs/2601.07372)) uses the last two or three tokens themselves as the address. A hash function turns them into a row number in a large table of learned vectors, and a gate that depends on the hidden state decides how much of the vector is added. For example, the pair “New York” has a row of its own, so the first layers need not rebuild this name from two words. Since the address is known as soon as the tokens are known, the row can be fetched from slow memory in advance, while the first layers run. Two different word groups can meet in the same row by accident. Several independent hash functions, each with its own table, make this much less harmful, since two groups will hardly meet in all of them.

This idea went into products within a year. DeepSeek-V4.1-Flash has [196 billion such parameters](https://arxiv.org/abs/2609.19969) beside its backbone of 552 billion, for groups of 2, 3 and 4 tokens. The card of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) lists 20 billion parameters of n-gram embedding beside 35 billion others, and that of [Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) lists 63.5 billion beside 155.5 billion.

The two kinds of memory are different tools. Product keys search by *meaning*, with the hidden state as the query. Engram searches by *surface*: the same words always give the same row. The second is much cheaper and cannot find a paraphrase.

## Reducing the number of tokens

A different way to save is not to make attention cheaper per token but to have fewer tokens. If half of the tokens disappear, the attention scores fall to one quarter, and the feed-forward layers, which often cost more, are halved too.

### Pruning

In a picture, large parts of the sky look the same. For the class “dog” most sky patches are useless. **Token pruning** removes the less important tokens at some layers of a vision Transformer. [EViT](https://arxiv.org/abs/2202.07800) (Liang et al., 2022) uses the attention weights of the class token as importance. It keeps the best tokens and fuses the others into one. [DynamicViT](https://arxiv.org/abs/2106.02034) (Rao et al., 2021) trains a small network that predicts which tokens to keep. Choosing is a yes-or-no decision without a derivative, so during training the tokens are not removed but masked in the attention.

The danger is the same as with every early decision: a removed token is gone. If a later layer, or a question that arrives later, needs it, nothing can bring it back.

### Merging

**Token merging (ToMe)** ([Bolya et al., 2023](https://arxiv.org/abs/2210.09461)) removes nothing completely. In every layer it replaces pairs of very similar tokens by their average, a fixed number $r$ of pairs per layer. It needs no training and is reported to double the speed of large vision Transformers for a loss of 0.2 to 0.3 points of accuracy.

How does one find similar pairs quickly? Comparing all pairs and choosing the best consistent matching would be slow. ToMe divides the tokens alternately into two groups. Each token of the first group looks for its most similar partner in the second, measured by the angle between the keys, which already exist. The $r$ best matches are carried out. Since tokens of the first group are never targets, no chains can form, and everything runs in parallel.

A smaller number of tokens also arises in **hierarchical** vision Transformers such as [Swin](https://arxiv.org/abs/2103.14030) and [PVT](https://arxiv.org/abs/2102.12122), which join neighbouring patches between stages, as convolutional networks do. **Mixture-of-depths** ([Raposo et al., 2024](https://arxiv.org/abs/2404.02258)) lets only a fixed number of tokens pass through each block, while the others go around it (Chapter 20). And **gist tokens** ([Mu et al., 2023](https://arxiv.org/abs/2304.08467)) train a language model to squeeze a prompt into a few tokens whose keys and values are kept and reused, up to 26 times fewer.

In a batch, different inputs keep different numbers of tokens if the rule is a threshold. Then one needs padding or packing, and the calculated saving is not reached. Fixed numbers per layer, as in ToMe and mixture-of-depths, avoid this, at the price of treating easy and hard inputs alike.

### Token merging needs proportional attention to stay faithful

After merging, one token stands for several. Does attention know this? Change our strip a little: the left side now has *three* pixels with the key (1, 0) and the value 12, and the right side has one pixel with the key (0, 1) and the value 4. The first latent, with the query (ln 3, 0), gives the weights 3, 3, 3 and 1 before the division. The output is (9·12 + 1·4)/10 = 11.2.

Now merge the three equal pixels into one with the value 12. The weights are 3 and 1, and the output is (3·12 + 4)/4 = 10. The large group has lost influence, although its content is unchanged. We count it once and should count it three times. The repair is to multiply its weight by its size $s$. Since the weight is the exponential of the score, multiplying by $s$ is the same as *adding* $\ln s$ to the score:

```math
s\,e^{q^\top k}=e^{q^\top k+\ln s}.
```

In the example this gives 3·3 = 9 and 1, and the output 11.2 is back. This is **proportional attention**. For tokens with identical keys and values it is exact. For tokens that are merely similar an error remains, which comes from the averaging of keys and values and not from the counting. When merged tokens are merged again, their sizes add up, and their averages must be weighted with the sizes.

```python
import torch

def merge_step(x, key, size, r):
    """Merge r tokens of the even places into their most similar odd neighbour."""
    k = torch.nn.functional.normalize(key, dim=-1)
    a, b = slice(0, None, 2), slice(1, None, 2)
    best, partner = (k[a] @ k[b].T).max(dim=1)
    order = best.argsort(descending=True)
    gone, stay = order[:r], order[r:]
    total = x * size[:, None]                            # sums, not means
    target_sum = total[b].index_add(0, partner[gone], total[a][gone])
    target_size = size[b].index_add(0, partner[gone], size[a][gone])
    new_size = torch.cat([size[a][stay], target_size])
    new_sum = torch.cat([total[a][stay], target_sum])
    return new_sum / new_size[:, None], new_size

def attend(q, x, size=None):
    logits = x @ q
    if size is not None:
        logits = logits + size.log()                     # proportional attention
    return logits.softmax(0) @ x

torch.manual_seed(12)
torch.set_default_dtype(torch.float64)
# An "image" of 64 patches: 48 of plain sky and 16 different ones.
sky, objects = torch.randn(1, 8) * 0.7, torch.randn(16, 8) * 0.7
q = torch.randn(8)
for noise in (0.0, 0.3):
    x = torch.cat([sky + noise * torch.randn(48, 8), objects])[torch.randperm(64)]
    size = torch.ones(64)
    exact = attend(q, x)
    print(f"noise {noise}")
    y = x
    for step in range(4):
        y, size = merge_step(y, y, size, r=10)
        plain = (attend(q, y) - exact).norm() / exact.norm()
        weighted = (attend(q, y, size) - exact).norm() / exact.norm()
        print(f"  {len(y)} tokens for {int(size.sum())} patches, largest group "
              f"{int(size.max()):2d}: error {plain:.3f}, with log size {weighted:.3f}")
torch.set_default_dtype(torch.float32)
```

The program has a query read an “image” of 48 patches of sky and 16 different patches, which are merged in four steps.

| Tokens left | Same sky: error without and with size | Noisy sky: without and with size |
|---|---|---|
| 54 | 0.016, 0.000 | 0.016, 0.001 |
| 44 | 0.032, 0.000 | 0.036, 0.003 |
| 34 | 0.048, 0.000 | 0.054, 0.006 |
| 24 | 0.068, 0.002 | 0.076, 0.013 |

The size term removes most of the error. In the last step an error of 0.002 remains even for identical sky patches, because now some of the 16 different patches have been merged too.

How much this matters became visible in robotics. A paper of November 2026 ([MOSAIC-VLA](https://arxiv.org/abs/2611.40787)) merged image tokens in two models that control a robot arm. With uniform merging to 16 tokens per camera, one of them solved 12.0 percent of the tasks. Adding the logarithm of the group size at the places where the image tokens compete with other tokens raised this to 67.5 percent, with the same merged vectors. The rule applies whenever tokens are pooled: a pooled token stands for a mass of originals, and forgetting the mass changes the attention even if the average itself is good.

## Evicting the key–value cache

When a model writes text, it keeps the keys and values of all earlier tokens (Chapter 18). The cache grows with each token, and at long contexts it fills the memory of the GPU. One way out is to delete entries.

Return to the strip. The cache holds four entries, and there is room for two. Which ones shall stay? If the next query asks for the brightest pixel, keep the second. If it asks for the last one, keep the fourth. Without knowing the question, every choice can be wrong. All eviction rules are guesses about future questions.

### Rules

**The recent window.** Keep the latest entries. For models trained with full attention one must also keep the first few tokens, the attention sinks, otherwise the output breaks down. This is StreamingLLM (Chapter 17).

**Heavy hitters.** [H2O](https://arxiv.org/abs/2306.14048) (Zhang et al., 2023) adds up the attention that each entry has received so far. It keeps recent entries and those with the largest sums. The observation behind it is that a small part of the tokens receives most of the attention.

**The observation window.** [SnapKV](https://arxiv.org/abs/2404.14469) (Li et al., 2024) decides once, after the prompt has been read. It takes the last tokens of the prompt as observers and adds up the attention that they pay to each earlier token. The sums are smoothed over neighbouring places, so that a selected token brings its neighbours along, since a single word without its surroundings is hard to use. Each head keeps its own best entries.

**What the rules cannot know.** The laboratory builds a prompt of 1,024 tokens, keeps 128 of them (12.5 percent), and asks for one random earlier token.

| Rule | Target still in the cache |
|---|---|
| Recent window | 0.08 |
| Accumulated attention, as in H2O | 0.08 |
| Observation window, the question is part of the prompt | 1.00 |
| Observation window, the question comes later | 0.12 |

The third and fourth line are the same rule. When the question stands at the end of the prompt, its attention points at the evidence, and the rule works perfectly. When the question comes in a later turn of the conversation, the rule is no better than chance. This is the experiment with the single latent again: a selection is excellent if it knows the question and poor if it does not. The benchmark [SCBench](https://arxiv.org/abs/2412.10319) found the corresponding effect in real models: methods with a memory smaller than the text suffer when several questions are asked about the same context. And a paper of December 2026 ([“On the bias of sparse attention prefilling”](https://arxiv.org/abs/2612.28503)) shows that some sparse prefill methods lose much of their accuracy as soon as other text follows the question.

### Deleting tokens does not free memory by itself

This point is easy to miss in an interview. Servers such as vLLM divide the cache into pages of, for example, 16 tokens, and a page can be given to another request only when it is completely empty (Chapter 44). Suppose a rule deletes 90 percent of the tokens at scattered places. A page is empty if all its 16 tokens are deleted, which happens with probability $0.9^{16}=0.185$ if the places are random. So the deletion of 90 percent frees about 18 percent of the pages.

```python
import numpy as np

rng = np.random.default_rng(14)
tokens, page = 16_000, 16
pages = tokens // page
for kept in (0.5, 0.25, 0.10, 0.02):
    survivors = rng.random(tokens) < kept
    empty = (~survivors.reshape(pages, page).any(axis=1)).mean()
    chunks = np.repeat(rng.random(pages) < kept, page)
    empty_chunks = (~chunks.reshape(pages, page).any(axis=1)).mean()
    formula = (1 - kept)**page
    print(f"keep {kept:4.0%}: empty pages {empty:.3f} (formula {formula:.3f}); "
          f"if whole pages are kept or dropped {empty_chunks:.3f}")
```

| Kept tokens | Empty pages, tokens chosen singly | Empty pages, whole pages chosen |
|---|---|---|
| 50% | 0.000 | 0.485 |
| 25% | 0.009 | 0.768 |
| 10% | 0.168 | 0.899 |
| 2% | 0.714 | 0.986 |

One must move the survivors together, or decide per page. A [technical report from NVIDIA](https://research.nvidia.com/labs/eai/blogs/kv-cache-compression-and-its-infra-problems/) of June 2026 describes this and two further obstacles. Rules such as H2O need the attention weights, but fast exact kernels never write them down (Chapter 16). And after moving, the physical place of an entry is no longer its position in the text, so the positions must be stored separately (Chapter 17). A shared prefix adds a fourth: if one request deletes entries of a prefix that another request uses, the second one reads damaged data. Then each request needs its own copy or its own list of valid entries.

### Keep a record or keep a summary?

Take a cache with room for three items and the accesses A, B, C, B, D. The rule *least recently used* removes A, since its last use was the earliest. If a later question needs A, there are three possible systems. One still has A in a slower memory and fetches it: the answer comes late. One has discarded the only copy: no answer. One has kept the *average* of A and B. If their values were 8 and 0, it returns 4 where a record would have returned 8: a wrong answer that looks like an answer. So three decisions should be named separately: which entries stay in fast memory, in which form, and whether they can be loaded again.

**The numbers for one layer.** A layer stores 16,384 positions with eight key-value heads of width 128 and two bytes per number. Keys and values together need 2 · 16,384 · 8 · 128 · 2 = 67,108,864 bytes, 64 MiB. If a query reads only 2,048 of the positions, 8 MiB are loaded. But the other 56 MiB must still exist somewhere if later queries may need them. Sparse attention reduces the *reading*. Eviction and compression reduce the *storing*. FlashAttention reduces neither; it only avoids writing the score table.

Methods without irreversible decisions keep everything and load selectively. [Quest](https://arxiv.org/abs/2406.10774) (Tang et al., 2024) keeps the full cache in pages, stores a summary of the keys for each page and loads the promising ones for each query. This is block selection at generation time. Other systems move unused parts to the main memory or to an SSD. And one can store each number with fewer bits, which keeps all records and blurs each of them a little (Chapters 18 and 44).

## Tokens that adapt: byte-level patching and dynamic chunking

The number of tokens is first of all decided by the tokenizer (Chapter 33), a program that is fixed before the training begins. Text can also be read byte by byte. Then nothing depends on a vocabulary, misspelled words are not chopped into strange pieces, and no language is missing from the vocabulary. But a text has roughly four times as many bytes as tokens in English, and attention over them is expensive. The way out is known by now: let a small network read the many bytes and a large one read a few summaries. The new question is where to cut.

### Cut where the next byte is hard to predict

After “the ca” the next letter may be t, r, l, n or others. After “the elephan” it is almost certainly t. The **entropy** of the next byte measures this uncertainty: $H=\sum_bp(b)\log_2\frac1{p(b)}$. It is 0 if the next byte is certain and 1 if two bytes are equally likely.

The **Byte Latent Transformer** (BLT; [Pagnoni et al., 2024](https://arxiv.org/abs/2412.09871)) lets a small byte model calculate this entropy for every position. A new *patch* begins where the entropy exceeds a threshold. So easy stretches become long patches, and hard places get many short ones. A small local network turns the bytes of a patch into one vector by cross-attention, the large Transformer works on the patches, and a second local network turns its outputs back into bytes. The expensive network is thus used most often where there is most to decide. The threshold controls the average length of the patches.

In a study with models of up to 8 billion parameters, up to 4 trillion training bytes and equal calculation, the byte models matched models with a tokenizer. One can also make the patches longer and the large network bigger at the same cost, and the authors found that this scales better.

### Learn the cuts

BLT needs a separate model for the cuts, and that model does not know what the large network finds difficult. **H-Net** ([Hwang, Wang and Gu, 2025](https://arxiv.org/abs/2507.07955)) learns the cuts together with everything else. A routing module compares neighbouring states: with a projection $q_t$ of the present state and a projection $k_{t-1}$ of the previous one, the probability of a boundary is

```math
p_t=\tfrac12\Big(1-\frac{q_t^\top k_{t-1}}{\Vert q_t\Vert\,\Vert k_{t-1}\Vert}\Big).
```

The fraction is the cosine of the angle. If both point in the same direction, $p_t=0$. If they are perpendicular, $p_t=0.5$, and if they are opposite, $p_t=1$. A boundary is set where $p_t\ge0.5$. This decision has no derivative. So the authors mix the output of the uncertain chunks with that of earlier ones, in proportion to $p_t$, which gives a path for the gradient, and they add a loss that keeps the share of boundaries near a chosen value. Without such a loss, the model could end at a trivial solution: keep nearly every position, which is slow, or merge nearly everything, which loses information.

```python
import math
from collections import Counter, defaultdict
import numpy as np

text = ("the cat sat on the mat and the dog sat on the log and the cat saw the dog "
        "and the dog saw the cat on the mat ") * 3
follow = defaultdict(Counter)
for a, b in zip(text, text[1:]):
    follow[a][b] += 1

def entropy(previous):
    """Bits of uncertainty about the next letter, for a model that sees one letter."""
    c = follow[previous]
    total = sum(c.values())
    return sum(x / total * math.log2(total / x) for x in c.values())

sample = "the dog sat on the mat"
H = [0.0] + [entropy(a) for a in sample[:-1]]            # before each letter
print(" ".join(f"{c if c != ' ' else '_'}:{h:.1f}" for c, h in zip(sample, H)))
for threshold in (1.2, 1.7, 2.5):
    patches, now = [], ""
    for c, h in zip(sample, H):
        if h > threshold and now:
            patches.append(now)
            now = ""
        now += c
    patches.append(now)
    print(f"cut above {threshold} bits: {len(patches)} patches", patches)

# H-Net: a boundary where neighbouring states point in different directions.
states = np.array([[1.0, 0.1], [1.0, 0.2], [0.9, 0.3], [-0.4, 1.0],
                   [-0.3, 1.0], [0.9, -0.3]])
unit = states / np.linalg.norm(states, axis=1, keepdims=True)
p = np.r_[1.0, (1 - (unit[1:] * unit[:-1]).sum(axis=1)) / 2]
print("boundary probabilities", p.round(2), "-> starts at", np.flatnonzero(p >= 0.5))
```

The program learns letter pairs from a few short sentences and marks the entropy before each letter. After a space, the entropy is 2.8 bits, because many words can begin, and inside words it is at most 1.4. A threshold of 1.7 cuts the text exactly into words, although nobody told the program what a word is. With 1.2 it also cuts “sa” from “t”, since after an a either a t, a w or an n can follow. The last line applies the rule of H-Net to six hand-made states: new chunks begin at the places 0, 3 and 5, where the direction changes.

With equal calculation and data, the authors report that an H-Net with one level of chunks was better than a Transformer with a normal tokenizer, and that several levels matched a token model of twice the size. The advantage was larger for Chinese, for program code and for DNA, where usual tokenizers fit badly.

**Open points.** Within a patch, the large network has not yet seen the latest bytes. The longer the patch, the older its information. [Scratchpad patching](https://arxiv.org/abs/2605.09630) (Zheng et al., 2026) inserts temporary summaries within the patch at places of high entropy. Another line keeps the architecture of normal language models and trains the *tokenizer* with the language loss, using reinforcement learning, since the choice of tokens has no derivative ([“Implicit neural tokenizers”](https://arxiv.org/abs/2612.26601), 2026). The large models in our table above still use fixed tokenizers. Variable patches make batches irregular, and tools, caches and stopping rules all assume tokens.

## Mechanisms in depth: what each efficient variant gives up

Every method of this chapter buys lower cost with a restriction. In an interview, the strongest answers name the restriction exactly and give the example where it hurts. This table collects what we derived.

| Method | What it restricts | The case where it fails | How to notice it |
|---|---|---|---|
| Latent bottleneck, resampler | at most $MH$ averages per reading, chosen before the question | details at arbitrary places | accuracy on details against the number of latents |
| Linformer, Nyström | rank of the weight table | each token needs another single key, copying | error for sharp heads |
| Linear attention | about $d$ separable records per head | many facts, similar keys | recall against the number of pairs |
| Random features | score range | long queries and keys | variance $e^{\Vert q+k\Vert^2}-1$, measured on the final output |
| Hashing | only the most similar vectors, keys of equal length | flat attention, long keys | share of attention weight in the buckets |
| Block selection | the choice is made from a summary | one relevant token in a large block | needle test against block size |
| Token selection | a fixed number of keys, often shared by all heads | flat attention, many similar candidates | copying with distractors, per head |
| Eviction | the choice is final and made early | questions that arrive later | several questions on one context |
| Token merging | one vector per group | small objects, missing group sizes | with and without the size term |
| Memory layers, lookup tables | fixed knowledge, addressed by meaning or by words | knowledge that changes, paraphrases | share of slots used, tests on facts |

Two patterns run through all rows. *Averages fit flat attention, selections fit sharp attention.* And *a choice is only as good as its knowledge of the question.*

### When does each variant pay off?

Start with the real bottleneck. If it is the **size of an input that is not text**, such as pixels, points or video frames, learned queries or token merging are the natural tools, because neighbouring inputs repeat each other. If a **set** must be reduced to one vector, attention pooling is a small and robust addition. If the **time for long prompts** dominates, trained sparse attention or many windowed layers with a few global ones help. If the **memory during generation** is the limit, first shrink the entries by grouped-query or latent attention and fewer bits (Chapter 18), then replace some layers by windows or by layers with a fixed state, and evict only if questions cannot come late. If the model lacks **knowledge**, use retrieval if it changes and memory layers if it is stable.

And if texts are at most a few thousand tokens long, do nothing. Exact attention with a fast kernel is then usually the fastest and the best solution. One can check this with a small calculation. Take a text of $S$ tokens and a model of width $D$. In a causal model, the scores and the weighted sums together cost about $S^2D$ multiplications. The four projections of attention cost $4SD^2$, and a feed-forward layer with the usual factor 4 costs $8SD^2$. So the scores and sums become the larger part only when $S>12D$, for example above 49,000 tokens for $D$ = 4,096.

### A worked design question: one-million-token inputs

**“Classify DNA sequences of one million letters. The label depends on a few short motifs and on their distance from each other. Which architecture do you choose?”**

*Clarify.* How long are the motifs, and how exactly must the distance be known? How many examples are there? Is there one label per sequence? Suppose motifs of 10 to 20 letters, distances that matter to about 100 letters, one label, and 50,000 training sequences. (These numbers are assumptions for the example.)

*What does not work.* Full attention over $10^6$ letters needs $10^{12}$ scores per head and layer. Even without storing them this is too slow for training.

*The candidates.* A **Perceiver** with 512 latents reads the letters in $5\cdot10^8$ scores. But a single letter means nothing. A motif is a pattern of neighbours, and the first cross-attention sees letters one by one. So a convolution must come first. Also the latents must decide what to keep; this can work here, since the question is always the same. **Linear attention or a state-space model** runs over the full length with linear cost. Its state has a fixed size, so it can hold a few motifs with their places, and it reads the sequence once in each direction. **Random features** are a poor idea, because the task needs a sharp match between a few places. A **hierarchy** first detects motifs with convolutions of width 20 and reduces the length by a factor of 64. That leaves 15,625 positions, for which full attention costs $2.4\cdot10^8$ scores per head and layer.

*The choice.* I take the hierarchy, since it matches the structure of the problem: exact and local first, global afterwards. A state-space model is the second candidate, in case the reduction loses the exact distance. Positions after the reduction are 64 letters wide, which is within the tolerance of 100, but only just. So let the convolution also pass on where within its window the motif was found.

*How could I be wrong?* Build artificial sequences with two planted motifs at known distances and with false motifs as distractors. Measure the accuracy against the distance and against the number of distractors, for both architectures at equal training cost. If the hierarchy fails at small differences of distance, the reduction is too strong. If the state-space model fails with many distractors, its state is too small. This tests the restriction of each method directly. A count of operations would not show it.

*Before training on real data,* remove similar sequences between training and test set. DNA of related organisms is nearly identical, and a random split would leak the labels.

### Executable efficient-attention checks

The following program checks the statements of this chapter with random numbers: the mean and the variance of the positive features, exact recall with perpendicular keys and interference with too many, the full rank of a softmax over rank-one scores, the collision probability of a random plane, and proportional attention for five equal copies.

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

The two random checks use fixed seeds and so many samples that the allowed deviations are several standard errors wide. The other checks are exact up to rounding.

## Implementation laboratory

### A Perceiver for images

This program builds a small Perceiver with Fourier features and runs it on random “images” of 32 by 32 pixels. Follow the shapes. The input has the shape (batch, number of pixels, 3 colours + 34 position numbers). The 32 latents of width 64 are expanded for each image, read the pixels, pass through four self-attention blocks, and one output query reads them.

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

Three things should be noticed in the output. Shuffling the pixels together with their position features does not change the result. The same model accepts 4,096 inputs instead of 1,024, because no parameter depends on the number of inputs. (That it runs does not mean that it would be accurate at a new resolution.) And the last line shows a failure on purpose: with 4,096 random features, the largest error of an attention weight is 0.54, while the largest true weight is only 0.08. The vectors have a length of about 2 here, and the formula for the variance predicted this.

### Average the weights, then check the ratio

Why is the output of attention with random features biased, although each weight is right on average? Take the smallest case. There are two keys, 0 and 1, with the values 0 and 1, and the query is the number 0. Both exact weights are $e^0=1$, so the exact output is 1/2.

With one random feature, the estimated weight of the first key is always 1, because the exponent is zero for $q=k=0$. The second estimate is $U=e^{\omega-1/2}$ with a standard normal $\omega$, and its mean is 1. The output is

```math
\frac{1\cdot0+U\cdot1}{1+U}=\frac{U}{1+U}.
```

For $U=1$ this is 1/2. But its mean is not the value at the mean. The function $U/(1+U)$ bends downwards: a value of $U$ above 1 adds less than the same step below 1 takes away. For example, $U=0.5$ gives 0.333 and $U=1.5$ gives 0.600, with the average 0.467 instead of 0.5. This is Jensen's inequality for a function with negative second derivative, here $-2/(1+U)^3$. So the output is too small on average. With more features, $U$ varies less, and the bias shrinks.

### Laboratory: lower bounds, sparse selection, eviction and product keys

This program prints the numbers that the sections above quote from “the laboratory”. Part A finds the degree of the Taylor polynomial and the number of features, and checks the factorization for $d=3$. Part B measures how often block selection finds a needle. Part C compares the eviction rules. Part D checks the search with product keys. It takes a few seconds.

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

Each answer can be said in about half a minute.

**"How does a Perceiver handle huge inputs?"** It has a small array of learned vectors, the latents. They act as queries and read the whole input by cross-attention, which costs one score per pair of latent and input. All deep processing then happens among the latents, and its cost does not depend on the input size. Outputs of any size are produced the same way: output queries read the latents.

**"What does the Perceiver give up?"** Two things. It has no built-in knowledge of neighbourhood, so positions must be given as features, usually sines and cosines. And everything must pass through a fixed number of latents. They choose what to keep before they know what will be asked. Summaries survive well, and details at arbitrary places do not.

**"Optimize attention for long sequences. Which families do you know, and how do you compare them?"** *(Reported: Amazon, PracHub, 2025, in our wording.)* I separate three kinds. Exact kernels such as FlashAttention change nothing in the result and should be used first. Changes of the architecture reduce the storage: grouped-query or latent attention, windows, recurrent layers. Approximations change the function: low rank and kernel features suit flat attention, sparse selection suits sharp attention. I compare them at equal quality on copying and multi-fact tasks, and I measure time and memory, not operations.

**"Do efficient attention approximations replace standard attention?"** Low-rank, random-feature and hashing methods hardly appear in the large models whose configurations are public. Trained sparse attention does: since 2025, several of these models let each query read about 2,000 selected tokens and calculate exact attention on them. Others replace most layers by linear attention with a corrected memory and keep a few layers of ordinary or sparse attention.

**"Explain linear attention in one minute."** The softmax weight is an exponential of a dot product, which ties each query to each key. Linear attention replaces it by a dot product of two feature vectors. Then the query can be taken out of the sum. One sums key features times values once, and each query reads this table. The cost is linear and the state has a fixed size. The price is that all records share one table, so similar keys disturb each other.

**"What is trained sparse attention, for example in DeepSeek-V3.2?"** A small indexer scores all earlier tokens for each query. The query then attends exactly, but only to the 2,048 best ones. The indexer is first trained to imitate the attention of the frozen dense model, and then the whole model adapts to the selection. The search is still quadratic but very light, and the expensive part becomes linear.

**"How can a language model use more information than fits in its context?"** By memory across segments, such as cached states or memory tokens. By an external store of keys and values, searched by nearest neighbours. Or by retrieving documents and placing them in the prompt. The first loses detail, the second depends on the model version, and the third can be updated and cited, and it is the usual choice in products.

**"What is a Perceiver resampler, and what is a Q-Former?"** Both turn a varying number of image features into a fixed number of vectors for a language model, with learned queries and cross-attention. Flamingo's resampler returns 64 vectors. The Q-Former of BLIP-2 has 32 queries, uses self-attention among them, and is trained first to match images with captions. Both risk losing small details such as text in the image.

**"In a recommender with cross-attention between a user's history and a candidate item, what are Q, K and V?"** *(Reported: TikTok, PracHub, 2025, in our wording.)* One natural choice: the candidate is the query, the past items give keys and values. The result is one summary of the history that is specific to this candidate, at the cost of one reading per candidate. The other choice: a few learned vectors read the history once, independent of the candidate. This is a latent bottleneck. It is cheaper, because the summary can be reused for all candidates, but it must decide what matters before seeing them.

**"Why does token merging add the logarithm of the group size to the score?"** A merged token stands for several originals. In full attention each of them would add its own exponential to the sum. Multiplying the exponential by the group size is the same as adding its logarithm to the score. For identical tokens this is exact.

## Hard interview questions with worked answers

Questions on this topic test three skills: counting cost correctly, saying what an approximation loses, and knowing why most variants did not replace standard attention. Try each question before you read the answer.

**Q1 (math). "Give the cost of a Perceiver with $`N`$ inputs, $`M`$ latents of width $`D`$, and $`L`$ latent layers."**

*Reading.* The latents compute $MN$ scores per head. Each score is a dot product of the head width, and the heads together have the width $D$, so the scores cost $MND$ multiplications and the weighted sums the same. The keys and values must be calculated for every input, about $2ND_{\text{in}}D$.

*Thinking.* Each latent layer costs about $2M^2D$ for attention and a constant times $MD^2$ for the projections and the feed-forward network. Neither contains $N$.

*Together.* $O(MND+ND_{\text{in}}D+L(M^2D+MD^2))$, against $O(L(N^2D+ND^2))$ for a Transformer on the inputs. With $N=50{,}176$, $M=512$ and $D=1{,}024$, the scores of the cross-attention cost 26 billion multiplications, and those of one full layer 2.6 trillion.

*Price.* All information passes through $M$ vectors. More latents, more heads, repeated reading, or output queries that also see the input at their place soften this. (Perceiver IO's output queries read the *latents*, not the input. They can carry local input features themselves.)

**Q2 (math). "How do Performers approximate softmax attention, and is the approximation unbiased?"**

*Idea.* Write the exponential as a mean over random vectors. With $\phi_\omega(x)=\exp(\omega^\top x-\Vert x\Vert^2/2)$ and a standard normal $\omega$, the mean of $\phi_\omega(q)\phi_\omega(k)$ is $\exp(\Vert q+k\Vert^2/2-\Vert q\Vert^2/2-\Vert k\Vert^2/2)=e^{q^\top k}$. This uses only the formula $\mathbb E[e^g]=e^{\sigma^2/2}$ for a normal number $g$.

*Bias.* Each weight is unbiased. The output is a ratio of two estimates and is biased, but the bias disappears with more features.

*Why positive.* Sines and cosines also have the right mean but can give negative weights, and the normalizer can come close to zero.

*Failure.* The relative variance per feature is $e^{\Vert q+k\Vert^2}-1$. In the program below, with $d=16$ and coordinates of standard deviation 0.3, the relative standard deviation of one feature is 3. With 0.6 it is 115, and the average of 200,000 features still misses the exact value by 29 percent. The approximation is bad exactly where attention is sharp.

**Q3 (depth). "Linformer projects keys and values along the sequence to a fixed length. What does this assume, and what does it break?"**

*Assumption.* The rows of the attention table can be written as mixtures of a few patterns, so the table has nearly low rank.

*Breaks.* Causality, because each mixed key contains future positions. Free length, because the projection has one column per position. And sharp heads: a table in which each token looks at one other token is a permutation, all its singular values are equal, and no low rank fits. In the program, the best table of rank 32 has a relative error of 0.17 for a smooth table of size 256 and of 0.94 for a sharp one.

*Follow-up: “But the scores have rank $`d`$, so the attention has rank $`d`$?”* No. The exponential acts on each entry and can raise the rank to the full size. With scores that are products of two numbers, the result is a Vandermonde matrix with full rank.

**Q4 (depth). "How does Transformer-XL reuse memory across segments, and why is the cached memory detached from the graph?"**

*Mechanism.* Each layer keeps the hidden states of the previous segment. The current queries read them as additional keys and values. Since each layer reaches one segment farther back, information can travel over about the depth times the segment length.

*Detached.* If the gradient flowed into the old states, one step would have to keep the calculation of all earlier segments in memory. The cut bounds memory and time, like truncated backpropagation through time (Chapter 15, Q4). The matrices $W_K$ and $W_V$ still receive a gradient, because they are applied to the old states in the current step.

*Consequence.* The model learns to use old states but is never trained to store something for a later segment.

*Positions.* The same state appears at different places relative to different segments, so absolute position numbers would contradict each other. Therefore the model uses relative positions (Chapter 17).

**Q5 (breadth). "Sparse attention patterns: what do Longformer and BigBird do, and what guarantees do they claim?"**

Longformer gives every token a window and lets a few global tokens, for example those of the question, read everything and be read by all. BigBird adds a few random links. For a fixed window the cost is linear in the length. Zaheer et al. (2020) proved that this pattern keeps two properties of full Transformers: it can approximate continuous functions on sequences, and it is Turing complete. The global tokens are the reason, since they connect everything in two steps. These are statements about what can be represented with enough layers and suitable weights. They say nothing about learning or about quality at a given size. Both are encoder designs. In a causal model, a global token at the start cannot see later text and connects nothing (Chapter 17).

**Q6 (depth). "Why did efficient-attention approximations not replace exact attention in large language models?"**

*The gain was smaller than it looked.* At usual lengths the feed-forward layers and projections cost more than the scores. FlashAttention removed the memory problem and made exact attention fast.

*The loss was in the wrong place.* Averages and random features fail for sharp attention, which is what copying, retrieval and learning from examples in the prompt need.

*They did not fit the use.* Some cannot be causal, and some cannot work with a key-value cache. The usual benchmark of that time, Long Range Arena, consists of classification tasks with 1,000 to 16,000 tokens and does not test how a language model copies from its prompt.

*Hardware.* GPUs prefer dense blocks. Fewer operations at scattered places can take longer.

*What survived.* Windows between global layers, linear layers with corrected memory in hybrids, and, since 2025, trained selection followed by exact attention, with its own fast kernels.

**Q7 (depth). "Long context or retrieval: how do you choose for a question-answering system over a large document collection?"**

*Retrieval* scales to any collection, keeps each request cheap, can show its sources and can respect access rights. It fails if the search misses the passage, or if the answer must be combined from many documents.

*Long context* can read whole documents and connect distant parts. It costs prefill time and cache for every request, accuracy can fall in the middle of long texts, and a large collection does not fit anyway.

*Usually both.* Retrieval narrows the collection to a few whole documents, and the long context reads them. Decide with separate measurements: how often is the needed passage found, and how often is the answer right when it is present (Chapter 34).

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

**Q8 (math). "Is there a fundamental reason linear-time approximations of softmax attention fail?"**

*Yes, for sharp attention and small errors.* Alman and Song (2023) consider head widths proportional to $\log n$ and entries of size at most $B$. If $B$ grows more slowly than $\sqrt{\log n}$, nearly linear time is possible. At a constant times $\sqrt{\log n}$, no algorithm with time $n^{2-\delta}$ exists, unless SETH is false.

*Why the border is there.* The scores have the size $B^2$. If this is smaller than $\log n$, no key can dominate $n$ others, and a polynomial of low degree approximates the exponential. A polynomial of a dot product is a dot product of longer feature vectors, with $\binom{d+g}{g}$ features for degree $g$. For scores between −1 and 1, degree 5 gives an error of 1 percent. For −8 to 8 it is degree 30 and, with $d=16$, about $10^{12}$ features.

*What it does not say.* It is conditional and about the worst case. Flat heads of a trained model can be approximated, and a trained selection can work on real texts.

**Q9 (design). "Compare NSA, MoBA and DeepSeek Sparse Attention."**

*Common.* Each query chooses a few keys and then calculates exact attention on them.

*MoBA* scores blocks by their mean key. No new parameters, easy to switch on and off, and a single relevant token is diluted: the needed margin grows with the square root of the block size.

*NSA* learns block summaries, attends to all of them, reads the best blocks in full, and adds a window. Heads that share keys share the choice. It is trained from the beginning.

*DSA* scores every token with a small network and reads the best 2,048. No dilution, but a quadratic light step. It can be added to a finished dense model in two stages.

*Later.* DeepSeek-V4 first compresses four tokens into one entry and then selects. MiniMax-M3 chooses blocks of 128 by their best key.

**Q10 (debugging). "After enabling KV-cache compression, single-turn QA is unchanged but multi-turn chat degrades on questions about the document. Why?"**

*Cause.* The rule decides from the attention of the last prompt tokens. In a single turn the question stands there, so the evidence is kept. In a conversation the later questions do not exist yet. In our laboratory the wanted token is kept in 100 percent of the trials in the first case and in 12 percent, the share of the budget, in the second.

*Test.* Repeat the multi-turn test with the full cache, and with a cache that is chosen anew for each question. If the second repairs it, the early choice is the cause.

*Repairs.* Keep the full cache in slower memory and choose again at each turn. Or load selectively without deleting. Or give the document a larger budget. And add tests with late questions before deployment.

**Q11 (math). "Why can product-key memory search a million keys with about two thousand dot products, exactly?"**

A key is a pair of half-keys from two lists of 1,024, and the score of a pair is the sum of two half-scores. If a pair is among the best $k$, its first half must be among the best $k$ first halves. Otherwise $k$ better first halves with the same second half would give $k$ better pairs. The same holds for the second half. So one calculates 2,048 half-scores, takes the best $k$ of each list and compares $k^2$ sums. The result is exact. The condition is that the score is a sum over the two halves. A cosine of the whole key would not decompose in this way.

**Q12 (depth). "Does a compressive memory like Infini-attention let a model use a million tokens of context?"**

It lets the model *read* them with constant memory. What it can recall is limited by a matrix of the size of the head width: about $d$ well separated pairs before the interference, of typical size $\sqrt{(N-1)/d}$, reaches the size of the values. A passkey is one fact among filler and fits. A hundred names with a hundred phone numbers do not. Writing only the error reduces the interference of similar keys but does not enlarge the matrix. So ask for a test with many facts from the distant past, not with one.

**Q13 (breadth). "Tokenisation is a fixed preprocessing step. What do byte-level patching and dynamic chunking change?"**

They make the number of units that the large network sees depend on the data. BLT cuts where a small byte model is uncertain about the next byte. H-Net learns the cuts from the change between neighbouring states. The reported advantages are robustness to misspellings, better behaviour for languages and data that tokenizers handle badly, and equal or better quality at equal cost. The disadvantages are variable patches in a batch, more parts in training and serving, and a large network that has not yet seen the latest bytes of an unfinished patch.

### More questions, with recent results

**Q14 (math). "Two latents read four inputs with one head. Which inputs can they not distinguish? Does a second head help?"**

*One head.* The results are $z=Pv$ with a 2 by 4 table $P$. Two inputs give the same latents exactly if their difference lies in the null space of $P$, which has at least the dimension 2. In the example of this chapter these are the changes (1, −1, 0, 0) and (0, 0, 1, −1).

*A second head* adds two more rows with its own weights. If all four rows are independent, the null space contains only 0 and nothing is lost.

*Careful.* This assumes that the keys do not depend on the values $v$. If they do, the weights change with the input and carry information themselves.

**Q15 (implementation). "Implement attention from scratch that also works for queries and keys of different number. How do you test it, and what would you change for long sequences?"** *(Reported in similar form: Anthropic, PracHub, 2025, in our wording.)*

*Shapes.* Queries $(\dots,M,d)$, keys $(\dots,N,d)$, values $(\dots,N,d_v)$. Scores $(\dots,M,N)$, divided by $\sqrt d$. The mask is added before the softmax, and the softmax runs over the keys. Define what a row without any valid key returns, for example zeros, since the softmax of only −∞ gives NaN.

*Tests.* Comparison with a double loop. Rows of weights sum to 1. Shuffling keys and values together changes nothing. Hidden keys have no influence: change their values and compare. Very large scores give no overflow. Gradients agree with finite differences.

*Long sequences.* First an exact tiled kernel. Then, for a decoder, windows or selected tokens. Test the selected version against the masked full version, as in our program.

**Q16 (depth). "Derive why the transformer layer is quadratic, and tell me when this actually matters."** *(Reported in similar form: LinkedIn, PracHub, 2026, in our wording.)*

*Count.* For $S$ tokens of width $D$, the projections cost $4SD^2$, a feed-forward layer with factor 4 costs $8SD^2$. The scores and weighted sums cost $2S^2D$, or $S^2D$ if the causal half is used.

*Compare.* $S^2D>12SD^2$ means $S>12D$. For $D=4{,}096$ this is about 49,000 tokens. Below this, attention scores are not even half of the operations.

*Generation.* Per new token, the model reads the whole cache, $2SD_{kv}$ numbers per layer, where $D_{kv}$ is the total width of the keys. Here memory traffic matters long before the operations do. So the cache is attacked first, by fewer key heads, fewer bits, windows and selection.

**Q17 (design). "Your vision-language model answers general questions well but cannot read small text in screenshots. It uses 32 learned queries. What do you do?"**

*Hypothesis.* The 32 queries are chosen before the question is known and keep a summary. Or the text is already lost before, because the image was reduced to a small resolution.

*Separate them.* Train a small probe to read the text from the encoder features and another one from the 32 outputs. If the first succeeds and the second fails, the queries are the bottleneck. If both fail, the resolution is.

*Repairs for the queries.* More of them. Pass the image tokens themselves, joined in groups of four. Let the queries see the user's question. *For the resolution:* cut the image into tiles.

*Cost.* 1,000 image tokens instead of 32 lengthen each prompt and the cache. Measure the accuracy on small text against the number of tokens and choose the point that the latency budget allows.

**Q18 (debugging). "A sparse-attention model matches the dense one in perplexity but fails to copy a long identifier from the context. Where do you look?"**

*Why perplexity hides it.* Only few tokens depend on exact copying. If they are one percent of all tokens, a large loss on them changes the average little.

*Look at the selection.* For each token of the identifier, is its source among the selected ones? Compare four choices: all tokens, the ideal choice per head, the ideal choice shared by all heads, and the indexer's choice. The differences show whether the budget, the sharing or the imitation is to blame.

*Repairs.* A larger budget. A few extra tokens chosen by the copying heads alone, as a paper of December 2026 suggests. Training examples with many similar identifiers. In a block design, smaller blocks or the score of the best key.

**Q19 (research). "A new paper claims linear-time attention without loss of quality. Which three questions do you ask?"**

*First:* is the function the same or another one? If it approximates the softmax, how large is the error for heads with sharp attention? By the lower bound, there must be inputs on which it fails, as long as SETH holds and small errors are required.

*Second:* which tests? I want copying, several facts at once with similar distractors, and questions that arrive late, at several lengths, and the same training budget for the baseline.

*Third:* compared with which kernel? Time and memory must be measured against an optimized exact implementation at the lengths that matter, including the memory of the cache.

**Q20 (depth). "Your memory layer has one million slots, but most of them are never used. Why, and what can you do?"**

*Why.* Only selected slots get a gradient. Queries that lie close together choose the same slots, and these improve and become even more attractive. The others never learn. It is the same loop that makes a router collapse onto a few experts (Chapter 20).

*What to do.* Spread the queries: normalize them over the batch, use several heads with separate queries, start the keys at the scale of the queries. In the original paper, batch normalization raised the used share from 26 to 80 percent. Watch the share of used slots and the entropy of the usage. Use an optimizer that treats rows without gradient correctly: with momentum, a row may continue to move although it was not selected.

**Q21 (systems). "We evict 80 percent of the cached tokens and the server still cannot take more requests. Why?"**

The memory is managed in pages. A page is free only if all its tokens are gone. With 16 tokens per page and random deletion this happens with probability $0.8^{16}=0.028$. So 80 percent deletion frees about 3 percent. Either move the survivors into full pages and keep their logical positions in a separate list, or let the rule choose whole pages. Check also whether other requests share the prefix, since then the pages must stay. And check whether the scoring forced the server to use a slower attention kernel that writes out the weights.

**Q22 (math). "Attention with positive features gives every key a positive weight. Show that a head with ELU plus one cannot become arbitrarily sharp by making the query longer."**

For large $c$, the coordinates of $\mathrm{elu}(cq)+1$ are $cq_i+1$ where $q_i>0$ and tend to 0 where $q_i< 0$. So $\phi(cq)\approx cq^+$, where $q^+$ is the vector of the positive parts. The factor $c$ cancels in the normalized weights. They approach $\frac{(q^+)^\top\phi(k_j)}{\sum_l(q^+)^\top\phi(k_l)}$, which depends only on the direction. In the softmax, the ratio of two weights is $e^{cq^\top(k_1-k_2)}$ and grows without limit. In our program the matching key had the weight 0.0011 for every length of the query, against 0.9993 for the softmax.

## Exercises

The first eight exercises repeat the main calculations. The others go from easy to hard. The numbers are checked by a program at the end.

**Exercise 21.1.** A video of 16 frames at $224\times224$ with $16\times16$ patches gives how many tokens? Compare one layer of full attention with a Perceiver encoder with 256 latents.

*Solution.* Each frame has 14·14 = 196 patches, so there are 16·196 = 3,136 tokens. Full attention needs 3,136² = 9.8 million scores per head. The cross-attention needs 256·3,136 = 802,816, about 12 times fewer. Each latent layer adds 256² = 65,536.

**Exercise 21.2.** Why is a Perceiver's output invariant to permuting its input array, and when is that a problem?

*Solution.* Each latent forms a sum over the inputs, and the weight of an input depends only on its own content. Reordering the terms does not change the sums. All later steps see only the latents. It is a problem whenever the order means something. Without position features, a picture would be a bag of colours. With them, the position is part of the content, and shuffling the rows is harmless.

**Exercise 21.3.** Show that Linformer's sequence-dimension projection cannot be used directly in a causal decoder.

*Solution.* A mixed key is $\sum_jE_{mj}k_j$ over all positions $j$. A query at position $i$ compares itself with this sum, which contains keys with $j>i$. A mask can remove whole mixed keys but not a part of one. One would need another projection for every $i$, and then the saving is gone. (Mixing only within finished blocks of the past is allowed. Compressed sparse attention does this.)

**Exercise 21.4.** How many monomial features does a degree-4 polynomial factorisation of attention need for head dimension 64, and how does that compare with a context of 100,000 tokens?

*Solution.* $\binom{68}{4}$ = 814,385 features, eight times the number of tokens. The sum over keys costs 100,000·814,385 multiplications per value coordinate, while exact attention costs about 100,000² for this. So the factorization is slower here. It pays only for small widths, small score ranges and much longer texts.

**Exercise 21.5.** With 8,192 cached tokens, MoBA blocks of 512 and top-3 selection plus the current block, what fraction of keys does a query in the last block attend to?

*Solution.* At most four blocks of 512, so 2,048 of 8,192 keys, 25 percent. With 64 blocks and three selected ones, the share is 3/64 = 4.7 percent, which is the sparsity of 95.3 percent quoted by the authors.

**Exercise 21.6.** In NSA with $l=32$, $d=16$, $l'=64$, $n=16$ and $w=512$, how many key–value entries does one decoding step load for a 64K-token cache? (Here $l$ is the block length of the summaries, $d$ their step, $l'$ the length of a selected block, $n$ their number and $w$ the window.)

*Solution.* There are (65,536 − 32)/16 = 4,094 full summaries, or 4,096 if one counts one per step. The selected blocks give 16·64 = 1,024 and the window 512. Together this is about 5,632, as the authors state, against 65,536: a factor of 11.6.

**Exercise 21.7.** A needle key exceeds unit-variance distractors by margin $m$. Show that its block's mean-pooled score has signal $m/B$ and noise standard deviation about $1/\sqrt B$, and give the margin needed for detection among $n/B$ blocks.

*Solution.* The score of the block is $(m+\varepsilon_1+\dots+\varepsilon_B)/B$ with independent noise of variance 1. The variance of the sum is $B$, so the variance of the mean is $B/B^2=1/B$. The other blocks have the same noise without the signal. The largest of $n/B$ normal numbers with standard deviation $1/\sqrt B$ is about $\sqrt{2\ln(n/B)/B}$. The condition $m/B\ge\sqrt{2\ln(n/B)/B}$ gives $m\ge\sqrt{2B\ln(n/B)}$ if only one block is kept. With $k$ blocks, replace $n/B$ by $n/(Bk)$.

**Exercise 21.8.** Prove that the product-key candidate set contains the exact top-$`k`$.

*Solution.* Let the pair $(i,j)$ be among the best $k$, and suppose that $c_i$ is not among the best $k$ first halves. Then at least $k$ first halves have a larger half-score. Each of them, combined with the same second half $j$, has a larger total. So at least $k$ pairs are better than $(i,j)$, a contradiction. The argument for the second half is the same.

### Warm-up

**Exercise 21.9.** In the strip example, let the brightness values be 4, 4, 4 and 20. Calculate the two latents. Give another strip with the same latents.

*Solution.* First latent: (3·4 + 3·4 + 4 + 20)/8 = 48/8 = 6. Second: (4 + 4 + 12 + 60)/8 = 80/8 = 10. Any strip with the same sums per side works, for example (0, 8, 12, 12).

**Exercise 21.10.** Which of these functions of a set of numbers are permutation invariant, which are equivariant: the maximum, subtracting the mean from each number, sorting, the number of elements above the mean?

*Solution.* The maximum and the count are invariant. Subtracting the mean is equivariant. Sorting is invariant: the sorted list is the same for every order of the input, although it is itself a list.

**Exercise 21.11.** A Fourier position code for an axis with 32 pixels shall separate direct neighbours as well as possible. What is the highest useful frequency in the convention $\sin(\pi fx)$ with $x$ between −1 and 1? What happens at twice this frequency?

*Solution.* 32/2 = 16. The step between pixels is 2/32, so the angle changes by $\pi\cdot16\cdot2/32=\pi$, half a turn. At frequency 32 the angle changes by a full turn, and all pixels get the same values.

**Exercise 21.12.** An ISAB with 16 inducing points works on 2,000 elements. How many scores per head does it need, and how many does full self-attention need?

*Solution.* 2·16·2,000 = 64,000 against 4,000,000, about 62 times fewer.

**Exercise 21.13.** Linear attention without a feature map has seen the keys (1, 0) and (0, 1) with the values 4 and 10. The query is (3, 1). Calculate the normalized output directly and with the two sums.

*Solution.* Directly: the weights are 3 and 1, so (12 + 10)/4 = 5.5. With the sums: $S=(4,10)$ and $z=(1,1)$. The query gives (3·4 + 1·10)/(3 + 1) = 5.5.

**Exercise 21.14.** Two vectors have an angle of 30 degrees. With what probability do they get the same bits for 1 and for 5 random planes?

*Solution.* 1 − 30/180 = 0.833 and $0.833^5\approx0.402$.

**Exercise 21.15.** Three identical tokens and one other token have the scores 1, 1, 1 and 2. Merge the three. What must be added to the score of the merged token, and what is its weight then?

*Solution.* Add ln 3 = 1.099. The weights before the division are 3e = 8.155 and e² = 7.389. The merged token gets 8.155/15.544 = 0.525. Without the correction it would get 2.718/10.107 = 0.269.

**Exercise 21.16.** An indexer with two heads has the products 3 and −2 for token A and 1 and 1 for token B. The head weights are 0.5 and 2. Which token gets the higher score? Would the result change without the ReLU?

*Solution.* A: 0.5·3 + 2·0 = 1.5. B: 0.5·1 + 2·1 = 2.5. B wins. Without the ReLU, A would get 1.5 − 4 = −2.5, and B still wins, by more.

### Calculations and derivations

**Exercise 21.17.** A video model has 20 frames with 1,024 tokens each. A resampler returns 512 vectors. How many scores does one head of the resampler calculate, and by how much does the cache of the language model shrink for the image part?

*Solution.* 512·20,480 = 10.5 million scores. The language model stores 512 instead of 20,480 entries per layer, 40 times fewer.

**Exercise 21.18.** Count the numbers that the latents hold for $M=512$, $D=1{,}024$ and compare with an image of 224 by 224 pixels and 3 colours. Does the result show that nothing is lost?

*Solution.* 512·1,024 = 524,288 numbers against 150,528. There is more room than needed. But this shows nothing. Each head gives only averages, the latents also hold intermediate results, and training stores only what reduces the loss.

**Exercise 21.19.** Show that the score table of queries (1, 0), (0, 1), (1, 1) with keys (0, 0), (1, 0), (0, 1) has rank 2, and calculate the rank of its entry-wise exponential.

*Solution.* The scores are the rows (0, 1, 0), (0, 0, 1) and (0, 1, 1). The third row is the sum of the first two: rank 2. The exponentials are (1, e, 1), (1, 1, e) and (1, e, e). The determinant is 1·(e − e²) − e·(e − e) + 1·(e − 1) = 2e − e² − 1 = −(e − 1)², about −2.95. It is not zero, so the rank is 3.

**Exercise 21.20.** Use the formula for the relative variance to find how many random features are needed for a relative standard deviation of 0.1, for a query and a key of length 1 in the same direction and at 90 degrees.

*Solution.* We need $(e^{\Vert q+k\Vert^2}-1)/r=0.01$. In the same direction $\Vert q+k\Vert^2=4$, so $r=100\cdot53.6=5{,}360$. At 90 degrees it is 2, and $r=639$. For length 2 in the same direction one would need 889 million.

**Exercise 21.21.** Prove that the positive random feature estimate has no error at all if $k=-q$. Is this useful?

*Solution.* Then $q+k=0$ and the product is $\exp(\omega^\top0)\cdot e^{-\Vert q\Vert^2}=e^{q^\top k}$ for every $\omega$. The formula also gives the variance $e^0-1=0$. So the smallest weights are estimated best. This explains why positive features are better than sines and cosines for small weights. But the output is dominated by large weights, where the method is worst.

**Exercise 21.22.** Derive the size of the interference if the keys are random directions with $d=256$ and 1,025 pairs with values of length 1 are stored. How many pairs may one store if the interference should be at most 0.25?

*Solution.* $\sqrt{1{,}024/256}=2$, twice the size of the wanted value. For 0.25 we need $(N-1)/256\le0.0625$, so $N\le17$.

**Exercise 21.23.** In the Hopfield example with the patterns (1, 1) and (1, −1), find the end state for $\beta=2$ up to three digits, and its energy trend.

*Solution.* The second coordinate must satisfy $w=\tanh(2w)$. Starting from 0.3: 0.537, 0.791, 0.919, 0.951, 0.956, 0.957, 0.957. So the state is (1, 0.957), close to the first pattern but not equal, because the softmax still gives the second pattern a weight of 0.021. The energy falls in every step.

**Exercise 21.24.** A memory of keys and values is updated by the delta rule with step 1. The keys are (1, 0) and (0.6, 0.8), the values 5 and 1. Write both once. What does the memory return for each key? Repeat the first write. What now?

*Solution.* After the first write, $S=(5,0)$. For the second key it returns 3, the error is −2, and $S=(5-1.2,\ -1.6)=(3.8,-1.6)$. The second key now returns 3.8·0.6 − 1.6·0.8 = 1, as wanted, and the first returns 3.8. Writing the first again with the error 1.2 gives (5, −1.6). The first key returns 5 and the second 3 − 1.28 = 1.72. Repeated rounds come closer to the exact solution (5, −2.5).

**Exercise 21.25.** A kNN-LM has $\lambda=0.25$. For 95 percent of the words the mixture raises the loss by 0.02. For 5 percent it lowers it by 1. How does the average loss change, and why may the generated text not improve?

*Solution.* 0.95·0.02 − 0.05·1 = −0.031. The perplexity falls by about 3 percent. But 19 of 20 words are predicted slightly worse, and in a long generated text these small errors add up.

**Exercise 21.26.** Use the entropy rule on the letter model of the chapter. After an “a”, the letters t, n and w follow 21, 9 and 6 times. Calculate the entropy in bits.

*Solution.* The probabilities are 0.583, 0.25 and 0.167. The entropy is 0.583·0.778 + 0.25·2 + 0.167·2.585 = 0.454 + 0.5 + 0.431 = 1.38 bits. The program prints 1.4.

### Code and diagnosis

**Exercise 21.27.** Someone tests a set encoder by shuffling the input and gets different outputs. The model has no position features. Name four possible causes.

*Solution.* Dropout is active. The padding mask was not shuffled together with the elements, or is missing. The encoder is equivariant, and the test compared the rows without reordering them. Batch statistics are used in a normalization layer. Small differences around one millionth come from another order of rounding and are harmless.

**Exercise 21.28.** A block-sparse layer trained with mean-pooled block scores leaks the future: the training loss is unrealistically low. Where is the mistake likely to be?

*Solution.* The block that contains the query was scored by the mean of all its keys, including later ones. Then the choice depends on the future, even if the attention inside is masked. The current block must always be included without a score, or its mean must run only over earlier tokens. Test: change a later token and check that no earlier output changes.

**Exercise 21.29.** You see that the performance of random features in training depends strongly on the random seed. What do you measure, and what do you try?

*Solution.* Measure the lengths of queries and keys during training. If they grow, the variance grows exponentially. Compare the attention output with exact attention on a few batches, not the kernel values alone. Try orthogonal draws, new draws after a number of steps, normalized queries and keys, and more features. If the heads need sharp attention, change the method.

**Exercise 21.30.** The cache keeps a window of 256 tokens and the 256 entries with the largest accumulated attention. Early tokens are kept far more often than late ones. Is this a sign of importance?

*Solution.* Not necessarily. An early token has been seen by more queries, so its sum is larger. Divide by the number of queries that could see it. Also, the first tokens are attention sinks: they receive much weight without carrying information, although they must be kept for the stability of the model.

### Harder questions

**Exercise 21.31.** Show that $`\mathrm{ISAB}`$ is equivariant and that a mean over its outputs is invariant. Which property is lost if the inducing points are replaced by the first $M$ elements of the set?

*Solution.* $H=\mathrm{MAB}(I,X)$ sums over the rows of $X$ and does not change under reordering. Row $i$ of $\mathrm{MAB}(X,H)$ depends only on $x_i$ and $H$, so the rows move with the elements. A mean over rows does not depend on their order. If the first $M$ elements serve as queries, $H$ depends on which elements stand in front. Both properties are lost.

**Exercise 21.32.** In the reduction from perpendicular vectors to attention, the output with a partner is at least $1/(n+1)$ and without one at most $0.25/(n+0.25)$. With what accuracy must attention be calculated so that the test still works? What follows for a model that calculates in 16-bit numbers with $n$ = 100,000?

*Solution.* The gap is about $0.75/n$, so an error below about $0.37/n$ is enough. For $n$ = 100,000 this is 0.0000037. The relative accuracy of bf16 is about 0.4 percent, but the outputs in question are themselves small, so the relative gap of a factor of four remains visible, as long as the sum does not lose the small terms. The point of the exercise: the lower bound needs an absolute error that shrinks with $n$. For a coarser error it says nothing.

**Exercise 21.33.** A cache rule keeps a share $f$ of the tokens. The kept ones form random runs of $\ell$ consecutive tokens. The pages have 16 tokens. Estimate the share of empty pages for $f$ = 0.1 and $\ell$ = 1, and explain why longer runs help.

*Solution.* For single tokens it is $0.9^{16}=0.185$. For runs of $\ell$, the kept text consists of $fT/\ell$ runs. A run touches on average $(\ell+15)/16$ pages. For $\ell$ = 16 that is about 1.94 pages. With $0.1/16$ runs per token, or 0.1 runs per page, the expected number of touches per page is 0.194. If runs are placed at random, a page stays untouched with probability of about $e^{-0.194}=0.82$. The smoothing of SnapKV, which selects neighbours together, therefore also helps the memory manager.

**Exercise 21.34.** Design an experiment that separates two explanations of why a resampler with 32 queries is worse than one with 256 on document questions: too little room, or training that does not use the room.

*Solution.* Train both from scratch, and also a third one that starts from the trained model with 256 queries and is reduced to 32 by distillation. If the third is clearly better than the 32 trained directly, the room was sufficient and training was the problem. Add an upper bound: train the 32 queries for one fixed small set of documents until they reconstruct it. If they can, the room is there for this amount of content. Give the queries the question in a fourth model. If this closes the gap, neither room nor optimization was the limit but the missing knowledge of the question. In our small experiment, longer training helped 2, 4 and 8 latents but not a single one, and the question closed the gap completely.

## Check the hand calculations

The program repeats the numbers that were calculated by hand in the text, the answers and the exercises. It stops with an error if one of them is wrong.

```python
from math import acos, comb, cos, exp, log, log2, pi, sin, sqrt, tanh

def near(x, y, tol=0.006):
    x, y = (v if isinstance(v, (list, tuple)) else [v] for v in (x, y))
    return len(x) == len(y) and all(abs(a - b) <= tol * abs(b) + 1e-9
                                    for a, b in zip(x, y))

# The strip, its double, and the cost table.
def latents(v):
    left, right = v[0] + v[1], v[2] + v[3]
    return [(3 * left + right) / 8, (left + 3 * right) / 8]
assert latents([8, 16, 0, 8]) == latents([12, 12, 4, 4]) == [10, 6]
assert latents([4, 4, 4, 20]) == latents([0, 8, 12, 12]) == [6, 10]
N, M = 224 * 224, 512
assert (N, M * N, 24 * M * M, N * N) == (50_176, 25_690_112, 6_291_456, 2_517_630_976)
assert near([N * N / (M * N + 24 * M * M), M * N * 1024 / 1e9, N * N * 1024 / 1e12],
            [79, 26.3, 2.58])
assert near([sin(-0.75 * pi), cos(-0.75 * pi), sin(-0.25 * pi)], [-0.707] * 3)
assert 2 * (2 * 64 + 1) == 258 and 2 / 224 < 0.01
assert (0.75 * 10 + 0.25 * 6, 0.25 * 10 + 0.75 * 6) == (9, 7)
assert 256 * 1024 == 262_144 and near(0.4 + 0.6 / 8, 0.475)
assert (32 * 768, 257 * 1024, 20 * 1024 / 512) == (24_576, 263_168, 40)
# Low rank, random features, hashing.
e = exp(1)
assert near((e - 1) * (e**2 - 1) * (e**2 - e), 51.3)
assert near([exp(16) - 1, sqrt((exp(16) - 1) / 1e4), sqrt((exp(8) - 1) / 100)],
            [8.89e6, 29.8, 5.46])
assert near([(1 - 20 / 180) ** 4, 0.5**4], [0.624, 0.0625])
# Lower bounds and features.
assert [comb(16 + g, g) for g in (3, 5, 8)] == [969, 20_349, 735_471]
assert near([comb(31, 15) / 1e6, comb(46, 30) / 1e9], [301, 991])
assert comb(4, 2) == 6 and comb(9, 6) == 84 and near(2 - 1 / 64, 1.984)
# Sparse attention.
assert 65_536 // 16 + 16 * 64 + 512 == 5632 and near(65_536 / 5632, 11.6)
assert near([3 * 512 / 32_768, 2048 / 131_072], [0.0469, 1 / 64])
assert near([16 * 131_072 * 1000 / 1e9, 480 * 131_072 * 15_000 / 1e9], [2.1, 943.7])
assert (2**20 // 128, 2**20 // 4, 2048 * 8) == (8192, 262_144, 16_384)
assert near([sqrt(B * 2 * log(8)) for B in (16, 64, 256)], [8.16, 16.3, 32.6])
assert sorted((a + b for a in (5, 2, 1) for b in (4, 3, 0)), reverse=True)[:2] == [9, 8]
# Memories.
assert near([sqrt(16 / 64), sqrt(64 / 64), sqrt(1024 / 256)], [0.5, 1, 2])
assert 1 * 2 + 0.5 * -1 == 1.5 and 2 + 0.5 * -2 == 1
assert near([tanh(1.2), tanh(4 * tanh(1.2)), tanh(0.15)], [0.834, 0.997, 0.149])
assert near(0.25 + 0.75 * 0.1, 0.325)
assert near([-log(0.1), -log(0.325), -log(0.6), -log(0.45)], [2.30, 1.12, 0.51, 0.80])
# Merging, pages, bytes, bias.
assert near([(9 * 12 + 4) / 10, (3 * 12 + 4) / 4], [11.2, 10])
assert near([0.9**16, 0.8**16], [0.185, 0.0281], 0.01)
assert 2 * 16_384 * 8 * 128 * 2 == 64 * 2**20
assert near([0.5 / 1.5, 1.5 / 2.5, (0.5 / 1.5 + 0.6) / 2], [0.333, 0.6, 0.467])
assert 12 * 4096 == 49_152 and 10**6 // 64 == 15_625 and near(15_625**2, 2.44e8)
# Exercises.
assert (16 * 196, 3136**2, 256 * 3136) == (3136, 9_834_496, 802_816)
assert comb(68, 4) == 814_385
assert near([(65_536 - 32) / 16, 64_000 / 4e6 * 62.5], [4094, 1])
assert (3 * 4 + 1 * 10) / (3 + 1) == 5.5
assert near([150 / 180, (150 / 180) ** 5], [0.833, 0.402])
assert near([3 * e, e**2, 3 * e / (3 * e + e**2), e / (e + e**2)],
            [8.155, 7.389, 0.525, 0.269])
assert (0.5 * 3, 0.5 * 1 + 2 * 1, 0.5 * 3 - 2 * 2) == (1.5, 2.5, -2.5)
assert (512 * 20_480, 512 * 1024, N * 3) == (10_485_760, 524_288, 150_528)
assert near(2 * e - e**2 - 1, -2.95)
assert near([100 * (exp(4) - 1), 100 * (exp(2) - 1), 100 * (exp(16) - 1)],
            [5360, 639, 8.89e8])
w, path = 0.3, []
for _ in range(20):
    w = tanh(2 * w)
    path.append(w)
assert near(path[:5], [0.537, 0.791, 0.919, 0.951, 0.956]) and near(w, 0.957)
assert near((1 - w) / 2, 0.021, 0.03)
S = (5 - 2 * 0.6, -2 * 0.8)
assert near([S[0], S[1], 0.6 * S[0] + 0.8 * S[1]], [3.8, -1.6, 1])
assert near([0.6 * 5 - 0.8 * 1.6, 0.6 * 5 - 0.8 * 2.5], [1.72, 1])
assert near(0.95 * 0.02 - 0.05, -0.031)
assert near(sum(c / 36 * log2(36 / c) for c in (21, 9, 6)), 1.38)
assert near([31 / 16, 0.1 * 31 / 16, exp(-0.194)], [1.94, 0.194, 0.82])
assert near(acos(-1) / pi, 1)
print("all small examples agree")
```

## Fundamentals and follow-up

### Latent bottlenecks in attention

**Fundamentals.** A latent array contains 8 query slots and cross-attends to 64 input tokens. How many query-key scores does one head evaluate?

**Follow-up.** Compare full self-attention over $N$ input tokens against one latent read with $M$ slots and one self-attention layer over those slots. Ignore output decoding and hold head width fixed.

### Worked solutions

**Fundamentals.** Each of the 8 slots is compared with each of the 64 keys, so one head computes 8·64 = 512 scores.

**Follow-up.** Full self-attention compares each input with each input: $N^2$ scores. The latent read needs $MN$ and the self-attention among the slots $M^2$, together $MN+M^2$. For $M$ much smaller than $N$ this is much less. With $N=64$ and $M=8$ it is 512 + 64 = 576 against 4,096. The count covers only these attention layers. It leaves out the projections of the $N$ inputs. And it says nothing about quality, since the slots may lose details that a later task needs.

## Further reading

*What was read, and how far.* Links to arXiv lead to the abstract. For every paper with a link in this chapter the abstract was read in December 2026 and compared with the sentences that use it. Where the text gives more than the abstract, single sections of the full text were looked up, and we name them here. No paper was read from beginning to end, and no experiment of these works was repeated. Works of 2026 are mostly preprints.

**Latents and sets.** Jaegle et al., ["Perceiver: general perception with iterative attention"](https://arxiv.org/abs/2103.03206) (2021), with the sections on position encodings and ImageNet and with the table on permuted images; Jaegle et al., ["Perceiver IO"](https://arxiv.org/abs/2107.14795) (2022), with the table on language; Hawthorne et al., ["General-purpose, long-context autoregressive modeling with Perceiver AR"](https://arxiv.org/abs/2202.07765) (2022), with the description of the queries; Tancik et al., ["Fourier features let networks learn high frequency functions in low dimensional domains"](https://arxiv.org/abs/2006.10739) (2020); Lee et al., ["Set Transformer"](https://arxiv.org/abs/1810.00825) (2019), with the definitions of MAB, ISAB and PMA; Zaheer et al., ["Deep sets"](https://arxiv.org/abs/1703.06114) (2017); Alayrac et al., ["Flamingo"](https://arxiv.org/abs/2204.14198) (2022), with the section on the resampler; Li et al., ["BLIP-2"](https://arxiv.org/abs/2301.12597) (2023), with the section on the Q-Former; Carion et al., [DETR](https://arxiv.org/abs/2005.12872) (2020); Locatello et al., ["Object-centric learning with slot attention"](https://arxiv.org/abs/2006.15055) (2020), with the sentence on normalization.

**Approximation.** Wang et al., ["Linformer"](https://arxiv.org/abs/2006.04768) (2020), with the paragraph on the projected dimension; Xiong et al., ["Nyströmformer"](https://arxiv.org/abs/2102.03902) (2021), with the formula; Katharopoulos et al., ["Transformers are RNNs"](https://arxiv.org/abs/2006.16236) (2020); Choromanski et al., ["Rethinking attention with Performers"](https://arxiv.org/abs/2009.14794) (2021), with the statements on the mean squared error and on orthogonal features, whose formulas agree with our derivation and our program; Kitaev, Kaiser and Levskaya, ["Reformer"](https://arxiv.org/abs/2001.04451) (2020), with the section on hashing; Andoni et al., ["Practical and optimal LSH for angular distance"](https://arxiv.org/abs/1509.02897) (2015); Chen et al., ["Scatterbrain"](https://arxiv.org/abs/2110.15343) (2021); Jebraeeli, ["Skipped tokens are not a random sample"](https://arxiv.org/abs/2612.38347) (2026); Child et al., ["Generating long sequences with sparse Transformers"](https://arxiv.org/abs/1904.10509) (2019); Dao et al., ["FlashAttention"](https://arxiv.org/abs/2205.14135) (2022). For Longformer, BigBird, Transformer-XL, the Compressive Transformer and StreamingLLM see the reading list of Chapter 17. Overviews: Tay et al., ["Efficient Transformers: a survey"](https://arxiv.org/abs/2009.06732) (2022) and ["Long Range Arena"](https://arxiv.org/abs/2011.04006) (2020), a benchmark of that time. An approximation that keeps the largest entries found by hashing and samples the rest is ["HyperAttention"](https://arxiv.org/abs/2310.05869) (Han et al., 2023).

**Lower bounds.** Alman and Song, ["Fast attention requires bounded entries"](https://arxiv.org/abs/2302.13214) (2023); Keles, Wijewardena and Hegde, ["On the computational complexity of self-attention"](https://arxiv.org/abs/2209.04881) (2023); Gupta et al., ["Subquadratic algorithms and hardness for attention with any temperature"](https://arxiv.org/abs/2505.14840) (2025); Saha et al., ["On the computational hardness of Transformers"](https://arxiv.org/abs/2603.11332) (2026); Ding, ["Average-case lower bounds for sparse-attention LLMs"](https://arxiv.org/abs/2611.39147) (2026), with parts of the introduction and the discussion. The reduction with additional zero keys in the text is ours. It is simpler and weaker than the published ones, because it uses a larger range of scores. The proofs of the papers were not checked.

**Trained sparse attention.** Yuan et al., ["Native sparse attention"](https://arxiv.org/abs/2502.11089) (2025), with the setup and the table on memory access; Lu et al., ["MoBA"](https://arxiv.org/abs/2502.13189) (2025), with the experiments on speed; DeepSeek-AI, ["DeepSeek-V3.2"](https://arxiv.org/abs/2512.02556) (2025), with the section on sparse attention; GLM-5 Team, ["GLM-5"](https://arxiv.org/abs/2602.15763) (2026), with the section on attention variants; DeepSeek-AI, ["DeepSeek-V4"](https://arxiv.org/abs/2606.19348) (2026), with the section on hybrid attention, and ["DeepSeek-V4.1-Flash"](https://arxiv.org/abs/2609.19969) (2026), with the sections on CSA2 and Engram; Lai et al., ["MiniMax sparse attention"](https://arxiv.org/abs/2606.13392) (2026) and a [second version](https://arxiv.org/abs/2612.07395) for a later model; Xiao et al., ["Optimizing mixture of block attention"](https://arxiv.org/abs/2511.11571) (2025); Zhao et al., ["InfLLM-V2"](https://arxiv.org/abs/2509.24663) (2025), a switch between dense and sparse attention without additional parameters, not used further in the text; Bai et al., ["IndexCache"](https://arxiv.org/abs/2603.12201) (2026); Zan et al., ["LongCat sparse attention"](https://arxiv.org/abs/2608.01662) (2026); Liu et al., ["GroupIndex"](https://arxiv.org/abs/2612.37542) (2026); Lufkin et al., ["Subquadratic attention with a hierarchical tree-structured indexer"](https://arxiv.org/abs/2610.42112) (2026); Das and Datta, ["Does sparse attention fail the heads that copy?"](https://arxiv.org/abs/2612.40731) (2026); Nguyen et al., ["On the bias of sparse attention prefilling"](https://arxiv.org/abs/2612.28503) (2026). A design study with sparse attention, linear layers and n-gram tables is Qiu et al., ["On the design of Qwen3.8-Next architecture"](https://arxiv.org/abs/2608.30320) (2026). The table of released models comes from the files `config.json` and the model cards on 25 December 2026. Field names were interpreted by us where no report explains them.

**Memory.** Ramsauer et al., ["Hopfield networks is all you need"](https://arxiv.org/abs/2008.02217) (2020); Demircigil et al., ["On a model of associative memory with huge storage capacity"](https://arxiv.org/abs/1702.01929) (2017); Krotov and Hopfield, ["Dense associative memory for pattern recognition"](https://arxiv.org/abs/1606.01164) (2016), the step between the classical and the exponential version; Alemanno, ["Attention over noisy examples"](https://arxiv.org/abs/2610.22191) (2026); Bulatov et al., ["Recurrent memory transformer"](https://arxiv.org/abs/2207.06881) (2022); Munkhdalai, Faruqui and Gopal, ["Leave no context behind"](https://arxiv.org/abs/2404.07143) (2024); Graves et al., ["Neural Turing machines"](https://arxiv.org/abs/1410.5401) (2014); Wu et al., ["Memorizing Transformers"](https://arxiv.org/abs/2203.08913) (2022), with the sections on the gate and on stale entries; Khandelwal et al., ["Generalization through memorization"](https://arxiv.org/abs/1911.00172) (2020); Wang et al., ["KNN-LM does not improve open-ended text generation"](https://arxiv.org/abs/2305.14625) (2023); Borgeaud et al., [RETRO](https://arxiv.org/abs/2112.04426) (2022), with the paragraph on neighbours; Lample et al., ["Large memory layers with product keys"](https://arxiv.org/abs/1907.05242) (2019), with the paragraph on batch normalization; Berges et al., ["Memory layers at scale"](https://arxiv.org/abs/2412.09764) (2024); He, ["Mixture of a million experts"](https://arxiv.org/abs/2407.04153) (2024); Stefaniak et al., ["Scaling laws for LLM memory sparsity"](https://arxiv.org/abs/2611.37471) (2026); Cheng et al., ["Conditional memory via scalable lookup"](https://arxiv.org/abs/2601.07372) (2026), with the sections on hashing and gating.

**Fewer tokens and smaller caches.** Rao et al., ["DynamicViT"](https://arxiv.org/abs/2106.02034) (2021); Liang et al., [EViT](https://arxiv.org/abs/2202.07800) (2022); Bolya et al., ["Token merging"](https://arxiv.org/abs/2210.09461) (2023), with the sections on matching and proportional attention; Liu et al., ["Swin Transformer"](https://arxiv.org/abs/2103.14030) (2021); Wang et al., ["Pyramid vision Transformer"](https://arxiv.org/abs/2102.12122) (2021); Raposo et al., ["Mixture-of-depths"](https://arxiv.org/abs/2404.02258) (2024); Mu et al., ["Learning to compress prompts with gist tokens"](https://arxiv.org/abs/2304.08467) (2023); ["MOSAIC-VLA"](https://arxiv.org/abs/2611.40787) (2026); Zhang et al., ["H2O"](https://arxiv.org/abs/2306.14048) (2023); Li et al., ["SnapKV"](https://arxiv.org/abs/2404.14469) (2024), with the program; Tang et al., ["Quest"](https://arxiv.org/abs/2406.10774) (2024); Li et al., ["SCBench"](https://arxiv.org/abs/2412.10319) (2024); Mao et al., [“KV cache compression and its infra problems”](https://research.nvidia.com/labs/eai/blogs/kv-cache-compression-and-its-infra-problems/) (NVIDIA, 2026), of which the first third was read as a summary; Fu, ["Native compressed attention"](https://arxiv.org/abs/2612.00550) (2026), a trainable compression for finished models, not used further in the text; Pagnoni et al., ["Byte latent Transformer"](https://arxiv.org/abs/2412.09871) (2024), with the section on patching; Hwang, Wang and Gu, ["Dynamic chunking for end-to-end hierarchical sequence modeling"](https://arxiv.org/abs/2507.07955) (2025), with the section on routing; Zheng et al., ["Scratchpad patching"](https://arxiv.org/abs/2605.09630) (2026); Minixhofer et al., ["Implicit neural tokenizers"](https://arxiv.org/abs/2612.26601) (2026).

The programs of this chapter were run on a CPU with PyTorch 2.8 and NumPy 1.26. The table of the bottleneck experiment comes from five seeds, 0 to 4, and the longer runs from three seeds. The program in the text runs seed 0. No GPU and no released model was used.

The questions marked as reported come from PracHub: [efficient attention for long sequences, Amazon](https://prachub.com/interview-questions/optimize-attention-for-long-sequences), [custom attention from scratch, Anthropic](https://www.prachub.com/interview-questions/implement-and-analyze-custom-attention), [query, key and value for a recommender, TikTok](https://prachub.com/interview-questions/define-qkv-for-recommender-cross-attention) and [complexity and inference, LinkedIn](https://prachub.com/interview-questions/transformer-complexity-inference-optimization-gqa-and-flashattention). They were seen as summaries of the pages. The wording and the answers are ours. Whether and where these questions were really asked was not verified.
