# Model compression: distillation, quantization, pruning, and low rank

A model that fits on one accelerator may still need too much time to read its weights for each generated token. Another model may be fast enough but too large to download to a phone. Both can become smaller, but the two goals lead to different choices.

There are four basic ways to make a trained model smaller. We can store each number with fewer bits (**quantization**). We can remove numbers (**pruning**). We can replace a large table of numbers by the product of two small ones (**low rank**). Or we can train a new, smaller model to imitate the large one (**distillation**). In each case we ask the same three questions. What changes in the answers of the model? How many bytes are really saved? And does anything become faster?

The chapter begins with a layer of six weights that fits on a sheet of paper. We compress it in seven ways, with the same numbers each time. Almost every idea that comes later, up to the methods used for models with hundreds of billions of weights, can already be seen there. In the middle of the chapter we train a small language model and let the methods compete at equal size.

| Part | The question that it answers |
|---|---|
| One small layer, compressed in seven ways | What does each method do to actual numbers? |
| The deployment cost model | Which bytes, seconds and joules are saved, and when is nothing faster? |
| Knowledge distillation | What does a small model learn from a large one that the labels do not say? |
| Quantization | How are real numbers turned into small whole numbers, and how large is the error? |
| Quantizing a trained language model | How do GPTQ, AWQ, SmoothQuant and rotations reduce the damage? |
| Training with rounding, and very few bits | What can be reached with 2 bits, three values, or 1 bit? |
| Pruning | Which weights can go, and which zeros does a processor skip? |
| Low-rank factorization and weight sharing | When is a product of small matrices good enough? |
| Combining and evaluating methods | In which order, and how do we notice damage that an average hides? |
| Deployment | Which file formats and runtimes exist, and how do I choose? |

The reader should know matrix products and the singular value decomposition (Chapter 1), derivatives (Chapter 2) and probabilities (Chapter 3). What we need from them is repeated briefly. Chapter 6 explains floating-point numbers, Chapter 40 the formats for training, and Chapter 39 the matrix kernels that work with quantized weights.

## One small layer, compressed in seven ways

### The words

A **linear layer** multiplies its inputs by **weights** and adds the products. Our layer has three inputs and two outputs, so it has six weights. We write them as a matrix with one row for each output:

```math
W=\begin{pmatrix}1.1&-0.4&0.2\cr-0.5&0.3&0.1\end{pmatrix}.
```

For the input (3, 2, 3) the first output is 1.1 · 3 − 0.4 · 2 + 0.2 · 3 = 3.1.

To judge a change of the weights we need to know which inputs the layer will see. Suppose we have collected four of them from real use:

| Input | $x_1$ | $x_2$ | $x_3$ | First output | Second output |
|---|---:|---:|---:|---:|---:|
| A | 3 | 2 | 3 | 3.1 | −0.6 |
| B | 0 | 1 | 2 | 0 | 0.5 |
| C | 3 | 0 | 0 | 3.3 | −1.5 |
| D | 1 | 2 | 3 | 0.9 | 0.4 |

Such a small sample of typical inputs is called **calibration data**. Nobody needs to know the right answers for it. We only want the compressed layer to give nearly the same outputs as the original.

Notice one property of this sample. The second and the third input move together: where one is large, the other is large too. Statisticians say that they are **correlated**. This will matter more than any other fact about the table.

In a file, each weight usually takes 16 bits, or 2 bytes. The whole layer takes 12 bytes.

### Rounding to the nearest code

Now we want to use only 2 bits per weight. Two bits can hold four different patterns, the **codes** 0, 1, 2 and 3. We must say which real number each code stands for. The usual choice is a grid with equal steps. The size of the step is called the **scale** $s$. The code that stands for the number 0 is called the **zero point** $z$. A code $q$ then means the number $s(q-z)$.

The first row reaches from −0.4 to 1.1, a range of 1.5. Four codes have three steps between them, so we choose $s=1.5/3=0.5$. With the zero point 1, the codes 0, 1, 2, 3 stand for −0.5, 0, 0.5 and 1.0.

Each weight goes to the nearest of these numbers. 1.1 becomes 1.0, −0.4 becomes −0.5, and 0.2 becomes 0. This is called **rounding to nearest**.

How large is the damage? The errors of the weights are −0.1, −0.1 and −0.2. For input A the output changes by −0.1 · 3 − 0.1 · 2 − 0.2 · 3 = −1.1. For B it changes by −0.5, for C by −0.3 and for D by −0.9. We measure the total by the sum of the squares:

1.21 + 0.25 + 0.09 + 0.81 = 2.36.

All three weights were rounded downwards, and all inputs are positive, so the errors add up instead of cancelling. Rounding to nearest cannot see this, because it looks at one weight at a time.

**Count the bytes honestly.** Six codes of 2 bits are 12 bits. But each row also needs its scale, 16 bits, and its zero point, 2 bits. Together these are 48 bits or 6 bytes. This is half of the original 12 bytes and not an eighth. In a real layer a row has thousands of weights, and the scale hardly counts. In small groups it does, and we will come back to this.

### A better scale

Nothing forces us to cover the whole range. Try the scale 0.4. The codes now stand for −0.4, 0, 0.4 and 0.8. The weight 1.1 lies outside the grid and is cut to 0.8. This is called **clipping**. The weight −0.4 is hit exactly. The weight 0.2 lies in the middle between 0 and 0.4. In this example we always round halves upwards, so it becomes 0.4.

The errors are −0.3, 0 and +0.2. For input A the change is −0.9 + 0.6 = −0.3: now two errors partly cancel. The sum of squares over the four inputs is 1.15, less than half of 2.36.

Look also at the weights themselves. The sum of their squared errors has *grown*, from 0.06 to 0.13. So the weights are worse and the outputs are better. The second is what we want. Whoever chooses scales by looking only at the weights optimizes something else.

### Let the later weights repair the error

Go back to the scale 0.5. This time we do not round all weights at once. We round the first one, look at the damage, and change the other two so that they repair as much of it as possible. Then we round the second, and change the third. This is the idea of the method **GPTQ**.

The first weight goes from 1.1 to 1.0. The output now lacks $0.1x_1$. Can a change of the other weights replace this? We look for changes $a$ and $b$ such that $ax_2+bx_3$ is as close as possible to $0.1x_1$ on our four inputs. This is an ordinary least-squares problem, and its solution is $a=0.4$ and $b=-0.2$. (The general formula comes later.) For input A it gives 0.8 − 0.6 = 0.2 where 0.3 is missing. So the repair is not perfect, but it helps.

The second weight therefore moves from −0.4 to 0, and the third from 0.2 to 0. By a lucky accident both now lie exactly on the grid. The result is the row (1.0, 0, 0). Its outputs are 3, 0, 3 and 1, where the original has 3.1, 0, 3.3 and 0.9. The sum of squares is 0.01 + 0 + 0.09 + 0.01 = 0.11. This is 21 times less than with rounding to nearest, at the same number of bits.

What has happened? In our sample, $-0.4x_2+0.2x_3$ is nearly zero: −0.2, 0, 0 and −0.2. The two weights mostly cancelled each other. The method found out that the pair is hardly needed.

There is a dark side. Take a new input (0, 2, 0), in which the second input is large and the third is not. The original gives −0.8. Rounding to nearest gives −1.0. The clever method gives 0. It has used a property of the sample, "the second and the third input move together", and the new input does not have it. *A method that uses calibration data trusts this data.*

### Stretch the input that matters

The third input is the largest on average. So an error of the third weight costs most. We can protect this weight with a trick. Multiply the third weight by 2, and divide the third input by 2. The product stays the same. But now the number that is rounded is 0.4 instead of 0.2.

With the scale 0.5, 0.4 becomes 0.5. Dividing by 2 again, the layer behaves as if the weight were 0.25. The error has fallen from 0.2 to 0.05. The row acts like (1.0, −0.5, 0.25), and the sum of squared output errors is 0.235, ten times less than 2.36.

This is the idea of **AWQ**. It works here because the stretched weight 0.4 still fits into the grid. If we had stretched the first weight, 1.1 would have become 2.2, the scale would have had to grow, and all the others would have suffered. The new input (0, 2, 0) gives −1.0, the same as with plain rounding: this method moves each weight only to one of its neighbours on a finer grid and does not rebuild the row.

### Remove a weight

Now we do not round, but set one weight to zero. This is **pruning**. The smallest weight is 0.2, so it is the natural candidate. If we just remove it, the outputs lose $0.2x_3$, and the sum of squares is 0.04 · (9 + 4 + 0 + 9) = 0.88.

But again the others can help. If we may adjust the first two weights, the best values are 1.093 and −0.082. The second weight has taken over the work of the third, because their inputs move together. The sum of squares falls from 0.88 to 0.008, a hundred times less.

What is saved? The two remaining weights of the row need 4 bytes, but we must also store *which* weight is missing, 1 bit for each position. And a processor that simply multiplies by the stored zero saves no time at all.

### Fewer numbers by a product of two

The matrix has 2 rows and 3 columns, 6 numbers. A column of 2 numbers times a row of 3 numbers also gives a matrix with 2 rows and 3 columns, but only 5 numbers are stored. Such a product has **rank** 1. For a matrix of 4,096 rows and columns the same idea would replace 16.8 million numbers by 8,192.

The singular value decomposition of Chapter 1 gives the product that is closest to $W$. With it the sum of squared errors of *all* outputs, both columns of the table, is 1.387. If we ask instead for the product with the best *outputs* on our four inputs, we get 0.974. The matrix itself is then further from $W$. This is the same lesson as with the scale, a second time.

Both errors are large compared to the others. One number of six was saved, and much was lost. Our layer simply is not close to a product of rank 1.

### The layer as a teacher

The last method does not change the weights. It trains a new model. Read the two outputs as scores for two classes. For input D the scores are 0.9 and 0.4. The **softmax** turns scores into probabilities: divide $e^{0.9}$ by $e^{0.9}+e^{0.4}$. This gives 0.622 for class 1 and 0.378 for class 2.

A label would only say "class 1". The scores say more: "probably class 1, but it was close". For input C the same layer says 0.992. A small model that is trained with these probabilities learns which cases are clear and which are not. The large model is called the **teacher**, the small one the **student**, and the method **knowledge distillation**.

One can also divide all scores by a number $T>1$, called the **temperature**, before the softmax. With $T=2$ the probabilities 0.992 and 0.622 become 0.917 and 0.562. The order stays, the differences shrink. Why somebody would want this is a question for later.

### The same as a program

The program repeats all steps. Compare its lines with the text. The function `compensated` contains the whole idea of GPTQ in five lines.

```python
# One layer on paper: three inputs, two outputs, four calibration inputs.
import numpy as np

W = np.array([[1.1, -0.4, 0.2], [-0.5, 0.3, 0.1]])
X = np.array([[3, 2, 3], [0, 1, 2], [3, 0, 0], [1, 2, 3]], float)
w = W[0]
H = X.T @ X

def quantize(v, scale, zero=1, codes=4):
    """Whole numbers 0..codes-1; halves are rounded up, as on paper."""
    q = np.clip(np.floor(v / scale + 0.5) + zero, 0, codes - 1)
    return scale * (q - zero)

def error(v, row=w, inputs=X):
    """Sum over the inputs of the squared error of the output."""
    return float(np.sum((inputs @ (v - row)) ** 2))

def compensated(row, H, scale):
    """Round one weight, let the later ones make up for its error."""
    row, out = row.copy(), np.zeros(3)
    for i in range(3):
        out[i] = quantize(row[i], scale)
        if i < 2:
            miss = row[i] - out[i]
            later = slice(i + 1, 3)
            row[later] += np.linalg.solve(H[later, later], H[later, i] * miss)
            print(f"   weight {i + 1} -> {out[i]:.1f}, the others become",
                  np.round(row[later], 3))
    return out

nearest = quantize(w, 0.5)
finer = quantize(w, 0.4)
print("compensation:")
gptq = compensated(w, H, 0.5)
stretch = np.array([1, 1, 2])
awq = quantize(w * stretch, 0.5) / stretch
pruned = np.array([1.1, -0.4, 0])
repaired = np.append(np.linalg.solve(H[:2, :2], X[:, :2].T @ (X @ w)), 0)
new = np.array([[0.0, 2.0, 0.0]])
print("true outputs", X @ w)
for name, v in (("nearest, scale 0.5", nearest), ("nearest, scale 0.4", finer),
                ("compensated", gptq), ("third weight stretched", awq),
                ("third weight removed", pruned), ("... and repaired", repaired)):
    print(f"{name:24s}{np.round(v, 3)}  weights {np.sum((v - w) ** 2):.3f}"
          f"  outputs {error(v):.3f}  new input {error(v, inputs=new):.2f}")

# Both rows together, replaced by one column times one row (rank 1).
def rank_one(M):
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return S, S[0] * np.outer(U[:, 0], Vt[0])

S, plain = rank_one(W)
L = np.linalg.cholesky(H)
S2, best = rank_one(W @ L)
best = best @ np.linalg.inv(L)
for name, V in (("rank 1 of W", plain), ("rank 1 seen from the inputs", best)):
    print(f"{name:28s} weights {np.sum((V - W) ** 2):.4f}"
          f"  outputs {np.sum((X @ (V - W).T) ** 2):.4f}")
print("singular values", np.round(S, 3), np.round(S2, 3))

# The two outputs as scores of a teacher for two classes.
Z = X @ W.T
for T in (1, 2, 4):
    p = np.exp(Z / T) / np.exp(Z / T).sum(1, keepdims=True)
    print(f"T={T}: teacher's probability of class 1", np.round(p[:, 0], 3))
```

| Row 1 after the change | Bits for this row | Error of the weights | Error of the four outputs | Error for the new input |
|---|---:|---:|---:|---:|
| original (1.1, −0.4, 0.2) | 48 | 0 | 0 | 0 |
| nearest, scale 0.5: (1, −0.5, 0) | 24 | 0.060 | 2.360 | 0.04 |
| nearest, scale 0.4: (0.8, −0.4, 0.4) | 24 | 0.130 | 1.150 | 0.00 |
| compensated: (1, 0, 0) | 24 | 0.210 | 0.110 | 0.64 |
| third weight stretched: (1, −0.5, 0.25) | 24 | 0.023 | 0.235 | 0.04 |
| third weight removed: (1.1, −0.4, 0) | 35 | 0.040 | 0.880 | 0.00 |
| removed and repaired: (1.093, −0.082, 0) | 35 | 0.141 | 0.008 | 0.40 |

(All errors are sums of squares. 24 bits are three codes of 2 bits, a scale of 16 bits and a zero point of 2 bits. 35 bits are two weights of 16 bits and three bits for the positions. The stretching factor is not counted: it belongs to the input and serves all rows.)

![Six versions of the first row. The left bars show how far the weights moved, the right bars how far the four outputs moved.](../diagrams/compression-one-row-seven-ways.svg)

Read the table by columns. The column of the weights does not predict the column of the outputs. The two best rows for the outputs have the weights that moved most. And exactly these two rows fail for the new input.

So three sentences carry most of this chapter. *Judge a change by the outputs, not by the weights. The errors of several weights can cancel if somebody arranges it. And whoever arranges it depends on the data that they have seen.*

### Practice

**1.** The second row is (−0.5, 0.3, 0.1). Which scale and which zero point cover its range with 2 bits, and what do the three weights become?

*Solution.* The range is 0.8, so the scale is 0.8/3 = 0.267. The zero point is 0.5/0.267 = 1.875, rounded to 2. The codes stand for −0.533, −0.267, 0 and 0.267. The weights become −0.533, 0.267 and 0.

**2.** Why was the first weight not the one that was stretched, although the first input is also large?

*Solution.* The first weight is the largest of the row and sets the scale. Stretching it by 2 would double the scale, and the two other weights would both be rounded on a grid with twice the step. Its own error would not become smaller either: 2.2 on a grid of step 1 has the relative error of 1.1 on a grid of step 0.5.

**3.** In a layer with 4,096 weights per row, how many bits per weight does the 2-bit format need if each row has a scale of 16 bits and a zero point of 2 bits? And with one scale and zero point for each 32 weights?

*Solution.* 2 + 18/4096 = 2.004 bits. With groups of 32: 2 + 18/32 = 2.56 bits.

## The deployment cost model

### What can be saved

Compression is a means. Somebody wants to save something, and it helps to say what it is before choosing a method. There are five different costs.

*Capacity.* Does the model fit at all? A model with 70 billion weights needs 140 GB in 16 bits and does not fit on one GPU with 80 GB. With about 4.5 bits per weight it needs 39 GB. Here every saved byte counts, whether anything becomes faster or not.

*Reading.* When a language model writes, it produces one **token** after the other, a word or a piece of a word. For each token it reads all its weights once (Chapter 44). If the memory delivers its bytes more slowly than the processor can use them, the time is the number of bytes divided by the **bandwidth**, the bytes per second. Then fewer bytes mean less time.

*Arithmetic.* When many sequences are processed together, or a long prompt is read, each weight is read once and used hundreds of times. Then the multiplications take the time. Fewer bytes in the memory do not help. Fewer multiplications help, or a format in which the processor can multiply faster.

*Energy.* Fetching a number from the main memory of a chip costs far more energy than multiplying it (Chapter 46). So on a battery fewer bytes usually save energy even when the time hardly changes.

*Transport.* A model that phones download, or that starts on new servers when the load rises, is copied often. Only the size of the file counts.

Different methods address different costs:

| Method | Capacity, transport | Reading | Arithmetic |
|---|---|---|---|
| Weights in 4 bits, calculation in 16 | about 3.5 times less | the same factor | not less, plus unpacking |
| Weights and activations in FP8 or INT8 | 2 times less | 2 times less | faster, if the chip multiplies this format faster |
| Half of the weights zero, anywhere | less only with a sparse format | the same | not less with ordinary kernels |
| Half of the weights zero, two of every four | about 1.8 times less | the same factor | faster on GPUs with a special unit |
| Whole neurons, heads or layers removed | in proportion | in proportion | in proportion |
| Factors of low rank | in proportion to the numbers | in proportion | in proportion |
| A smaller student | everything | everything | everything |

An **activation** is a number that the network calculates from its input, in contrast to a weight, which is stored. The words **prefill** and **decode** mean the two phases of a language model: reading the prompt, with many tokens at once, and writing the answer, token by token.

### An upper bound on decode speed from bandwidth

At batch size one, decoding reads every weight once per generated token, so the time per token is at least the weight bytes divided by the memory bandwidth. Take a model with 7 billion weights in FP16, 14 GB, on a device that really delivers 1 TB per second. The bound is 14 ms per token, about 71 tokens per second. At 4.125 bits per weight the weights occupy about 3.6 GB, and the bound rises to about 277 tokens per second.

These are ceilings. The store of keys and values that attention reads (the KV cache, Chapter 44) grows with the length of the text and does not shrink when the weights are quantized. Unpacking adds instructions. And kernels rarely reach the full bandwidth. The bound is useful in the other direction: a claim of 400 tokens per second for this case must be wrong, or must involve another method.

### When nothing becomes faster

Put reading and arithmetic together in the simplest way. One step of the decoder takes at least the reading time, and at least the time of the arithmetic, whichever is longer:

```math
t\ \ge\ \max\Big(\frac{\text{bytes of the weights}}{\text{bandwidth}},\ \frac{2\cdot\text{weights}\cdot\text{batch}}{\text{operations per second}}\Big).
```

The factor 2 counts one multiplication and one addition per weight and sequence. The first term does not depend on the batch, the second grows with it. So there is a batch size at which they are equal. Below it, bytes decide. Above it, arithmetic decides.

The program fills in numbers for an assumed device. They are chosen to be plausible and were not measured.

```python
# Will the smaller model be faster? The larger of reading time and arithmetic.
def step(weights, bits, batch, reads, flops, overhead=0.0, others=0.0):
    """Milliseconds for one new token of every sequence in the batch."""
    read = weights * bits / 8 / reads
    work = 2 * weights * batch / flops * (1 + overhead)
    return 1000 * max(read, work) + others

# An 8-billion-weight model; an assumed device: 1 TB/s, 200 T operations/s in
# 16 bits, 400 T in FP8. Unpacking 4-bit weights is assumed to cost 30% more
# arithmetic; 1 ms per step goes to everything else.
print("batch   16 bits   weights 4.5 bits   FP8 for weights and inputs")
for batch in (1, 8, 32, 64, 128, 256):
    row = [step(8e9, 16, batch, 1e12, 200e12, 0, 1),
           step(8e9, 4.5, batch, 1e12, 200e12, 0.3, 1),
           step(8e9, 8, batch, 1e12, 400e12, 0, 1)]
    print(f"{batch:5d} {row[0]:8.1f} ms {row[1]:12.1f} ms {row[2]:18.1f} ms")
```

| Sequences at once | 16 bits | Weights in 4.5 bits | FP8 for weights and activations |
|---:|---:|---:|---:|
| 1 | 17.0 ms | 5.5 ms | 9.0 ms |
| 32 | 17.0 | 5.5 | 9.0 |
| 64 | 17.0 | 7.7 | 9.0 |
| 128 | 17.0 | 14.3 | 9.0 |
| 256 | 21.5 | 27.6 | 11.2 |

With one sequence the 4-bit weights are three times faster. With 256 they are slower than 16 bits, because the reading is no longer the limit and the unpacking is additional work. FP8 with quantized activations is never the best for a single sequence, but it wins from about 128 on, because the arithmetic itself becomes faster.

Is this only a story? The documentation of torchao, a quantization library of PyTorch, contains measurements for Llama-3.1-8B with the server vLLM ([page of December 2026](https://docs.pytorch.org/ao/main/workflows/inference.html)). On an H100, storing the weights in INT8 while calculating in BF16 changed the throughput of prefill to 0.91 of the original and that of decoding with many parallel requests to 0.65. The model was half as large and *slower*. FP8 for weights and activations gave 1.46 times the prefill and 1.21 times the decode throughput. On a B200, the 4-bit format NVFP4 for weights and activations gave 1.74 and 1.06. We quote these numbers and did not repeat them. Chapter 39 measures the same crossing with its own kernels on an RTX 3090: 4-bit weights gained a factor 1.9 with one sequence and lost a factor 1.8 with 1,024.

### Counting the real bits per weight

"A 4-bit model" does not use 4 bits per weight. A group-wise 4-bit format stores, for each group of $g$ weights, a scale and possibly a zero point. With an FP16 scale and $g=128$ the cost is 4 + 16/128 = 4.125 bits per weight. A 4-bit zero point per group adds about 0.03. With $g=32$ the scale alone costs 0.5 bits, so the format has 4.5 bits.

QLoRA's *double quantization* does the same calculation for blocks of 64. An FP32 scale per block costs 32/64 = 0.5 bits per weight. If these scales are themselves quantized to 8 bits, in groups of 256 scales with one FP32 number each, the cost is $8/64+32/(64\cdot256)\approx0.127$ bits. The saving is about 0.373 bits per weight. For a model with 65 billion weights this is about 3 GB.

Then come the parts that nobody quantizes. In the table of llama.cpp for Llama 3.1 8B, the mixture called Q4_K_M has 4.89 bits per weight on average, not 4, because some matrices get more bits ([documentation, December 2026](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)). And in a model with a large vocabulary the embedding table and the output matrix can be a considerable part. Take 1 billion weights, of which 128,000 · 2,048 = 262 million belong to the embedding. If it stays in 16 bits and everything else gets 4.5, the average is 7.5 bits.

So always report the size of the file divided by the number of weights, and not the number in the name of the format.

### A worked investigation: the 4-bit model is slower

After weight-only INT4 quantization, a team finds that throughput at batch size 64 fell by 15 percent, although latency at batch size one improved by a factor of 2.5. The interviewer asks why both can be true.

At batch size one the matrix products have a single input vector. They wait for the weights, and reading fewer bytes helps directly. At batch size 64 the same weights serve 64 tokens. The product is now limited by arithmetic. The quantized kernel must unpack each piece of the weights before it can multiply, which costs instructions and registers, and it saves no multiplication.

A plan of measurement follows. Measure the bytes per second and the operations per second that the product really reaches, at both batch sizes. Compare with an FP16 kernel of the same shape. Then test a format in which the activations are quantized too, W8A8 or FP8 (W8A8 means weights and activations in 8 bits). It reduces the cost of the arithmetic as well as the bytes, and can win at large batches. The decision may be to send single, urgent requests to the INT4 model and large batches to an FP8 model, if the quality of both is good enough.

One more cause has to be excluded early: does the server run the format that the file promises? The documentation of vLLM (December 2026) says that if no kernel for the requested quantization of the activations exists on the device, the server by default keeps the quantized weights, calculates with 16-bit activations, and writes one warning into the log. With `VLLM_STRICT_QUANT_SCHEME=1` it refuses instead. A team that overlooks this line measures another method than it believes.

### Practice

**1.** A model has 3 billion weights in 16 bits. The device reads 50 GB per second. What is the shortest possible time per token? What is it with 4.5 bits per weight?

*Solution.* 6 GB / 50 GB/s = 120 ms. With 4.5 bits the weights take 1.69 GB and the bound is 34 ms.

**2.** On the assumed device of the program, at which batch size does the arithmetic in 16 bits become the limit?

*Solution.* Reading takes 16 GB / 1 TB/s = 16 ms. The arithmetic takes $2\cdot8\cdot10^9/(2\cdot10^{14})$ s = 0.08 ms per sequence. They are equal at 200 sequences.

**3.** A colleague says: "We pruned 50% of the weights, so the model is twice as fast." What do you ask?

*Solution.* Which weights, and which kernel? If the zeros are scattered and the matrices are still stored densely, the processor multiplies by them as before. Nothing is saved in bytes or time. If whole neurons were removed, or if the zeros follow a pattern that the hardware knows, the claim may be close to the truth for the matrix products, though not for the rest of the model.

## Knowledge distillation

### Soft targets and temperature

Consider an image labelled 3 that also resembles an 8. The label says which answer is correct. A teacher that gives 3 and 8 high scores and 7 a much lower one supplies additional information about this particular image: "this is a 3 that one could mistake for an 8". Hinton, Vinyals and Dean called such information *dark knowledge*.

A **logit** is one of these scores before the softmax. Let $z_i^T$ and $z_i^S$ be the teacher's and the student's logits for class $i$, and let $V$ be the number of classes. At temperature $\tau>0$, divide the logits by $\tau$, exponentiate and normalize:

```math
p_i^T=\frac{e^{z_i^T/\tau}}{\sum_j e^{z_j^T/\tau}},
\qquad
p_i^S=\frac{e^{z_i^S/\tau}}{\sum_j e^{z_j^S/\tau}}.
```

**Why a temperature?** A well-trained teacher is often extremely sure. It may give the 3 a probability of 0.9999, the 8 a probability of 0.00009 and the 7 a millionth. The interesting statement, "8 is ninety times more plausible than 7", is there, but in numbers so small that they hardly influence the training of the student. A larger $\tau$ moves the probabilities toward uniform. The order of the classes remains, and the wrong classes receive enough probability to matter.

To compare two lists of probabilities we use the **Kullback–Leibler divergence** (KL) of Chapter 3, $\sum_i p_i\log(p_i/q_i)$. It is zero if both lists are equal and positive otherwise. One objective combines the ordinary loss for the true class $y$ with the divergence from teacher to student. The number $\lambda$ between 0 and 1 divides the weight between them:

```math
\mathcal L=(1-\lambda)\big[-\log\mathrm{softmax}(z^S)_y\big]
   +\lambda\tau^2\sum_i p_i^T\log\frac{p_i^T}{p_i^S}.
```

The first term uses the temperature one. The second uses the softened probabilities on both sides, and the teacher is fixed: no gradient flows into it. A teacher can also be wrong about which classes are plausible, and $\lambda$ controls how much such errors count ([Hinton, Vinyals and Dean, §2](https://arxiv.org/abs/1503.02531)).

**Where the temperature factor comes from.** The strange part of the formula is $\tau^2$. To understand it, we calculate how strongly the second term pulls at one logit of the student. The logarithm of the student's probability is $\log p_j^S=z_j^S/\tau-\log\sum_k e^{z_k^S/\tau}$. Its first part gives $1/\tau$ when we differentiate with respect to the same logit, and zero otherwise. The derivative of the logarithm of the sum is $p_i^S/\tau$. The teacher's probabilities add up to one, so

```math
\begin{aligned}
\frac{\partial}{\partial z_i^S}\sum_j p_j^T\log\frac{p_j^T}{p_j^S}
&=-\sum_jp_j^T\frac{\mathbf 1_{j=i}-p_i^S}{\tau}\\
&=\frac{p_i^S-p_i^T}{\tau}.
\end{aligned}
```

(The sign $\mathbf 1_{j=i}$ is 1 if $j=i$ and 0 otherwise.) So one factor $1/\tau$ is visible. A second one is hidden: at a large temperature both lists are nearly uniform, so their difference is small as well. To see how small, subtract the mean logit $\bar z=V^{-1}\sum_i z_i$ before applying the softmax. This changes nothing, since a common shift cancels between numerator and denominator. For fixed logits and large $\tau$ we have $e^{(z_i-\bar z)/\tau}=1+(z_i-\bar z)/\tau+O(\tau^{-2})$, where $O(\tau^{-2})$ stands for terms that shrink like $1/\tau^2$. In the sum over all classes the linear terms cancel, so the denominator is $V+O(\tau^{-2})$ and $p_i=1/V+(z_i-\bar z)/(V\tau)+O(\tau^{-2})$. Put this into the gradient, with a bar for the mean of each network:

```math
\tau^2\frac{\partial\mathrm{KL}}{\partial z_i^S}
\longrightarrow
\frac{(z_i^S-\bar z^S)-(z_i^T-\bar z^T)}{V}.
```

Without the factor, the gradient shrinks like $1/\tau^2$. With it, it keeps its size, and $\lambda$ need not be tuned again for each temperature. The limit also has a meaning. It is the gradient of half the mean squared difference between the two centred logit vectors. So at high temperature the student learns to copy the *logits*, including those of very unlikely classes. At temperature one it learns to copy the *probabilities*, and very unlikely classes hardly count.

For a concrete case, take two classes with teacher logits (2, 0) and student logits (0, 0). At temperature one the teacher puts about 0.881 on the first class, the student 0.5, and the gradient for the student's first logit is about −0.381. At temperature two the teacher's probability falls to about 0.731, so the raw gradient is (0.5 − 0.731)/2 ≈ −0.116. Multiplying by $2^2$ gives about −0.462. As the temperature rises it tends to −0.5, the value of the formula with centred logits: (0 − 1)/2.

**When the factor does nothing.** Suppose that the distillation term is the only term, without the labels, and that the optimizer is Adam. Adam divides the average gradient by its typical size (Chapter 5). If the whole loss is multiplied by 16, the update stays the same, apart from the tiny constant in the denominator. So the factor matters if the term is *added* to another one, or if the optimizer does not normalize. In the experiment below we leave it out once and get exactly the same student.

### The loss as code

"Write the distillation loss" is a frequent request in interviews. Four lines decide whether the answer is right: the teacher gets no gradient, both sides use the same temperature, the sum runs over the classes and the mean over the examples, and the soft term is multiplied by $T^2$.

```python
# The loss of a distillation step, as one would write it in an interview.
import torch
import torch.nn.functional as F

def distillation_loss(student_logits, teacher_logits, labels, T=2.0, weight=0.5):
    """Logits: (examples, classes). Labels: (examples,)."""
    # The ordinary loss at temperature 1.
    hard = F.cross_entropy(student_logits, labels)
    # The teacher is fixed: no gradient may flow into it.
    teacher_probs = F.softmax(teacher_logits.detach() / T, dim=-1)
    student_logprobs = F.log_softmax(student_logits / T, dim=-1)
    # Sum over the classes, mean over the examples.
    log_ratio = teacher_probs.log() - student_logprobs
    soft = (teacher_probs * log_ratio).sum(dim=-1).mean()
    return (1 - weight) * hard + weight * T**2 * soft

student = torch.zeros(1, 2, dtype=torch.float64, requires_grad=True)
teacher = torch.tensor([[2.0, 0.0]], dtype=torch.float64)
labels = torch.tensor([0])
loss = distillation_loss(student, teacher, labels)
loss.backward()
print("teacher at T=2 ", F.softmax(teacher / 2, -1).numpy().round(3))
print("student at T=2 ", F.softmax(student / 2, -1).detach().numpy().round(3))
print(f"hard {F.cross_entropy(student, labels):.3f}, loss {loss:.3f}, "
      f"gradient {student.grad.numpy().round(3)}")

# The library function gives the same, with the right arguments.
soft = F.kl_div(F.log_softmax(student / 2, -1), F.softmax(teacher / 2, -1),
                reduction="batchmean")
assert torch.isclose(loss, 0.5 * F.cross_entropy(student, labels) + 0.5 * 4 * soft)
```

Follow the numbers with the example above. The student has the scores (0, 0), so both its probabilities are 0.5 at every temperature. The ordinary loss is −log 0.5 = 0.693. The teacher says (0.731, 0.269) at $T=2$. The divergence is 0.731 · log(0.731/0.5) + 0.269 · log(0.269/0.5) = 0.111. The total is 0.5 · 0.693 + 0.5 · 4 · 0.111 = 0.568. The gradient has two parts as well. The label pulls with 0.5 · (0.5 − 1) = −0.25, the teacher with 0.5 · 4 · (0.5 − 0.731)/2 = −0.231. Together this is −0.481, as printed.

*What the interviewer may ask next.* What if a teacher probability is exactly zero? Then `log` gives minus infinity, and zero times infinity gives NaN. In practice take `log_softmax` of the teacher as well and multiply by its exponential, or use `F.kl_div`, which treats zero correctly. And for a language model? Then the logits have the shape (batch, positions, vocabulary). Flatten the first two axes and leave out the positions that are only padding.

### Measure a distillation gradient at several temperatures

A derivation can contain a slip, and so can the code. A check that uses neither: change one logit by a tiny amount in both directions and see how much the loss changes.

Let $z$ be the student logits, $t$ the teacher logits and $T$ the temperature. Write $q=\mathrm{softmax}(z/T)$ and $p=\mathrm{softmax}(t/T)$. The soft loss is $T^2\sum_i p_i\log(p_i/q_i)$. By the calculation above its gradient is $T(q-p)$: a factor $T^2$ in front, and one $1/T$ from the derivative.

With teacher logits (2, 0) and student logits (0, 0) at $T=1$ this is (−0.381, 0.381). A step against the gradient raises the first logit of the student relative to the second, as it should. At $T=2$ it is (−0.462, 0.462). The program compares the formula with centred differences for four temperatures, tests that a common shift of all logits changes nothing, and checks four cases of 2-bit rounding from the next part.

```python
import numpy as np

def log_distribution(logits, temperature):
    scaled = logits / temperature
    scaled -= scaled.max()
    return scaled - np.log(np.exp(scaled).sum())

def soft_loss(student, teacher, temperature):
    p_log = log_distribution(teacher, temperature)
    q_log = log_distribution(student, temperature)
    return temperature**2 * (np.exp(p_log) @ (p_log - q_log))

teacher, student = np.array([2., 0.]), np.zeros(2)
step = 1e-5
for temperature in (0.5, 1, 2, 8):
    q = np.exp(log_distribution(student, temperature))
    p = np.exp(log_distribution(teacher, temperature))
    estimated = np.array([(soft_loss(student + d, teacher, temperature)
                           - soft_loss(student - d, teacher, temperature)) / (2 * step)
                          for d in np.eye(2) * step])
    np.testing.assert_allclose(estimated, temperature * (q - p), atol=1e-8)
    np.testing.assert_allclose(soft_loss(student + 20, teacher - 12, temperature),
                               soft_loss(student, teacher, temperature), atol=1e-12)

# Unsigned two-bit examples with additive zero point and nearest-even rounding.
for values, scale, zero, expected in [
    ([0., 0.], 1., 0, [0, 0]),
    ([2., 2.], 2/3, 0, [3, 3]),
    ([-2., -2.], 2/3, 3, [0, 0]),
    ([-2., .25, .75, 4.], .5, 1, [0, 1, 3, 3]),
]:
    actual = np.clip(np.rint(np.asarray(values) / scale) + zero, 0, 3)
    np.testing.assert_array_equal(actual, expected)
```

The program prints nothing. It is silent if all checks pass.

A trap of the library belongs here. In PyTorch `F.kl_div(input, target)` expects the *logarithms* of the student's probabilities first and the teacher's probabilities second, and its default `reduction='mean'` divides by the number of all entries, classes included. The documentation itself warns that this is not the KL divergence and recommends `reduction='batchmean'`, which divides by the size of the first axis. For a language model with the shape (batch, position, vocabulary) even that is wrong by the factor of the positions, unless one flattens the first two axes. Errors of this kind do not crash. With the default, the distillation term is simply too weak, by a factor as large as the number of classes.

### Variants

What can a teacher show, apart from the probabilities of its answer?

**Features.** The student can be asked to reproduce intermediate results. Its layers are usually narrower, so a small learned matrix translates between the two sizes ([FitNets](https://arxiv.org/abs/1412.6550), 2014). One can also compare *attention maps*, the tables that say which word looks at which, or tables of similarities between all pairs of examples or tokens. The latter have the same size for teacher and student, whatever their widths. [TinyBERT](https://arxiv.org/abs/1909.10351) and [MiniLM](https://arxiv.org/abs/2002.10957) work in this way. Such signals help early in the training. They also force the student to calculate as the teacher does, which is not always the best way for a small network.

**The best few classes.** A language model has perhaps 100,000 classes at every position. To store all probabilities of the teacher for a billion positions would take hundreds of terabytes. So one stores only the largest $k$, perhaps 10 or 100. This is **top-$`k`$ logit distillation**. Then a question arises that is easily overlooked.

**What happens to teacher mass outside the cached classes?** Suppose that the teacher's top two probabilities are 0.6 and 0.25. The other classes carry 0.15 together. If we divide the two stored numbers by their sum, we get 0.706 and 0.294, and we teach the student that nothing else is possible. If the student shall instead keep the right total for the rest, we add a third "other" bucket with the mass 0.15, and give the student's bucket the sum of its probabilities over all classes that were left out. This keeps the total and says nothing about the division inside the bucket. The program shows both.

```python
# A teacher's two best probabilities, and a bucket for all the others.
import numpy as np

teacher = np.array([0.60, 0.25, 0.08, 0.05, 0.02])

def cross_entropy_targets(kind):
    if kind == "renormalized":
        return np.append(teacher[:2] / teacher[:2].sum(), 0.0)
    return np.append(teacher[:2], 1 - teacher[:2].sum())

def descend(target, steps=4000, rate=0.5):
    """Student logits for five classes; classes 3 to 5 share one bucket."""
    z = np.zeros(5)
    for _ in range(steps):
        p = np.exp(z - z.max())
        p /= p.sum()
        share = np.append(p[:2], p[2:].sum())
        # d loss / dz = p - target, and the bucket divides its target like p.
        want = np.append(target[:2], target[2] * p[2:] / share[2])
        z -= rate * (p - want)
    return p

for kind in ("renormalized", "with a bucket"):
    p = descend(cross_entropy_targets(kind))
    print(f"{kind:14s}: student {np.round(p, 3)}, mass outside the top two "
          f"{p[2:].sum():.3f} (teacher 0.150)")
```

The first student gives the rest almost nothing. The second keeps 0.150 for it and, without any information about the division, spreads it evenly.

**Several teachers.** The average of several models is usually better than each of them, but costs several times as much. Distillation puts it into one model. This was the purpose of the original paper. One must decide what to average. The mean of the *probabilities* is the distribution of a teacher drawn at random. The mean of the *logits* followed by a softmax is a renormalized geometric mean of the probabilities. Two teachers with (0.9, 0.1) and (0.5, 0.5) give (0.7, 0.3) in the first way. In the second, the mean of the logit differences $\log 9$ and 0 is $\log 3$, which gives (0.75, 0.25). A class that one teacher excludes is almost excluded in the second way and not in the first. State which target the student learns.

**The same architecture as the teacher.** In **self-distillation** the student is as large as the teacher, or the teacher is an earlier state of the same model. That this can help at all is surprising; [Furlanello et al.](https://arxiv.org/abs/1805.04770) (2018) report students that beat their equally large teachers. A fair test compares with a model that simply trains for as many additional steps.

**Teachers that act or plan.** A policy, a network that chooses actions, can be distilled by matching the teacher's action probabilities in states that the student visits. A planner can supply a chosen move, a distribution over moves from a search, or an estimate of their values. These teach different functions, so the target must be defined before the loss.

**A step in between.** If the student is much smaller than the teacher, a model of medium size can stand between them and learn first. [Mirzadeh et al.](https://arxiv.org/abs/1902.03393) (2019) call it a teacher assistant and report that a student can become worse when its teacher becomes too large.

### Sequences: what is copied, and who writes the text

A language model does not give one answer but a sequence of tokens. Two questions become separate.

**Which measure of difference?** Let the teacher be $p$ and the student $q$. The **forward** divergence $\mathrm{KL}(p\Vert q)$ averages over what the teacher says. It becomes large where the teacher has mass and the student has none. So the student must cover everything. The **reverse** divergence $\mathrm{KL}(q\Vert p)$ averages over what the student says. It becomes large where the student says something that the teacher would not say, and it does not complain about a missing possibility.

A small example. A teacher gives four continuations the probabilities 0.48, 0.48, 0.02 and 0.02. A weak student can only choose between two shapes: to spread evenly, 0.25 each, or to commit to the first, with 0.94, 0.02, 0.02 and 0.02. The forward divergence is 0.53 for the first student and 1.20 for the second. The reverse divergence is 0.94 and 0.57. So the forward direction prefers the student that covers, although half of its answers are bad, and the reverse direction prefers the one that commits.

For models that write text, the second behaviour is often wanted. [MiniLLM](https://arxiv.org/abs/2306.08543) (Gu et al., 2023) argues in this way and reports better answers with the reverse divergence. But the argument is about students that *cannot* represent the teacher. [Wu et al.](https://arxiv.org/abs/2404.02657) (2024) object that for large language models, whose output at each position can be any distribution, both directions have the same optimum and differ mainly in what is learned first: the forward direction begins with the likely tokens, the reverse one with the unlikely ones. Both can be right. If the student could copy the teacher everywhere, the direction would not matter. The less it can, the more it does.

**Which text?** At every position the student continues a beginning, the **prefix**. Three sources of prefixes are in use.

The first is existing text. The teacher and the student read it, and we compare their predictions at every position. This is *word-level* distillation.

The second is text that the teacher has written. If one simply trains the student on this text as if it were ordinary data, without any probabilities, one speaks of **sequence-level distillation** ([Kim and Rush](https://arxiv.org/abs/1606.07947), 2016). It needs no access to the teacher's logits, and the two models may even split words in different ways. This is what most people mean by "distilled from a stronger model": supervised fine-tuning on answers of the teacher (Chapter 35). In terms of the divergences it is the forward direction for whole sequences, estimated from samples: the student is asked to give the teacher's texts a high probability.

The third is text that the student has written itself. The teacher reads it and says at every position what it would have said. This is **on-policy distillation** ([Agarwal et al.](https://arxiv.org/abs/2306.13649), 2023, call their version GKD, generalized knowledge distillation). The word comes from reinforcement learning, where "on-policy" means that one learns from one's own behaviour.

### On-policy distillation and compounding error

Why should the student read its own text? Because this is what it will do in use. A student that has only seen the teacher's beginnings has never seen its own mistakes, and does not know how to continue after one.

A simple calculation shows how bad this can be. Suppose that the student leaves the teacher's kind of text with probability $\epsilon$ at each step, and that it is lost after that. The probability of having left by step $t$ is $1-(1-\epsilon)^t$, which is about $\epsilon t$ while it is small. The expected number of bad steps in a text of length $T$ is then about $\sum_t\epsilon t\approx\epsilon T^2/2$. A student trained on its *own* beginnings, with the teacher's advice for each, makes about $\epsilon$ errors per step in the situations that it really meets, together $\epsilon T$. With $\epsilon=0.001$ and $T=1000$ the first estimate gives 500 (a rough value, since $\epsilon t$ is no longer small; the exact sum is 368), and the second gives 1.

This is the argument that Ross, Gordon and Bagnell made for learning by imitation ([2011, §2](https://proceedings.mlr.press/v15/ross11a.html)). The quadratic growth is the worst case, for a system that cannot recover. A chain that finds its way back shows growth up to a plateau instead. The laboratory below contains such a case.

In practice one step of on-policy distillation looks like this. Give the student a prompt and let it write an answer. Give the same tokens to the teacher and read its probabilities at each position; this needs one pass and no generation. Update the student, for example with the reverse divergence at each position. No reward is needed and no judge, only a teacher whose probabilities can be read.

How expensive is it? The report on [Qwen3](https://arxiv.org/abs/2505.09388) (2025, Table 21) contains one comparison. A model with 8 billion weights was first trained on answers of a teacher and reached 55.0% on the mathematics competition AIME 2024. Reinforcement learning from there reached 67.6% and used 17,920 GPU hours. On-policy distillation reached 74.4% with 1,800. These are measurements of the authors on their models. The comparison is also not between two ways of getting the same thing: distillation needs a teacher who can already do it, and reinforcement learning does not.

### Models that think before they answer

Models that write a long chain of reasoning before the answer have made distillation popular again. The chain can be copied like any other text. For DeepSeek-R1 the [report](https://arxiv.org/abs/2501.12948) (January 2025) describes the simplest version: the large model wrote solutions, and smaller open models were trained on them with the ordinary loss, without any reinforcement learning. The distilled models did better than a model of the same size that was trained with reinforcement learning directly. Two years earlier, [Hsieh et al.](https://arxiv.org/abs/2305.02301) had reported that letting a small model predict the teacher's *reasons* in addition to the labels needs less data than labels alone.

Three things are special here. The texts are long, thousands of tokens, so the errors of an off-policy student have time to accumulate, and on-policy distillation is attractive. The answers can often be checked, so wrong solutions of the teacher are thrown away before the training. And the student may learn the *form* of thinking faster than the ability: it writes long and confident chains that lead nowhere. So evaluate the final answers and the length, not the similarity to the teacher.

**What 2026 added.** On-policy distillation became a standard step after pretraining, and most new work asks where it fails or how to make it cheaper. We report claims from abstracts of preprints that we did not check. [Li et al.](https://arxiv.org/abs/2604.13016) (April) find that it works only if teacher and student "think" in compatible ways, and if the teacher can do something that the student has not yet seen. [He et al.](https://arxiv.org/abs/2612.40441) (December) find that the 5% of the tokens with the largest gradients account for over 90% of the useful signal, and that training on 1% of the tokens can match training on all. [Zhong et al.](https://arxiv.org/abs/2612.36522) (December) compare ten methods that combine several teachers in one student: the simple ones already come close to the teachers, but on tasks with several rounds of action all of them degrade.

### Why soft targets help: a variance argument

We said that a teacher's probabilities contain more information than a label. Can this be made precise? Yes, in one clean case.

Imagine that the input does not determine the class completely. Let $p^\ast(y\mid x)$ be the true probability of the class $y$ for the input $x$ (the **Bayes probabilities**). A label is one draw from it. If an image is a 3 with probability 0.7 and an 8 with probability 0.3, then a data set contains it with *one* of these labels, chosen by chance. Training on this label means training on a noisy copy of the truth.

Let $\ell(y,f(x))$ be the loss of the student $f$ if the class is $y$. With labels we minimize $\frac1n\sum_i\ell(y_i,f(x_i))$ over $n$ examples. With the true probabilities we minimize $\frac1n\sum_i\sum_yp^\ast(y\mid x_i)\ell(y,f(x_i))$. Both have the same expected value, because the inner sum is exactly the mean of the random term for given $x_i$. But they scatter differently around it. The law of total variance (Chapter 3) divides the variance of one term into the scatter for a fixed input and the scatter between inputs:

```math
\mathrm{Var}\big[\ell(Y,f(X))\big]=\mathbb E_X\mathrm{Var}\big[\ell(Y,f(X))\mid X\big]+\mathrm{Var}_X\Big[\textstyle\sum_yp^\ast(y\mid X)\ell(y,f(X))\Big].
```

With the true probabilities the first part is gone. So we have an estimate of the same quantity with less noise, for every student $f$. (Replacing a random term by its conditional mean is called Rao–Blackwellization in statistics.) Minimizing a less noisy estimate usually leads to a better student from the same $n$ examples.

A small calculation: for the image above, let the student say 0.6 for 3 and 0.4 for 8. The loss is 0.511 if the label is 3 and 0.916 if it is 8. The mean is 0.7 · 0.511 + 0.3 · 0.916 = 0.632, and the variance of the single loss is 0.7 · 0.3 · (0.916 − 0.511)² = 0.034. The soft target always gives 0.632.

A real teacher does not know $p^\ast$. It supplies an estimate, and the student now gets a wrong target with little noise instead of a right target with much noise. [Menon et al.](https://arxiv.org/abs/2005.10419) (2020) make this trade between bias and variance precise. It says when a teacher is useful: when its *probabilities* are good, not only its first choices. A teacher that has learned its own training data by heart returns the labels with probability 0.999, and there is nothing left to learn from it on those data.

There are other explanations for other situations. [Allen-Zhu and Li](https://arxiv.org/abs/2012.09816) (2020) study data in which each class can be recognized by several features. Networks that start differently find different features, and a student of the whole group finds more of them than a network trained alone. Here the labels have no noise at all.

**What the argument does not say.** It does not say that the student will *match* the teacher. [Stanton et al.](https://arxiv.org/abs/2106.05945) (2021) find that a large gap often remains even when the student could copy the teacher perfectly, name difficulties of optimization as a key reason, and observe that a closer match does not always mean a better student.

It also does not say that distillation is worth its price. [Busbridge et al.](https://arxiv.org/abs/2502.08606) (2025) fit a scaling law. Distillation beats ordinary training up to a certain amount of computing, which grows with the size of the student, if the teacher already exists or serves many students. If a teacher must first be trained for a single student, ordinary training is generally preferable.

### Laboratory: distillation statistics and compounding error

The first part of the program tests the variance argument where it should hold. The data come from a softmax regression, and the student has the same form. It is trained on 200 examples with drawn labels, with noisy teacher probabilities (the true logits plus normal noise of standard deviation 0.5), and with the true probabilities. The test measures the **excess risk**, how much the loss exceeds the best possible one, over 30 seeds.

The second part shows compounding error. The teacher is a chain with 60 states that spends its time mostly in 12 of them. The offline student receives the teacher's distribution for every state that the teacher visits in 200 sequences of 64 tokens. It copies it imperfectly: 3% of the mass is spread evenly, as a stand-in for limited capacity. In all other states it guesses evenly. The on-policy student starts from the same knowledge and adds the states that it reaches in five rounds of its own writing.

```python
# Distillation theory: soft labels reduce the variance of the empirical risk, and
# on-policy distillation avoids the compounding error of teacher-forced training.
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

# 1. Well-specified softmax regression: one-hot labels vs noisy teacher vs Bayes probabilities.
s45_d, s45_k = 10, 5
s45_rng0 = np.random.default_rng(4500)
s45_Wstar = s45_rng0.normal(size=(s45_d, s45_k)) * 0.8
s45_Xtest = s45_rng0.normal(size=(20000, s45_d)); s45_Ptest = softmax(s45_Xtest @ s45_Wstar, axis=1)
s45_bayes_ce = -np.mean(np.sum(s45_Ptest * np.log(s45_Ptest), 1))
def s45_fit(X, T, l2=1e-3):
    def f(wf):
        W = wf.reshape(s45_d, s45_k); Z = X @ W; lse = logsumexp(Z, axis=1)
        loss = -np.mean(np.sum(T * (Z - lse[:, None]), 1)) + 0.5 * l2 * np.sum(W ** 2)
        G = X.T @ (softmax(Z, axis=1) - T) / len(X) + l2 * W
        return loss, G.ravel()
    return minimize(f, np.zeros(s45_d * s45_k), jac=True, method="L-BFGS-B").x.reshape(s45_d, s45_k)
def s45_excess(W):
    Q = softmax(s45_Xtest @ W, axis=1)
    return -np.mean(np.sum(s45_Ptest * np.log(Q), 1)) - s45_bayes_ce   # = mean KL(p* || q)
s45_results = {"one-hot labels": [], "noisy teacher": [], "Bayes probabilities": []}
for s45_seed in range(30):
    rng = np.random.default_rng(4510 + s45_seed)
    X = rng.normal(size=(200, s45_d)); P = softmax(X @ s45_Wstar, axis=1)
    Y = np.eye(s45_k)[[rng.choice(s45_k, p=p) for p in P]]
    Pn = softmax(np.log(P) + 0.5 * rng.normal(size=P.shape), axis=1)     # teacher with logit noise
    for name, T in (("one-hot labels", Y), ("noisy teacher", Pn), ("Bayes probabilities", P)):
        s45_results[name].append(s45_excess(s45_fit(X, T)))
for name, v in s45_results.items():
    v = np.array(v); print(f"student trained on {name:19s}: excess test risk {v.mean():.4f} +/- {v.std(ddof=1) / np.sqrt(len(v)):.4f} (30 seeds, n=200)")
assert np.mean(s45_results["Bayes probabilities"]) < np.mean(s45_results["noisy teacher"]) < np.mean(s45_results["one-hot labels"])
# The variance identity behind it: Var[l(Y, f(x))] = E_x Var_Y[.|x] + Var_x E_Y[.|x] >= Var_x E_Y[.|x].
s45_q = softmax(s45_Xtest[:2000] @ (s45_Wstar * 0.7), axis=1)                   # any fixed student
s45_rngv = np.random.default_rng(4501)
s45_ys = np.array([s45_rngv.choice(s45_k, p=p) for p in s45_Ptest[:2000]])
s45_hard = -np.log(s45_q[np.arange(2000), s45_ys]); s45_soft = -np.sum(s45_Ptest[:2000] * np.log(s45_q), 1)
print(f"per-example loss: one-hot mean {s45_hard.mean():.3f} var {s45_hard.var():.3f}; soft-label mean {s45_soft.mean():.3f} var {s45_soft.var():.3f}")

# 2. Compounding error: a bigram "language model" teacher, a student distilled on teacher-visited
#    contexts (offline, teacher forcing) or on its own contexts (on-policy), same query budget.
s45_V = 60
s45_rng2 = np.random.default_rng(4520)
s45_PT = np.full((s45_V, s45_V), 1e-4)
s45_core = np.arange(12)                                               # the teacher lives on 12 states
for s in range(s45_V):
    nxt = s45_rng2.choice(s45_core, 3, replace=False); s45_PT[s, nxt] += s45_rng2.dirichlet(np.ones(3))
s45_PT /= s45_PT.sum(1, keepdims=True)
def s45_rollout(P, T, n, rng, start=0):
    x = np.full(n, start); seqs = [x]
    cum = np.cumsum(P, 1)
    for _ in range(T - 1):
        u = rng.random(n); x = (u[:, None] > cum[x]).sum(1); x = np.minimum(x, s45_V - 1); seqs.append(x)
    return np.stack(seqs, 1)
def s45_position_kl(PS, T, rng):
    seq = s45_rollout(PS, T, 4000, rng)
    prev, nxt = seq[:, :-1], seq[:, 1:]
    return np.mean(np.log(PS[prev, nxt]) - np.log(s45_PT[prev, nxt]), 0)     # KL(student || teacher) by position
def s45_student(visited, eps=0.03):
    PS = np.full((s45_V, s45_V), 1 / s45_V)                                    # unvisited rows: uniform
    for s in visited: PS[s] = (1 - eps) * s45_PT[s] + eps / s45_V              # imperfect copy (capacity limit)
    return PS
s45_offline_visit = np.unique(s45_rollout(s45_PT, 64, 200, np.random.default_rng(4521)))
s45_PS_off = s45_student(s45_offline_visit)
s45_visited = set(s45_offline_visit.tolist()); s45_PS_on = s45_student(s45_visited)
for _ in range(5):                                                             # on-policy rounds
    seen = np.unique(s45_rollout(s45_PS_on, 64, 200, np.random.default_rng(4522 + _)))
    s45_visited |= set(seen.tolist()); s45_PS_on = s45_student(s45_visited)
s45_off_pos = s45_position_kl(s45_PS_off, 513, np.random.default_rng(4530))
s45_on_pos = s45_position_kl(s45_PS_on, 513, np.random.default_rng(4531))
for s45_lo, s45_hi in ((0, 4), (28, 32), (124, 128), (508, 512)):
    print(f"positions {s45_lo + 1:3d}-{s45_hi:3d}: per-token reverse KL, teacher-forced student {s45_off_pos[s45_lo:s45_hi].mean():.3f}, "
          f"on-policy student {s45_on_pos[s45_lo:s45_hi].mean():.3f}")
s45_offmass = np.mean(~np.isin(s45_rollout(s45_PS_off, 512, 4000, np.random.default_rng(4532))[:, -1], s45_offline_visit))
print(f"teacher-forced student: fraction of sequences in a context it never received a teacher distribution for, at position 512: {s45_offmass:.3f}")
print(f"contexts with teacher distributions: offline {len(s45_offline_visit)}, on-policy {len(s45_visited)} of {s45_V}")
```

**Measured results.**

| Trained on | Excess risk |
|---|---:|
| labels | 0.1370 ± 0.0072 |
| noisy teacher | 0.0084 ± 0.0002 |
| true probabilities | 0.0007 ± 0.0000 |

(Means and standard errors over 30 seeds.) For a fixed student, the loss of a single example had mean 0.863 and variance 0.433 with drawn labels, and mean 0.860 and variance 0.138 with soft labels. The same expected risk with a third of the variance, as the identity requires.

In the second part the teacher visited 46 of the 60 states. The on-policy student knew all 60 after five rounds. The offline student's divergence per token rose from 0.060 at positions 1–4 to 0.087 at 29–32 and then stayed near that level (0.085 and 0.080 at positions 125–128 and 509–512). The on-policy student stayed between 0.032 and 0.036. At position 512 only 1.1% of the offline student's sequences were in an unknown state, but each such step costs so much that the average more than doubles. The chain finds back to known states, so the growth stops. The quadratic case of the theory needs states from which there is no return.

### An experiment that does not follow the usual story

The first laboratory was made for the theory. Now a more ordinary case: handwritten digits, 300 images with labels, a student with one layer of 16 units. The teacher is the average of five networks with two layers of 256 units, trained on the same 300 images. All students have the same start, the same order of examples and 1,000 steps. Only the target differs. We repeat everything 20 times with new divisions of the data.

```python
# Does a teacher help? Twenty small students, equal steps, only the target differs.
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits

torch.set_default_dtype(torch.float32)
torch.set_num_threads(4)
digits = load_digits()
images = torch.tensor(digits.data / 16.0 - 0.3, dtype=torch.float32)
labels = torch.tensor(digits.target)
RUNS = 20
order = torch.stack([torch.randperm(1797, generator=torch.Generator().manual_seed(s))
                     for s in range(RUNS)])
# Every run has its own division: 300 with labels, 900 without, 597 for the test.
own, free, test = order[:, :300], order[:, 300:1200], order[:, 1200:]

def layers(runs, sizes, seed):
    g = torch.Generator().manual_seed(seed)
    out = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        out.append(torch.randn(runs, a, b, generator=g) * (2 / a) ** 0.5)
        out.append(torch.zeros(runs, 1, b))
    return [p.requires_grad_() for p in out]

def scores(net, x):
    for i in range(0, len(net), 2):
        x = x @ net[i] + net[i + 1]
        if i + 2 < len(net):
            x = F.relu(x)
    return x

def fit(sizes, rows, loss_of, seed, steps=1000, lr=2e-3):
    """Train all runs at once; loss_of(logits, positions) gives one loss per run."""
    net = layers(RUNS, sizes, seed)
    opt = torch.optim.Adam(net, lr=lr)
    g = torch.Generator().manual_seed(seed + 1)
    for _ in range(steps):
        pick = rows.gather(1, torch.randint(rows.shape[1], (RUNS, 64), generator=g))
        loss = loss_of(scores(net, images[pick]), pick).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return [p.detach() for p in net]

def hard(z, pick):
    return F.cross_entropy(z.flatten(0, 1), labels[pick].flatten(),
                           reduction="none").view(RUNS, -1).mean(1)

# The teacher: five wide networks per run, trained on the 300 labelled images.
crowd = [fit([64, 256, 256, 10], own, hard, 100 + k) for k in range(5)]
with torch.no_grad():
    every = images.expand(RUNS, -1, -1)
    teacher = torch.stack([scores(net, every) for net in crowd]).mean(0)

def soft(T, factor):
    def loss(z, pick):
        rows = torch.arange(RUNS)[:, None]
        p = F.softmax(teacher[rows, pick] / T, -1)
        logq = F.log_softmax(z / T, -1)
        return factor * (p * (p.clamp_min(1e-12).log() - logq)).sum(-1).mean(1)
    return loss

def report(name, logits, base=None):
    truth = labels[test]
    z = logits.gather(1, test[..., None].expand(-1, -1, 10))
    wrong = 100 * (z.argmax(-1) != truth).float().mean(1)
    nll = F.cross_entropy(z.flatten(0, 1), truth.flatten(),
                          reduction="none").view(RUNS, -1).mean(1)
    t = teacher.gather(1, test[..., None].expand(-1, -1, 10)).argmax(-1)
    agree = 100 * (z.argmax(-1) == t).float().mean()
    text = f"{name:34s} {wrong.mean():5.2f}% wrong  loss {nll.mean():.3f}  " \
           f"like the teacher {agree:5.1f}%"
    if base is not None:
        d = wrong - base
        text += f"  difference {d.mean():+.2f} ± {d.std() / RUNS**0.5:.2f}"
    print(text)
    return wrong

student = [64, 16, 10]
report("teacher (five networks)", teacher)
with torch.no_grad():
    report("one of the five", scores(crowd[0], every))
plain = fit(student, own, hard, 7)
base = report("student, labels only", scores(plain, every).detach())
for T in (1, 2, 4, 8, 20):
    net = fit(student, own, soft(T, T * T), 7)
    report(f"student, teacher, T={T}", scores(net, every).detach(), base)
net = fit(student, own, soft(4, 1.0), 7)
report("T=4 without the factor 16", scores(net, every).detach(), base)
both = torch.cat([own, free], 1)
for T in (1, 4):
    net = fit(student, both, soft(T, T * T), 7)
    report(f"T={T}, and 900 images, no labels", scores(net, every).detach(), base)
with torch.no_grad():
    z = teacher.gather(1, own[..., None].expand(-1, -1, 10))
    print(f"teacher's mean largest probability on its training images: "
          f"{F.softmax(z, -1).amax(-1).mean():.4f} (T=1), "
          f"{F.softmax(z / 4, -1).amax(-1).mean():.4f} (T=4)")
```

| Student | Test errors | Test loss | Same answer as teacher | Difference in errors to "labels only" |
|---|---:|---:|---:|---:|
| (the teacher itself) | 4.57% | 0.195 | 100% | |
| labels only | 6.26% | 0.212 | 96.5% | |
| teacher, $T=1$ | 6.27% | 0.212 | 96.5% | +0.01 ± 0.01 |
| teacher, $T=2$ | 6.42% | 0.254 | 96.5% | +0.16 ± 0.10 |
| teacher, $T=4$ | 6.37% | 0.277 | 96.7% | +0.10 ± 0.13 |
| teacher, $T=8$ | 6.21% | 0.260 | 96.9% | −0.06 ± 0.17 |
| teacher, $T=20$ | 6.28% | 0.253 | 96.9% | +0.02 ± 0.15 |
| $T=4$ without the factor $T^2$ | 6.37% | 0.277 | 96.7% | +0.10 ± 0.13 |
| $T=1$, and 900 images without labels | 5.03% | 0.175 | 97.5% | −1.23 ± 0.19 |
| $T=4$, and 900 images without labels | 5.74% | 0.242 | 97.5% | −0.53 ± 0.18 |

On the same 300 images the teacher does not help at all, at no temperature. The last line of the program's output says why at temperature 1: the teacher's largest probability on its own training images is 0.9999 on average. It has learned the labels by heart and returns them. A higher temperature makes the numbers softer, but what becomes visible did not make these students better, and their loss, which judges the probabilities, became worse. (They were trained to match softened probabilities and are used at temperature 1.)

What does help is new input. The teacher can comment on 900 images for which nobody has a label, and there its opinion is worth something. The errors fall by 1.2 points. Here temperature 1 is better than 4.

The line "without the factor" is equal to the line above it in all digits. This is the property of Adam that we discussed.

What does the experiment not show? It is a tiny problem with clean labels. With noisy labels, with more classes, with a teacher that was trained on other data, or with other hyperparameters the result can differ, and the literature contains many cases where a temperature of 2 to 5 helped. The safe conclusion is narrow: *the input data of the student matter, a teacher that has memorized the student's data teaches little on them, and the temperature is a hyperparameter to be tested, not a source of gain by itself.* [Beyer et al.](https://arxiv.org/abs/2106.05237) (2021) come from another side to a related conclusion for large image models: show teacher and student the same crops of the images, and train for a very long time.

### When distillation is the wrong tool

If the student lacks the capacity for the teacher's function, distillation cannot close the gap. If the teacher is wrong or badly calibrated on the data of the application, the student inherits it. Generating the teacher's answers can cost more than the training of the student. And part of a reported gain may come from more training or more data, not from the teacher. So always report the student that was trained on labels alone with the same number of steps, and if possible with the same input data.

**Data and licences, in short.** The outputs of many commercial models may not be used to train competing models, by the terms of the provider. Licences of open models differ on this point, too. This is a question for a lawyer and should be asked before the data are generated. Providers also try to detect or prevent the copying of their models; [Javaheri et al.](https://arxiv.org/abs/2609.35699) (preprint, 2026) argue that several defences fail once the copier continues with reinforcement learning.

A student can also take over what nobody intended. [Cloud et al.](https://arxiv.org/abs/2507.14805) (2025) let a teacher with some trait, for example a liking for owls, write nothing but sequences of numbers. A student trained on these numbers acquired the trait. This happened when teacher and student started from the same base model, and not when they came from different ones. Filtering the text for the unwanted content did not prevent it. So the safety tests of the teacher do not replace those of the student.

### Practice

**1.** Teacher logits are (3, 1, 0). Calculate the probabilities at the temperatures 1 and 3.

*Solution.* At 1: $e^3=20.09$, $e^1=2.72$, 1; the sum is 23.80, so 0.844, 0.114, 0.042. At 3: $e^1=2.718$, $e^{1/3}=1.396$, 1; the sum is 5.114, so 0.532, 0.273, 0.196.

**2.** Somebody trains with $\lambda=0.5$ and tries the temperatures 1 and 10, but forgets the factor $\tau^2$. What happens at 10?

*Solution.* The gradient of the soft term is about 100 times smaller than it would be with the factor. The training is nearly the same as with the labels alone, only with half the weight. This person will conclude that high temperatures "do not help".

**3.** You have 10,000 labelled and 10 million unlabelled sentences, and a teacher with 94% accuracy. A small classifier reaches 88% on the labels. What do you do?

*Solution.* Let the teacher score the unlabelled sentences, or those that resemble the application, and train the student on its probabilities, mixed with the labelled data. Keep a test set that neither has seen. Compare with a student that uses the teacher's hard answers, to learn whether the probabilities add something. Check the groups for which the teacher is weak, because its errors are copied 10 million times.

## Quantization

### Uniform affine quantization

We now write down in general what we did with the scale 0.5. A **uniform affine quantizer** chooses a grid of real numbers with equal distances and stores the index of the nearest grid value. ("Uniform" means equal steps, "affine" means that the grid may be shifted.) Let $q_{\min}$ and $q_{\max}$ be the smallest and the largest code, for example 0 and 255. Let $s>0$ be the scale and $z$ the zero point, a whole number. Encoding and decoding are

```math
q=\mathop{\mathrm{clip}}\nolimits \big(\mathop{\mathrm{round}}\nolimits (x/s)+z,\ q_{\min},q_{\max}\big),
\qquad \hat x=s(q-z).
```

Read the first formula from the inside. Dividing by $s$ expresses the number in steps of the grid. Rounding chooses the nearest whole number of steps. Adding $z$ moves the zero to its code. Clipping replaces a code below $q_{\min}$ by $q_{\min}$ and one above $q_{\max}$ by $q_{\max}$.

**How to choose $s$ and $z$ for a wanted range.** Suppose that the numbers lie between $\alpha$ and $\beta$, with $\alpha< \beta$. First extend the range so that it contains zero, if it does not already. Zero is special: padding, ReLU outputs and pruned weights are exactly zero and should stay so. Then choose $s=(\beta-\alpha)/(q_{\max}-q_{\min})$. If all $2^b$ codes of $b$ bits are used, the denominator is $2^b-1$, the number of steps between $2^b$ points.

The code of zero should satisfy $\alpha=s(q_{\min}-z)$, which gives $z=q_{\min}-\alpha/s$. This is usually not a whole number. We round it, and keep it inside the allowed codes. The ends of the represented range then shift by at most half a step, and zero is represented exactly.

**Symmetric quantization** sets $z=0$ and uses the codes $-Q$ to $Q$ with $Q=2^{b-1}-1$, so that $s=\beta/Q$ for the range from $-\beta$ to $\beta$. One code, the most negative one, stays unused. This is the usual choice for weights, which lie on both sides of zero, because without a zero point the matrix product is simpler. An asymmetric grid is worth its trouble for numbers that lie on one side, such as the outputs of ReLU: a symmetric grid would waste half of its codes on them.

**Quick exercise.** With unsigned two-bit codes 0, 1, 2, 3 and the wanted range from −1 to 2, find $s$ and $z$. What do 0.6 and 2.8 become after encoding and decoding?

**Solution.** The range covers three units and there are three steps, so $s=1$. The zero point is 0 − (−1)/1 = 1. For 0.6, rounding gives 1, and adding the zero point gives the code 2, which decodes to 1. For 2.8, rounding gives 3, and adding the zero point gives 4. Clipping to the code 3 makes it decode to 2. The first error is ordinary rounding. The second includes clipping at the end of the grid.

**Granularity.** How many numbers share one scale? One scale may serve a whole matrix (**per tensor**). It may serve each output, that is, each row of the weights (**per channel**, the standard for 8-bit weights). For activations it may serve each token (**per token**), since tokens differ in size. Or it may serve each group of $g$ neighbours within a row (**per group**, for example $g=32$ or 128, standard for 4-bit weights).

Finer scales reduce the error, because a large value spoils only its own group. They cost bytes. And they make the kernel more complicated: a scale for a whole row or token can be multiplied at the end, a scale for a group must be applied inside the loop (Chapter 39 shows both).

### The quantizer as code

This function is asked for in many interviews, often in steps: first symmetric for a whole matrix, then with a zero point, then with a scale for each row. The trick for the last step is to keep the reduced axis (`keepdim=True`), so that the scales have the shape (rows, 1) and divide each row by its own number.

```python
# Quantize a matrix: one grid for all, or one grid for each row.
import torch

def find_grid(x, bits, symmetric, per_row):
    """Returns scale and zero point with shape (1, 1) or (rows, 1)."""
    dims = (1,) if per_row else (0, 1)
    if symmetric:
        largest_code = 2 ** (bits - 1) - 1
        scale = x.abs().amax(dim=dims, keepdim=True) / largest_code
        scale = torch.where(scale > 0, scale, torch.ones_like(scale))
        return scale, torch.zeros_like(scale)
    # The range must contain zero, so that zero is exact.
    low = x.amin(dim=dims, keepdim=True).clamp(max=0.0)
    high = x.amax(dim=dims, keepdim=True).clamp(min=0.0)
    scale = (high - low) / (2**bits - 1)
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    zero_point = (-low / scale).round()
    return scale, zero_point

def quantize(x, scale, zero_point, bits, symmetric):
    if symmetric:
        low_code, high_code = -(2 ** (bits - 1) - 1), 2 ** (bits - 1) - 1
    else:
        low_code, high_code = 0, 2**bits - 1
    codes = (x / scale).round() + zero_point
    return codes.clamp(low_code, high_code).to(torch.int32)

def dequantize(codes, scale, zero_point):
    return (codes - zero_point) * scale

W = torch.tensor([[1.1, -0.4, 0.2], [-0.05, 0.03, 0.01]])
for symmetric in (True, False):
    for per_row in (False, True):
        scale, zero_point = find_grid(W, 4, symmetric, per_row)
        codes = quantize(W, scale, zero_point, 4, symmetric)
        back = dequantize(codes, scale, zero_point)
        print("symmetric " if symmetric else "asymmetric",
              "per row   " if per_row else "per matrix",
              "scales", [round(v, 4) for v in scale.flatten().tolist()],
              "codes", codes.tolist(),
              "second row", [round(v, 3) for v in back[1].tolist()])
```

The first row is the one that we know, (1.1, −0.4, 0.2). The second row is much smaller. Follow the symmetric case with one scale for the whole matrix. With 4 bits the largest code is 7, so the scale is 1.1/7 = 0.157. The first row gets 1.1/0.157 = 7, −0.4/0.157 = −2.55, rounded to −3, and 0.2/0.157 = 1.27, rounded to 1. The largest weight of the second row is 0.05/0.157 = 0.32 steps, so the whole row becomes zero.

| Grid | Scales | Codes of row 2 | Row 2 after decoding |
|---|---|---|---|
| symmetric, one for all | 0.1571 | 0, 0, 0 | 0, 0, 0 |
| symmetric, per row | 0.1571; 0.0071 | −7, 4, 1 | −0.050, 0.029, 0.007 |
| asymmetric, one for all | 0.1 | 4, 4, 4 | 0, 0, 0 |
| asymmetric, per row | 0.1; 0.0053 | 0, 15, 11 | −0.048, 0.032, 0.011 |

(The original row is −0.05, 0.03, 0.01.) In the asymmetric case the first row has the range from −0.4 to 1.1, 1.5 in 15 steps, so the scale is 0.1 and the zero point 4. All three weights lie on the grid by chance.

*What the interviewer may ask next.* Why does the code test for a scale of zero? A row of zeros would give 0/0. Why `int32` and not `int8`? For readability; stored codes should be `int8`, or packed if they have 4 bits. Which weights are clipped? None here, because the range is the full range.

### Turning integer codes into a dot product

A processor should calculate with the codes directly. Let $q^x_j$ and $q^w_j$ be the integer codes of an activation $x_j$ and a weight $w_j$, with scales $s_x,s_w$ and zero points $z_x,z_w$. The dot product of the decoded values is

```math
s_xs_w\sum_{j=1}^d(q_j^x-z_x)(q_j^w-z_w).
```

For the activation codes (2, 0) with scale 0.5 and zero point 1, the decoded values are (0.5, −0.5). For the weight codes (3, 2) with scale 0.25 and zero point 2, the decoded row is (0.25, 0). The centred integer products add up to 1 · 1 + (−1) · 0 = 1, and the product of the scales is 0.125, which is the decoded dot product. Multiplying the raw codes would give 2 · 3 + 0 · 2 = 6. The zero points must be subtracted, and Chapter 39 shows how a kernel does this cheaply.

If the scales are constant over the whole sum, add the integers first and multiply by $s_xs_w$ once. With a scale for each group, calculate the sum of each group, multiply it by its scale, and add the groups.

**How large can the sum become?** Signed 8-bit codes with zero point zero have products up to $128^2$. A sum of 4,096 such terms can reach 67,108,864. This is too large for a signed 16-bit number and fits easily into 32 bits. With unsigned codes and zero points, calculate the bound with the largest centred code.

**Strange inputs.** The policy for special cases is part of the format. If all calibration values are zero, the range has zero width, the formula gives $s=0$, and $x/s$ is undefined. An implementation can choose any positive scale and a valid code for zero, and all values are encoded exactly. A channel that contains only the number 2 can use the range from 0 to 2. For unsigned two-bit codes this gives $s=2/3$ and $z=0$, and both zero and 2 are exact. A negative constant uses the range from its value to zero.

**The order of two operations.** Many libraries round a tie, such as 0.5, to the even neighbour. Then adding an odd zero point before the rounding can change the code. With $s=0.5$, $z=1$ and $x=0.25$, our formula rounds $x/s=0.5$ to 0 and then adds 1. Rounding $x/s+z=1.5$ instead gives 2. Neither is wrong, but calibration and runtime must agree, and tests should contain such values ([Jacob et al., §2.2–2.3](https://arxiv.org/abs/1712.05877)).

**Only whole numbers, from beginning to end.** Small processors often have no floating-point unit. The output of a layer must then get its own scale $s_y$ without any real multiplication. The real factor is $M=s_xs_w/s_y$, usually smaller than one. The trick of Jacob et al. is to write it as $M\approx m\cdot2^{-k}$ with a whole number $m$ of about 30 bits. Then multiply the integer sum by $m$ and shift the result $k$ places to the right. A bias must be added in the scale of the sum, $s_xs_w$, as a 32-bit number. The program builds such a layer and compares it with real numbers. It also shows how two 4-bit codes are packed into one byte.

```python
# A layer that calculates only with whole numbers, and 4-bit packing.
import numpy as np

rng = np.random.default_rng(452)
W = rng.normal(size=(16, 64)) / 8
b = rng.normal(size=16)
X = np.maximum(rng.normal(size=(1000, 64)), 0)
Y = np.maximum(X @ W.T + b, 0)

# Scales: inputs and outputs 0..255 with zero point 0 (they are never negative),
# weights -127..127 with one scale per output.
sx, sy = X.max() / 255, Y.max() / 255
sw = np.abs(W).max(1) / 127
qx = np.clip(np.rint(X / sx), 0, 255).astype(np.int32)
qw = np.rint(W / sw[:, None]).astype(np.int32)
qb = np.rint(b / (sx * sw)).astype(np.int32)

# Real factor sx * sw / sy, written as m * 2**-shift with a whole number m.
factor = sx * sw / sy
shift = 30 - np.floor(np.log2(factor)).astype(int) - 1
m = np.rint(factor * 2.0**shift).astype(np.int64)
assert np.all((m >= 2**29) & (m <= 2**30))

total = qx @ qw.T + qb
half = np.int64(1) << (shift - 1)
qy = np.clip((total.astype(np.int64) * m + half) >> shift, 0, 255)
error = np.sqrt(np.mean((qy * sy - Y) ** 2) / np.mean(Y**2))
print(f"largest sum {np.abs(total).max()} (32 bits hold 2147483647), "
      f"relative error {error:.4f}, half a step is {sy / 2:.4f}")

def pack(codes):
    """Two codes of -8..7 per byte: the first in the lower half."""
    u = (codes + 8).astype(np.uint8).reshape(codes.shape[0], -1, 2)
    return u[..., 0] | (u[..., 1] << 4)

def unpack(data):
    low, high = data & 15, data >> 4
    pair = np.stack([low, high], -1).reshape(data.shape[0], -1)
    return pair.astype(np.int8) - 8

def store(W, group=32):
    G = W.reshape(len(W), -1, group)
    s = (np.abs(G).max(-1) / 7).astype(np.float16)
    s = np.maximum(s, np.float16(1e-7))
    codes = np.clip(np.rint(G / s[..., None]), -8, 7).astype(np.int8)
    return pack(codes.reshape(W.shape)), s

data, s = store(W)
again = unpack(data).reshape(16, -1, 32) * s[..., None]
assert np.array_equal(pack(unpack(data)), data)
print(f"4 bits in groups of 32: {data.nbytes} + {s.nbytes} bytes = "
      f"{8 * (data.nbytes + s.nbytes) / W.size:.2f} bits per weight, error "
      f"{np.linalg.norm(again.reshape(W.shape) - W) / np.linalg.norm(W):.3f}")
```

The integer layer differs from the real one by 0.56% in relative size, about what 8-bit rounding of inputs, weights and outputs gives together. The packed weights need 512 + 64 bytes for 1,024 weights, 4.50 bits per weight as calculated above, with an error of 9.7% of their size. The assertion checks that packing and unpacking lose nothing.

### Quantization noise and SQNR

When nothing is clipped, rounding to the nearest grid point gives an error $e=\hat x-x$ of at most $s/2$ in absolute value. How large is it typically? A common model says that every error between $-s/2$ and $s/2$ is equally likely. This is a good approximation if the numbers spread over many grid cells and their density changes little within one cell. For a tensor that contains only a few different values it can be wrong.

The mean of such an error is zero by symmetry. The density on the interval is $1/s$, since the total probability must be one. So the variance is

```math
\mathop{\mathrm{Var}}\nolimits (e)=\frac1s\int_{-s/2}^{s/2}u^2\,du
=\frac1s\cdot\frac{2(s/2)^3}{3}=\frac{s^2}{12}.
```

This small formula, *a twelfth of the squared step*, is used again and again. For $s=0.5$ the typical error is $\sqrt{0.25/12}=0.144$.

Now compare the error with the signal. Assume a signal with mean zero and variance $\sigma_x^2$ and a symmetric range from $-\beta$ to $\beta$. For many levels, $s\approx2\beta 2^{-b}$. The **signal-to-quantization-noise ratio** (SQNR) divides the two variances. Engineers write it in decibels (dB), ten times the logarithm to base 10:

```math
\mathrm{SQNR}=\frac{\sigma_x^2}{s^2/12}
\approx\frac{3\sigma_x^2}{\beta^2}\,2^{2b},
\qquad
10\log_{10}\mathrm{SQNR}\approx6.02b+10\log_{10}\frac{3\sigma_x^2}{\beta^2}.
```

One more bit halves the step at the same range and quarters the error variance, which is $10\log_{10}4\approx6.02$ dB. So with 8 bits the error is 24 dB smaller than with 4 bits, a factor 250 in variance and 16 in size. The second term is a penalty for a range that is wide compared to the typical value. If $\beta=10\sigma_x$, it is −15 dB, two and a half bits lost. This is the number behind the sentence "outliers waste bits".

**Propagation through a layer.** What does an error of the weights do to the output $y=Wx$? Suppose that all weight errors are independent, with mean zero and variance $\sigma_e^2$. One output changes by the sum of (error of weight $j$) · $x_j$. The variances add, so the output error has the variance $\sigma_e^2\sum_jx_j^2=\sigma_e^2\Vert x\Vert^2$. It depends on the activations and not only on the weights. An input that is ten times larger contributes a hundred times more. This is the reason for all methods that look at data: the cost of a weight error is what it does to the outputs on real inputs, $\Vert(W-\hat W)X\Vert_F^2$, where $X$ contains the calibration inputs as columns and $\Vert\cdot\Vert_F^2$ is the sum of all squared entries.

### Choosing the clipping range for a Gaussian

A wide range means coarse steps for all. A narrow one cuts the large values. Where is the best compromise?

Take a signal from the standard normal distribution, quantized symmetrically on the range from $-\beta$ to $\beta$ with $b$ bits. The mean squared error has two parts. Inside, rounding contributes about $s^2/12$ with $s=2\beta/(2^b-1)$, times the probability of being inside. Outside, clipping contributes $2\int_\beta^\infty(x-\beta)^2\varphi(x)\thinspace dx$, where $\varphi$ is the normal density. The first part grows like $\beta^2$. The second falls quickly.

Minimizing numerically gives an optimal $\beta$ near 2.5 standard deviations at 4 bits and near 4 at 8 bits (the program at the end of this part calculates both). At 4 bits, a range of ±4 standard deviations instead of the optimum roughly doubles the error.

Two lessons follow. Few bits call for more clipping, so the choice of the range matters more at 4 bits than at 8. And the best range depends on the tails. For numbers with outliers the maximum is a poor choice.

At 2 or 3 bits, or for nearly constant numbers, the formula $s^2/12$ itself is only a rough guide, because the error is then no longer independent of the signal.

**Ranges from data.** For weights we know all values. For activations we must estimate the range from calibration data. Three rules are common. *Smallest and largest*: simple, never clips the sample, and is ruined by one outlier. *Percentile*: leave out, say, the most extreme 0.1%. *Least error*: try many ranges and take the one with the smallest squared error on the sample. (A variant chooses the range whose rounded histogram has the smallest KL divergence from the original one.) The program compares them on fresh data.

```python
# How should the range of the inputs of a layer be chosen? Three rules, 8 and 4 bits.
import numpy as np

rng = np.random.default_rng(451)

def data(kind, n):
    if kind == "bell curve":
        return rng.normal(size=n)
    if kind == "after ReLU":
        return np.maximum(rng.normal(size=n), 0)
    x = rng.normal(size=n)
    x[rng.random(n) < 0.0005] *= 40
    return x

def affine(low, high, bits):
    """Scale and zero point for the codes 0 .. 2**bits - 1; zero stays exact."""
    low, high = min(low, 0.0), max(high, 0.0)
    scale = (high - low) / (2**bits - 1) or 1.0
    zero = int(np.clip(np.rint(-low / scale), 0, 2**bits - 1))
    return scale, zero

def round_trip(x, scale, zero, bits):
    q = np.clip(np.rint(x / scale) + zero, 0, 2**bits - 1)
    return scale * (q - zero)

def best_range(x, bits):
    """Shrink the observed range step by step; keep the least squared error."""
    tried = []
    for part in np.geomspace(1, 0.01, 60):
        a = affine(x.min() * part, x.max() * part, bits)
        tried.append((np.mean((round_trip(x, *a, bits) - x) ** 2), a))
    return min(tried)[1]

print("signal-to-noise ratio in dB on new data")
for kind in ("bell curve", "after ReLU", "with outliers"):
    seen, new = data(kind, 20_000), data(kind, 200_000)
    for bits in (8, 4):
        rules = {
            "smallest and largest": affine(seen.min(), seen.max(), bits),
            "99.9% in the middle": affine(*np.quantile(seen, [5e-4, 1 - 5e-4]), bits),
            "least error": best_range(seen, bits),
        }
        text = []
        for name, (scale, zero) in rules.items():
            e = round_trip(new, scale, zero, bits) - new
            text.append(f"{name} {10 * np.log10(np.mean(new**2) / np.mean(e**2)):5.1f}")
        print(f"{kind:14s}{bits} bits: " + ", ".join(text))
```

| Data | Bits | Smallest and largest | Middle 99.9% | Least error |
|---|---:|---:|---:|---:|
| bell curve | 8 | 40.3 dB | 35.9 dB | 40.1 dB |
| bell curve | 4 | 16.0 | 18.0 | 19.2 |
| after ReLU | 8 | 45.8 | 38.1 | 45.8 |
| after ReLU | 4 | 21.2 | 23.9 | 24.3 |
| bell curve, 1 of 2,000 values 40 times larger | 8 | 9.9 | 4.4 | 9.9 |
| the same | 4 | 1.6 | 4.3 | 4.5 |

A fixed percentile is good at 4 bits and bad at 8: with 256 codes there is no need to cut anything. The rule of the least error is always near the best. But look at the last two rows. With outliers no range is good. Either the outliers are cut, and they carry almost half of the energy, or all the others get a coarse grid. *A problem that the range cannot solve must be solved by changing the numbers.* This is what scaling and rotation will do.

### Static and dynamic scales

A **static** activation scale is calculated once, from calibration data, and used for ever. It costs nothing at run time. If later inputs are larger, they are clipped. A **dynamic** scale is calculated from the numbers themselves each time, for a tensor, a token or a group. It adapts, and needs one additional pass over the numbers before they can be rounded. Test both on the same recorded activations, and include a token with an outlier and a row of zeros.

Sometimes the errors of a layer push its outputs in one direction, as in our layer on paper, where all errors were negative. Then a simple correction helps. With $e(x)=Wx-\hat W x$, add the mean of $e(x)$ over the calibration data to the bias of the compressed layer. This **bias correction** cancels the average error. In our example the mean error with scale 0.5 is (1.1 + 0.5 + 0.3 + 0.9)/4 = 0.7, and adding it reduces the sum of squares from 2.36 to 2.36 − 4 · 0.7² = 0.40. The variation between inputs remains, and if the inputs change their mean, so does the error.

### Stochastic rounding is unbiased but noisier

Rounding to nearest maps a number between the grid points $ks$ and $(k+1)s$ always to the same neighbour. **Stochastic rounding** decides by chance. It goes up with the probability $f=x/s-k$, the position between the two neighbours, and down otherwise. For 2.3 on a grid of step 1, the result is 3 in 30% of the cases. The mean and the variance are

```math
\mathbb E[\hat x]=(1-f)ks+f(k+1)s=x,\qquad
\mathrm{Var}[\hat x]=f(1-f)s^2.
```

(For the variance: the result is $ks$ plus $s$ times a coin with probability $f$, and such a coin has the variance $f(1-f)$.) So the rounding is right on average. If all positions $f$ are equally likely, the average of $f(1-f)$ is 1/2 − 1/3 = 1/6. The mean squared error is $s^2/6$, twice as large as the $s^2/12$ of rounding to nearest.

For storing a finished weight once, stochastic rounding is therefore worse. It is useful when many small changes are added up in a coarse format. If each change is less than half a step, rounding to nearest discards it every time, and the number never moves. Stochastic rounding keeps the expected effect. This is why some recipes for training in FP8 or FP4 use it, or keep a copy in higher precision (Chapter 40).

### Integer and floating-point formats spend precision differently

An INT8 grid has the same absolute step everywhere. So its *relative* error is large for small values and small near the end of the range. A floating-point format has about the same relative step everywhere. With $m$ digits after the leading one, the relative rounding error of a normal number is at most $2^{-(m+1)}$.

FP8 E4M3 has three such digits, so a relative error of at most 1/16, over a range of about $2^{17}$ between its smallest and largest number. E5M2 has two digits, a relative error of up to 1/8 and a much wider range, which is why it was proposed for gradients.

Which is better? For numbers with a bell-shaped distribution and a well-chosen scale, INT8 usually has the smaller squared error. For numbers that spread over several powers of ten, FP8 degrades more gently. A third way is a table of freely chosen levels. **NF4** places its sixteen levels according to the quantiles of a normal distribution, so that each level is used about equally often for bell-shaped weights.

### Optimal scalar quantizers: Lloyd–Max and NF4

If levels may lie anywhere, where should they lie? A uniform grid puts as many levels into a region where numbers are rare as into one of the same width where they are frequent. This looks wasteful.

Let $f(x)$ be the density of the numbers. A quantizer with free levels has thresholds $t_0< t_1<\dots$ and assigns all values of the cell between $t_{k-1}$ and $t_k$ to the level $c_k$. The mean squared error is

```math
\sum_k\int_{t_{k-1}}^{t_k}(x-c_k)^2f(x)\,dx.
```

We cannot minimize over thresholds and levels at once in closed form, but each alone is easy.

*Fix the levels.* Moving the threshold $t_k$ to the right transfers a little mass from the level $c_{k+1}$ to $c_k$. The derivative of the error is $[(t_k-c_k)^2-(t_k-c_{k+1})^2]f(t_k)$. Where the density is positive this is zero exactly if $t_k$ is equally far from both levels. So the best threshold is the midpoint, and every number goes to its nearest level.

*Fix the thresholds.* The derivative with respect to a level is $2\int_{t_{k-1}}^{t_k}(c_k-x)f(x)\thinspace dx$. It vanishes if $c_k$ is the mean of the numbers in its cell.

Each of these steps lowers the error or leaves it unchanged. Repeating them in turn is the **Lloyd–Max method**. The reader may recognize k-means clustering (Chapter 10) in one dimension. As there, the result can depend on the start, and an empty cell needs its own rule ([Lloyd, §III](https://doi.org/10.1109/TIT.1982.1056489) · [Max, 1960](https://doi.org/10.1109/TIT.1960.1057548)).

**A case that can be solved by hand.** Take a standard normal distribution and only two levels, one bit. By symmetry the threshold is 0. The level is the mean of the positive half. The normal density satisfies $\varphi'(x)=-x\varphi(x)$, so $\int_0^\infty x\varphi(x)\thinspace dx=\varphi(0)=1/\sqrt{2\pi}$. The half has the probability 1/2, so its mean is $2/\sqrt{2\pi}=\sqrt{2/\pi}\approx0.798$. The error is the variance that remains: $1-2/\pi\approx0.363$. (Expand $(x-c)^2$ and use that $c$ is the mean of its cell: what remains is $\mathbb E[x^2]-\mathbb E[c^2]$.) So one bit per weight, with the best scale, keeps 64% of the energy of a bell-shaped weight. We will meet the level 0.8 times the standard deviation again: it is the mean absolute value, which 1-bit networks use as their scale.

For more levels the mean of a cell is $[\varphi(t_{k-1})-\varphi(t_k)]/[\Phi(t_k)-\Phi(t_{k-1})]$, by the same integral, where $\Phi$ is the distribution function.

**NF4** solves a different problem. [QLoRA](https://arxiv.org/abs/2305.14314) places 16 levels at quantiles of a normal distribution, scales them to the range from −1 to 1, includes an exact zero, and divides each block of 64 weights by its largest absolute value. Levels that are used equally often carry the most information per code, in the sense of entropy. They do not give the least squared error: Lloyd–Max levels lie more evenly, because a rare large error counts with its square.

Two details matter in practice. Since the block is divided by its maximum, the largest value of each block is always hit exactly, so the numbers inside a block are not quite normally distributed. And freely chosen levels must be decoded with a table inside the kernel, which costs instructions that a uniform grid does not need.

### Vector and lattice quantization

So far every number is rounded alone. Can one do better by rounding several together? Yes, and one can say how much there is to gain.

Information theory gives a limit. For independent normal numbers with variance $\sigma^2$ no method with $R$ bits per number can have a smaller mean squared error than $D(R)=\sigma^22^{-2R}$ (the **rate–distortion function**). At 2 bits this is 0.0625 for variance 1. The Lloyd–Max quantizer with 2 bits reaches 0.1175, almost twice as much. The limit is reached only by coding very many numbers jointly.

Where is the loss? One part is the *shape of the cells*. Rounding two numbers separately divides the plane into squares. The corners of a square are far from its centre. Hexagons cover the plane too, and their corners are nearer. In many dimensions the best cells approach balls. In the limit this gains a factor $\pi e/6$ in the squared error, 1.53 dB or 0.254 bits per number. The other part is the *use of the codes*: a grid of independent roundings spends codes on combinations that hardly occur, such as "all eight numbers very large".

At 8 bits a quarter of a bit is unimportant. At 2 bits it is an eighth of the budget. Therefore the best methods for 2 bits quantize groups of weights.

[QuIP#](https://arxiv.org/abs/2402.04396) rounds groups of eight weights to a list of $2^{16}$ vectors, 2 bits per weight, taken from the $E_8$ lattice, the densest regular packing of balls in eight dimensions. Because of the symmetry of the lattice, only 1 KiB of tables is needed for decoding (§4.2). Before that, random rotations make the weights look like independent normal numbers. [AQLM](https://arxiv.org/abs/2401.06118) writes each group as a sum of vectors from several learned lists. [QTIP](https://arxiv.org/abs/2406.11235) uses a decoder with a memory, called trellis coding: the meaning of a code depends on the codes before it, which acts like a very long vector with a small table.

The price is the decoding. Each group needs a look-up or a small calculation. So these formats are useful where the memory is the limit, that is, for weights and small batches.

### Microscaling and FP4 formats

Newer GPUs multiply 4-bit floating-point numbers directly. The element is **E2M1**: a sign, two exponent bits, one digit. Its possible sizes are 0, 0.5, 1, 1.5, 2, 3, 4 and 6. Eight magnitudes cannot serve a whole matrix, so every small **block** gets a scale of its own (Chapter 6 defines the formats, Chapter 40 studies their errors).

**MXFP4** is a public standard ([OCP](https://www.opencompute.org/wp-content/uploads/2026/10/OCP_MicroXcaling_Spec_v1.1.0-1.pdf), first version 2023; [Rouhani et al.](https://arxiv.org/abs/2310.10537)). Blocks have 32 numbers, and the scale is a power of two, stored in 8 bits. Under the conversion example of [version 1.0, §6.3](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf), the scale for a block with largest value $a_{\max}$ is $2^{\lfloor\log_2a_{\max}\rfloor-2}$. The largest value divided by the scale then lies between 4 and 8. If it is above 6 it is cut, and in the other direction up to a third of the grid can remain unused.

**NVFP4** is NVIDIA's format. Blocks have 16 numbers and the scale is an FP8 number in E4M3, which can represent $a_{\max}/6$ to within about 6%. One more scale in FP32 for the whole tensor brings the block scales into the range of E4M3.

The costs are 4 + 8/32 = 4.25 bits per element for MXFP4, 4 + 8/16 = 4.5 for NVFP4, and 4 + 16/128 = 4.125 for INT4 with an FP16 scale per 128 elements. The elements of FP4 have a roughly constant relative precision, which suits numbers with outliers better than a uniform grid. Small blocks with finer scales follow the local size.

Training in FP4 is harder than inference, because gradients cover a wide range and a bias in the rounding adds up over many steps. NVIDIA's [report on NVFP4](https://arxiv.org/abs/2509.25149) (2025) trains a model with 12 billion weights on 10 trillion tokens. It uses random Hadamard transforms (explained below) against outliers in a block, two-dimensional blocks so that both passes see the same rounded weights, stochastic rounding of the gradients, and higher precision in a few layers. [Quartet](https://arxiv.org/abs/2505.14669) (2025) proposes a scheme with FP4 in all linear layers, chosen with a scaling law. Chapter 40 treats training with few bits in detail.

### Executable compression checks

The program checks the numbers of this part and some of the next: the best clipping range, the variance of stochastic rounding, the bits per weight, the decode bound, and the two small examples on error compensation and rotation that follow below.

```python
# Compression derivation checks: optimal clipping, stochastic rounding, bit counts, OBS, Hadamard.
def compression_derivation_checks():
    import numpy as np
    from scipy.integrate import quad
    from scipy.optimize import minimize_scalar
    from scipy.stats import norm
    def mse(beta, bits):
        s = 2 * beta / (2**bits - 1)
        inside = (norm.cdf(beta) - norm.cdf(-beta)) * s * s / 12
        clip = 2 * quad(lambda x: (x - beta)**2 * norm.pdf(x), beta, np.inf)[0]
        return inside + clip
    b4 = minimize_scalar(lambda b: mse(b, 4), bounds=(.5, 6), method='bounded').x
    b8 = minimize_scalar(lambda b: mse(b, 8), bounds=(1, 8), method='bounded').x
    assert 2.2 < b4 < 2.9 and 3.5 < b8 < 4.6
    assert mse(4, 4) / mse(b4, 4) > 1.8
    f = np.linspace(0, 1, 100001)
    assert np.isclose(np.mean(f * (1 - f)), 1 / 6, atol=1e-6)        # average SR variance / s^2
    assert np.isclose(4 + 16 / 128, 4.125)
    assert np.isclose(32 / 64 - (8 / 64 + 32 / (64 * 256)), 0.373, atol=1e-3)
    assert np.isclose(1e12 / 14e9, 71.4, atol=.1)
    H = np.array([[2, 1.8], [1.8, 2]]); w = np.array([.30, .25])
    q = lambda v: .5 * np.floor(v / .5 + .5)                     # round half up, as in the text
    loss = lambda d: .5 * d @ H @ d
    rtn = loss(q(w) - w)
    w2 = w.copy(); w2[0] = q(w[0])
    w2[1] = w[1] - (w2[0] - w[0]) * H[0, 1] / H[1, 1]          # OBS compensation: 0.07
    assert np.isclose(w2[1], .07)
    obs = loss(np.array([w2[0], q(w2[1])]) - w)
    assert np.isclose(rtn, .1925) and np.isclose(obs, .0125) and obs < rtn / 10
    from scipy.linalg import hadamard
    x = np.zeros(64); x[5] = 100.
    y = x @ hadamard(64) / 8
    assert np.allclose(np.abs(y), 12.5)
    s1, s2 = np.sqrt(100) / np.sqrt(.1), np.sqrt(1) / np.sqrt(.1)
    assert np.isclose((100 / s1) / (1 / s2), 10)
    print('Compression: optimal clip 4/8 bits', b4, b8, 'RTN vs OBS loss', rtn, obs)
compression_derivation_checks()
```

The clipping optimum uses the uniform model of the rounding error. At very low bit widths the exact error is somewhat different. The two other examples are exact.

### Practice

**1.** Numbers after a ReLU lie between 0 and 6. Give scale and zero point for 8 unsigned bits, and the largest rounding error. What if one uses a symmetric grid with signed 8 bits instead?

*Solution.* $s=6/255=0.0235$, $z=0$, error at most 0.0118. A symmetric grid has $s=6/127=0.0472$, twice as coarse, since the negative codes are never used. This is one bit wasted.

**2.** A layer has weights with standard deviation 0.02 and one weight of 1.0. With 8 bits and one symmetric scale for all, how many steps wide is the standard deviation? With 4 bits?

*Solution.* $s=1/127=0.0079$, so 2.5 steps: poor, but usable. With 4 bits $s=1/7=0.143$, and the standard deviation is 0.14 of a step. Almost all ordinary weights become zero.

**3.** Why is the best level for one bit the mean absolute value?

*Solution.* With levels $\pm c$ the error of a weight $w$ is $(|w|-c)^2$. The mean of this over all weights is smallest if $c$ is the mean of $|w|$.

## Quantizing a trained language model

Methods that take a finished model and a little calibration data are called **post-training quantization** (PTQ). They need minutes to hours and no labels. This is why they dominate for large language models.

### Post-training quantization of LLM weights

**The goal.** For one linear layer with calibration inputs $X$ (each column is the input vector of one token), we look for rounded weights $\hat W$ that keep $\Vert WX-\hat WX\Vert_F^2$ small. Each output uses its own row of $W$, so the problem separates into one problem for each row. Let $w$ be a row, and $\delta$ the change of it. The error of its output is

```math
\Vert\delta^\top X\Vert^2=\delta^\top XX^\top\delta=\tfrac12\delta^\top H\delta,\qquad H=2XX^\top .
```

The matrix $H$ is called the **Hessian**, the matrix of second derivatives. Its entry $H_{jk}$ says how strongly the inputs $j$ and $k$ move together. All rows share it. For our layer on paper, $XX^\top$ has the entries 19, 9 and 22 on the diagonal and 14 between the second and the third input.

**The key step: fix one weight, let the others repair.** Suppose that weight number $q$ must change by a given amount $e=\mathrm{quant}(w_q)-w_q$. The others are free. How should they change? We minimize $\frac12\delta^\top H\delta$ under the condition $\delta_q=e$. Let $e_q$ be the vector with a 1 at position $q$ and zeros elsewhere, so the condition reads $e_q^\top\delta=e$. With a Lagrange multiplier $\mu$ (Chapter 2) we set the derivative of $\frac12\delta^\top H\delta-\mu(e_q^\top\delta-e)$ to zero:

```math
H\delta=\mu e_q\quad\Rightarrow\quad\delta=\mu H^{-1}e_q .
```

The condition fixes $\mu$: the entry $q$ of $\delta$ is $`\mu[H^{-1}]_{qq}`$ and must be $e$, so $`\mu=e/[H^{-1}]_{qq}`$. The loss is $`\frac12\delta^\top H\delta=\frac12\mu\delta^\top e_q=\frac12\mu e`$. Together:

```math
\delta=-\frac{w_q-\mathrm{quant}(w_q)}{[H^{-1}]_{qq}}\thinspace H^{-1}e_q,\qquad\Delta\text{loss}=\frac{\big(w_q-\mathrm{quant}(w_q)\big)^2}{2[H^{-1}]_{qq}}.
```

This is the formula of the **Optimal Brain Surgeon** (OBS; Hassibi and Stork, 1993), which was made for removing weights. The remaining weights take over the error of the rounded one, each in proportion to its entry in a column of $H^{-1}$.

*Check it on paper.* For our layer, the determinant of $XX^\top$ is 22, and its inverse is

```math
(XX^\top)^{-1}=\frac1{22}\begin{pmatrix}2&-8&4\cr-8&274&-170\cr4&-170&107\end{pmatrix}.
```

(The factor 2 in $H$ cancels in $\delta$.) Rounding the first weight from 1.1 to 1.0 gives $e=-0.1$. The changes of the others are −0.1 · (−8)/2 = 0.4 and −0.1 · 4/2 = −0.2. These are the numbers that we used.

**GPTQ** ([Frantar et al.](https://arxiv.org/abs/2210.17323), 2022) applies this step again and again. Round the first weight of the row and repair with all others. Then the first weight is fixed for ever. Round the second and repair with the ones after it, and so on. After $d$ steps all are rounded. The last weights are rounded without help.

Three observations make this fast enough for matrices with thousands of columns.

*All rows in step.* The columns are processed in the same order for all rows. Then all rows need the same $H^{-1}$, and one step is one operation on a whole matrix.

*One factorization.* After the first weight is fixed, the next step needs the inverse of $H$ without its first row and column. It would be expensive to invert again. But let $H^{-1}=U^\top U$ with an upper triangular matrix $U$ (a Cholesky factorization, Chapter 1). Then the row $i$ of $U$, divided by $U_{ii}$, contains exactly the coefficients of step $i$. The reason: the inverse for the remaining variables $i,\dots,d$ is $\sum_{k\ge i}U_{k,\cdot}^\top U_{k,\cdot}$, the part of the product that belongs to the later rows. In its first row only the term $k=i$ contributes, since later rows of $U$ have zeros in column $i$. So this row is $U_{ii}U_{i,\cdot}$, and its first entry is $U_{ii}^2$. Their quotient is $U_{i,\cdot}/U_{ii}$. One factorization serves all steps. (That fixing the first variable removes the first row of $U$ is the usual elimination step for inverses.)

*Blocks and damping.* The updates of far columns are collected and applied in blocks, which uses the memory better. And if the inputs are nearly dependent, $H$ is nearly singular, and its inverse is huge. So a small constant is added to its diagonal. The authors use 1% of the mean diagonal entry. The calibration data in the paper are 128 random pieces of 2,048 tokens. The method took about four GPU hours for a model with 175 billion weights and reached 3 to 4 bits with small losses, by the authors' measurements.

**Who gets rounded first?** The first columns are repaired by all others, the last by none. So it is natural to round the important inputs first, those with large $H_{ii}$. This option of the later implementations is called *act-order* (activation order). It mixes the columns, which can disturb the storage in groups, and libraries offer versions that keep the groups together.

### GPTQ written to be read

If an interviewer asks for GPTQ, this is the program to write. It has one loop over the inputs with four steps. Everything else, the blocks, the groups and the damping, is engineering around it. (In programs the recorded inputs are usually the *rows* of $X$, one per token, so $X^\top X$ stands for the $XX^\top$ of the formulas.)

```python
# GPTQ for one layer, written to be read. W: (outputs, inputs).
import torch

torch.set_printoptions(precision=3, sci_mode=False)

def gptq_readable(W, X, scale, damping=0.0, show=False):
    """X: (tokens, inputs), the recorded inputs of the layer."""
    W = W.clone()
    rounded = torch.zeros_like(W)
    n_inputs = W.shape[1]
    # How strongly the inputs move together: (inputs, inputs).
    H = X.T @ X
    H = H + damping * H.diagonal().mean() * torch.eye(n_inputs, dtype=W.dtype)
    # inverse(H) = U^T U with U upper triangular.
    U = torch.linalg.cholesky(torch.linalg.inv(H), upper=True)
    for i in range(n_inputs):
        # 1. Round column i for all outputs at once: (outputs,).
        rounded[:, i] = torch.floor(W[:, i] / scale + 0.5) * scale
        # 2. What is missing now?
        missing = W[:, i] - rounded[:, i]
        # 3. How much of it does each later input replace? (inputs - i - 1,)
        shares = U[i, i + 1:] / U[i, i]
        # 4. Repair the columns that are still free.
        W[:, i + 1:] -= torch.outer(missing, shares)
        if show:
            print(f"input {i + 1}: missing {missing.numpy().round(3)}, "
                  f"shares {shares.numpy().round(3)}, "
                  f"free weights {W[:, i + 1:].numpy().round(3).tolist()}")
    return rounded

X = torch.tensor([[3, 2, 3], [0, 1, 2], [3, 0, 0], [1, 2, 3]], dtype=torch.float64)
W = torch.tensor([[1.1, -0.4, 0.2], [-0.5, 0.3, 0.1]], dtype=torch.float64)
Q = gptq_readable(W, X, scale=0.5, show=True)
nearest = torch.floor(W / 0.5 + 0.5) * 0.5
for name, V in (("nearest", nearest), ("GPTQ", Q)):
    error = ((X @ (V - W).T) ** 2).sum(0)
    print(f"{name:8s}{V.tolist()}  squared output errors {error.numpy().round(3)}")
```

The output traces the loop on both rows of our layer, with the scale 0.5.

| After input | What is missing (row 1; row 2) | Shares of the later inputs | Free weights of row 1 | Free weights of row 2 |
|---:|---|---|---|---|
| (start) | | | 1.1, −0.4, 0.2 | −0.5, 0.3, 0.1 |
| 1 | 0.1; 0 | −4, 2 | 0, 0 | 0.3, 0.1 |
| 2 | 0; −0.2 | −0.636 | 0 | −0.027 |
| 3 | 0; −0.027 | none | | |

Row 1, input 1: 1.1 is rounded to 1.0, and 0.1 is missing. The shares −4 and 2 are the entries −8/2 and 4/2 of the inverse matrix. The later weights lose 0.1 times the shares: −0.4 + 0.4 = 0 and 0.2 − 0.2 = 0.

Row 2, input 1: −0.5 lies on the grid, nothing is missing, nothing changes. Input 2: 0.3 is rounded to 0.5, so −0.2 is "missing" (there is 0.2 too much). The share comes from the inputs that are still free, 2 and 3. Their part of $X^\top X$ has the rows (9, 14) and (14, 22). The first row of its inverse is (22, −14)/2, so the share is −14/22 = −0.636. The third weight becomes 0.1 − 0.127 = −0.027 and is rounded to 0. So row 2 ends where rounding to nearest ends, with the error 0.02. Row 1 improves from 2.36 to 0.11. Compensation helps where there is something to compensate.

*What the interviewer may ask next.* What does it cost? The factorization needs about $d^3$ operations for $d$ inputs, once per layer. The loop needs $d^2$ operations for each output. Where do the calibration inputs of the *second* layer come from? In the original method, from the model whose first layers are already rounded, so that later layers see realistic inputs. What happens if an input is always zero? Then a diagonal entry of $H$ is zero and the inverse does not exist; implementations set this entry to one and the weight to zero.

### Error compensation on two weights

One more example, small enough to see why correlation is the whole point. Consider a row with two weights $w=(0.30,0.25)$ and the Hessian $`H=\begin{pmatrix}2&1.8\cr 1.8&2\end{pmatrix}`$. The two inputs are strongly correlated. The grid has the step 0.5, and halves are rounded up.

Rounding to nearest maps both weights to 0.5. The error is (0.20, 0.25) and the loss is $\frac12\delta^\top H\delta=0.1925$. With compensation, the first weight goes to 0.5, too. Because the inputs move together, the second should now go down: to 0.25 − 0.2 · 1.8/2 = 0.07. This is rounded to 0. The final error (0.20, −0.25) has the loss 0.0125, fifteen times less.

If the inputs are uncorrelated, $H$ is diagonal. Then a change of the second weight cannot replace anything of the first, the compensation is zero, and GPTQ is the same as rounding to nearest.

### GPTQ as Babai's nearest-plane algorithm

There is a picture behind the method, and it gives an error bound. The reader may skip the details and take the two consequences at the end.

For one row $w$ with $d$ weights, use $H=XX^\top/n$. We minimize $(w-q)^\top H(w-q)$ over all $q$ whose entries are multiples of the step $s$. Write $H=R^\top R$ with $R$ upper triangular. Then the error is $\Vert Rw-Rq\Vert^2$. The points $Rq$ form a **lattice**: a regular pattern of points, like the corners of tiles, but skewed. We look for the lattice point that is nearest to the target $Rw$. In high dimensions this *closest-vector problem* is hard in general (NP-hard).

A good approximate method was given by Babai in 1986. Because $R$ is triangular, the last coordinate of $Rq$ depends only on the last entry of $q$. Choose this entry first, by rounding. Geometrically, one selects the nearest of many parallel planes. Then move into this plane and do the same with the next coordinate:

```math
c_i=\mathrm{round}\Big(\frac{(Rw)_i-\sum_{j>i}R_{ij}\thinspace s\thinspace c_j}{sR_{ii}}\Big),\qquad i=d,d-1,\dots,1.
```

What is rounded here? Write $`(Rw)_i=\sum_{j\ge i}R_{ij}w_j`$. The fraction becomes $w_i/s$ plus $\sum_{j>i}(R_{ij}/R_{ii})(w_j-sc_j)/s$. So the weight $w_i$ is corrected for the rounding errors that were already made on later weights, and then rounded. This is the compensation of GPTQ, with the columns taken from the last to the first. To see that the coefficients agree: with the later errors fixed, the best real values of the first $i$ weights make the first $i$ coordinates of $R(w-q)$ zero, and solving these triangular equations gives just this correction. [Chen et al.](https://arxiv.org/abs/2507.18553) (2025) work out the full correspondence.

*First consequence: a bound.* At step $i$ the coordinate $i$ of $R(w-q)$ is $sR_{ii}f_i$, where $f_i$ is the rounding error in steps, between −1/2 and 1/2. The later choices do not change it. If nothing is clipped,

```math
(w-q)^\top H(w-q)=s^2\sum_iR_{ii}^2f_i^2\le\frac{s^2}{4}\sum_iR_{ii}^2.
```

If all $f_i$ are equally likely, the expected error is $\frac{s^2}{12}\sum_iR_{ii}^2$. For rounding to nearest it is $\frac{s^2}{12}\sum_iH_{ii}$, by the propagation formula, and $H_{ii}=\sum_{k\le i}R_{ki}^2$ contains all entries of the column. So the ratio $\sum_iR_{ii}^2/\sum_iH_{ii}$ predicts the gain of GPTQ from the inputs alone, before a single weight is rounded. It is 1 if $H$ is diagonal. For two inputs with variance 1 and correlation 0.9 it is (1 + 0.19)/2 = 0.595.

*Second consequence: the order matters.* The product of all $R_{ii}^2$ is the determinant of $H$ and does not depend on the order of the columns. But their sum does. This is why act-order can change the result.

### AWQ: why scaling salient channels helps

GPTQ rebuilds the weights. **AWQ**, activation-aware weight quantization ([Lin et al.](https://arxiv.org/abs/2306.00978), 2023), does not. It starts from the observation that few inputs of a layer are much larger than the others, and that the weights which multiply them, the **salient** ones, matter most. The authors report that protecting 1% of the weights already removes much of the damage. Storing these in 16 bits would make the kernel complicated. So AWQ stretches them instead, as we did with the third weight.

Consider a group of weights with the step $\Delta=\max_j|w_j|/q_{\max}$. Multiply the weight $j$ by $s_j>1$ and divide its input by $s_j$. The product stays the same. If $s_jw_j$ does not become the largest of the group, the step does not change. The rounding error is still about $\Delta$, but it is now multiplied by $x_j/s_j$. So its effect falls by the factor $s_j$. If $s_jw_j$ does become the largest, the step grows, and all other weights of the group suffer.

So one should stretch, but moderately. AWQ uses $s_j=\bar a_j^\alpha$, where $\bar a_j$ is the mean absolute value of input $j$, and tries 20 values of $\alpha$ between 0 (no stretching) and 1 for each layer. It keeps the one with the smallest output error. In a real network nobody divides the inputs at run time: the division is included in the operation before, for example in the scale of the normalization layer.

Because only one number per layer is chosen, there is little that can adapt to accidents of the calibration sample. This is the strength of the method and also its limit.

### Calibration data

What is a good sample? The methods estimate averages: the matrix $XX^\top$ for GPTQ, mean sizes for AWQ, ranges for activations. Each text gives thousands of tokens, so the averages settle quickly, and a few hundred texts are common.

The *kind* of text matters more. The sample should look like the application: the same languages, the chat template with its special tokens, code if code is written, and long contexts if they occur. A model that thinks before it answers should be calibrated with such chains.

How much does it matter? The evidence is mixed. [Paglieri et al.](https://arxiv.org/abs/2405.20835) (2024) found large effects of the calibration set for the older OPT models and small ones for several newer models. [Jiang et al.](https://arxiv.org/abs/2611.11079) (preprint, November 2026) report that for methods with much freedom at 2 bits, texts from the tasks help, by 1.8 points on average over ten tasks, while GPTQ and AWQ at 3 bits changed little. A general rule fits both: the fewer bits, and the more freedom the method has, the more the data matter.

There is also a warning about the goal itself. [Zhao et al.](https://arxiv.org/abs/2610.11226) (preprint, October 2026) show cases in which a lower reconstruction error gives a *worse* model. Our row (1, 0, 0) was a small example: the best on the sample and the worst on a new input.

### Activation quantization and outliers

For fast arithmetic the activations must be quantized as well. This is harder, for a reason that surprised many people. In large language models a few fixed positions of the hidden vector, the **outlier channels**, have values 10 to 100 times larger than the rest, for almost every token ([Dettmers et al.](https://arxiv.org/abs/2208.07339), 2022). In addition a very few single activations can be thousands of times larger; [Sun et al.](https://arxiv.org/abs/2402.17762) (2024) call them massive activations and find that they act like constants that the model needs. They hang together with attention sinks (Chapter 16): tokens that receive attention when a head has nothing to do. Models can also be trained so that such outliers do not arise in the first place ([Bondarenko et al.](https://arxiv.org/abs/2306.12929), 2023).

With one scale for the whole tensor, the outliers set the range. If a channel reaches 100 and the others stay below 1, then with 8 bits the step is 100/127 = 0.79, and all ordinary values become −1, 0 or 1 steps. A scale per token does not help, because each token contains the outlier channel. A scale for each channel would help, but it cannot be used: the channels are what the matrix product sums over, so their scales are not a common factor.

**LLM.int8()** separates the few outlier channels and calculates them in FP16, the rest in INT8.

**SmoothQuant** ([Xiao et al.](https://arxiv.org/abs/2211.10438), 2022) moves the difficulty from the activations into the weights. Here the inputs are rows, $Y=XW$, so channel $j$ is a column of $X$ and a row of $W$. For positive factors $s_j$,

```math
XW=(X\thinspace \mathrm{diag}(s)^{-1})(\mathrm{diag}(s)W),\qquad
s_j=\frac{\max|X_{:,j}|^\alpha}{\max|W_{j,:}|^{1-\alpha}}.
```

The first equation holds for any $s$, since the two diagonal matrices cancel. The choice of $s$ with $\alpha=1/2$ makes the new activation maximum of channel $j$ equal to the square root of (largest activation · largest weight), and the new weight maximum the same number. So both sides share the difficulty. The division is included in the normalization layer before, so it costs nothing at run time.

*By hand.* Channel 1 has activations up to 100 and weights up to 0.1, channel 2 activations up to 1 and weights up to 0.1. Then $s_1=\sqrt{100}/\sqrt{0.1}\approx31.6$ and $s_2=1/\sqrt{0.1}\approx3.16$. After scaling, the maxima of the activations are about 3.16 and 0.32, and those of the weights the same. The ratio between the channels fell from 100 to 10 in the activations and rose from 1 to 10 in the weights. The weights tolerate this better, because they have a scale for each output.

SmoothQuant and AWQ use the same identity for opposite purposes. SmoothQuant stretches the weights so that the *activations* become easy to round. AWQ stretches them so that the *weights* are rounded more finely where it counts.

**Sensitive components.** Embeddings, the output matrix, normalization, softmax, and sometimes the first and last layers usually stay in higher precision. They are few, and their errors go directly into the result. Errors of the other layers add up along the residual connections, so many errors that look small alone can matter together.

### Spreading an outlier with a Hadamard rotation

A third idea against outliers: rotate the vector, so that the large value is spread over all positions. A **rotation** here means multiplication by an orthogonal matrix $Q$, a matrix with $QQ^\top=I$. It keeps lengths and changes directions. Since

```math
xW=(xQ)(Q^\top W),
```

the product is unchanged if the weights are rotated in the opposite sense. But now $xQ$ and $Q^\top W$ are what gets rounded.

Let an activation vector with 64 entries have one outlier of 100 and zeros elsewhere. Its maximum is 100. Its root mean square value (RMS) is 100/8 = 12.5. So the range is eight times larger than the typical size. Multiply by the **Hadamard matrix** $H_{64}$ divided by 8. This matrix has only entries 1 and −1, with orthogonal rows (Chapter 40 shows how it is built). Every entry of the result has the absolute value 12.5. The ratio of maximum to RMS falls from 8 to 1.

The effect depends on the direction. A constant vector of 64 ones has the ratio 1. The same matrix maps it to a vector with one entry of 8 and zeros elsewhere, ratio 8. So a fixed rotation can create the problem that it should solve. The remedy is chance.

### Rotations and incoherence

Take $Q=DH_n/\sqrt n$, where $D$ is a diagonal matrix with independent random signs. So first flip the sign of each entry at random, then apply the Hadamard matrix. Each coordinate of $y=xQ$ is $`\sum_jD_jx_j(H_n)_{jk}/\sqrt n`$, a sum of $n$ independent terms with random signs and the sizes $|x_j|/\sqrt n$. Such a sum is rarely much larger than the root of the sum of squares. Hoeffding's inequality (Chapter 12) makes this precise: $P(|y_k|>t)\le2\exp(-nt^2/(2\Vert x\Vert^2))$.

We want this for all $n$ coordinates at once. Allow each a failure probability of $\delta/n$, set $2\exp(\cdot)=\delta/n$ and solve for $t$. With probability at least $1-\delta$,

```math
\max_k|y_k|\le\Vert x\Vert\sqrt{\frac{2\ln(2n/\delta)}{n}},\qquad\text{so}\qquad\frac{\max_k|y_k|}{\mathrm{RMS}(y)}\le\sqrt{2\ln(2n/\delta)}.
```

The second form uses that the RMS of $y$ is $\Vert x\Vert/\sqrt n$, because rotations keep the length. For $n=4096$ and $\delta=0.01$ the bound is about 5.2, whatever the vector was before. Without the rotation the ratio can be as large as $\sqrt n=64$.

This is a statement about random choices of $Q$ for a fixed $x$. It does not say that one drawn $Q$ flattens every input. For any fixed $Q$ there is a bad input, the first row of $Q^\top$, which is mapped to $(1,0,\dots,0)$. Such an input is unlikely to occur unless somebody constructs it.

The property that no entry is much larger than the others is called **incoherence**. [QuIP](https://arxiv.org/abs/2307.13304) (2023) introduced such rotations for weights and Hessians and proves error bounds for its rounding method. [QuaRot](https://arxiv.org/abs/2404.00456) (2024) uses them to quantize weights, activations and the KV cache to 4 bits. [SpinQuant](https://arxiv.org/abs/2405.16406) (2024) found that some random rotations are much better than others, with up to 13 points of difference in accuracy, and therefore *learns* the rotation. 2026 brought variants that choose the signs with calibration data instead of by chance ([Ye et al.](https://arxiv.org/abs/2612.01389), preprint).

**What must commute.** For one matrix product, a pair of rotations always cancels. If the whole hidden state of the network shall stay rotated from layer to layer, everything between must respect the rotation.

Root-mean-square normalization (RMSNorm) divides $x$ by a number that depends only on its length. A rotation keeps the length. So normalizing before or after the rotation gives the same. Its learned factor for each channel does not commute, but it can be moved into the matrix that follows.

LayerNorm also subtracts the mean of the entries. This does not commute with an arbitrary rotation. For $x=(1,1)$, subtracting the mean gives zero. The normalized Hadamard matrix of size two maps this input to $(\sqrt2,0)$, and subtracting its mean gives something different from zero. In general the subtraction commutes with $Q$ exactly if $Q$ maps the line of all constant vectors to itself. SliceGPT rewrites the subtraction as a part of the neighbouring matrices so that only an RMSNorm remains. Simply replacing LayerNorm by RMSNorm changes the function.

**What it costs.** Rotations between two layers can be multiplied into the weights once. But where a nonlinear function works on single coordinates, as inside the MLP, the rotation must be undone before and applied again after. With the Hadamard matrix this needs only additions, about $n\log_2n$ of them, but it is not free and belongs into the measurement of the speed. QuaRot reports an increase of at most 0.47 in the perplexity on WikiText-2 for its 4-bit version of Llama 2 70B ([SliceGPT, §3 and Appendix A](https://arxiv.org/abs/2401.15024) · [QuaRot, §3](https://arxiv.org/abs/2404.00456)). By now servers contain kernels for this: the documentation of vLLM (December 2026) describes checkpoints in NVFP4 with a Hadamard transform of the inputs that is combined with their quantization.

A rotation spreads a peak. It does not make the vector smaller, and it adds no codes.

### The KV cache

The keys and values that attention stores for each past token can be quantized, too. The arithmetic of the cache and the methods belong to Chapter 44; here only what follows from this chapter. In many models the *keys* have a few channels that are large for all tokens, and the values do not. So the scale should be shared along a channel, over tokens, for keys, and along a token for values. This is the finding of [KIVI](https://arxiv.org/abs/2402.02750) (2024), which stores the cache with 2 bits. An error in a key changes *where* the model looks, an error in a value only *what* it reads there. And a cache cannot be calibrated completely in advance, since it contains the text of the user. Check a default before using it: in vLLM (documentation of December 2026) an FP8 cache without calibration uses the scale 1 for everything.

### Laboratory: quantizers, GPTQ geometry, rotations and FP4 formats

The program tests the claims of the last sections on artificial data: Lloyd–Max against uniform grids and NF4, vector codes, the equality of GPTQ and Babai's algorithm, the search of AWQ, the random Hadamard rotation, and the FP4 formats.

```python
# Quantization theory: Lloyd-Max and NF4, vector quantization, GPTQ as Babai's nearest plane,
# AWQ's scale search, Hadamard incoherence and computational invariance, MX/NV FP4 formats.
import numpy as np
from scipy import stats
from scipy.linalg import hadamard

s45b_rng = np.random.default_rng(4540)

# 1. Lloyd-Max for N(0,1) at 4 bits vs the best uniform quantizer; NF4 vs INT4 with absmax blocks of 64.
def s45b_lloyd_max(levels, iters=500):
    c = stats.norm.ppf((np.arange(levels) + 0.5) / levels)
    for _ in range(iters):
        t = np.r_[-np.inf, (c[1:] + c[:-1]) / 2, np.inf]               # nearest-neighbour thresholds
        pa, pb = stats.norm.cdf(t[:-1]), stats.norm.cdf(t[1:])
        c = (stats.norm.pdf(t[:-1]) - stats.norm.pdf(t[1:])) / (pb - pa)  # centroids E[X | cell]
    t = np.r_[-np.inf, (c[1:] + c[:-1]) / 2, np.inf]
    return c, t
s45b_c4, _ = s45b_lloyd_max(16)
s45b_x = s45b_rng.normal(size=2_000_000)
def s45b_nearest(x, levels):
    idx = np.clip(np.searchsorted((levels[1:] + levels[:-1]) / 2, x), 0, len(levels) - 1); return levels[idx]
s45b_mse_lm = np.mean((s45b_x - s45b_nearest(s45b_x, s45b_c4)) ** 2)
s45b_best_uni = min(np.mean((s45b_x - s45b_nearest(s45b_x, np.linspace(-b, b, 16))) ** 2) for b in np.linspace(2, 3.5, 61))
print(f"N(0,1), 16 levels: Lloyd-Max MSE {s45b_mse_lm:.5f} (SQNR {10 * np.log10(1 / s45b_mse_lm):.2f} dB), best uniform {s45b_best_uni:.5f} "
      f"({10 * np.log10(1 / s45b_best_uni):.2f} dB)")
s45b_nf4 = np.r_[-stats.norm.ppf(np.linspace(0.9677083, 0.5, 8)[:-1]), 0.0, stats.norm.ppf(np.linspace(0.9677083, 0.5, 9)[:-1])]
s45b_nf4 = np.sort(s45b_nf4) / np.abs(s45b_nf4).max()                    # NF4 construction (bitsandbytes), in [-1, 1]
s45b_int4 = np.arange(-7, 8) / 7.0                                       # symmetric absmax INT4 (15 levels)
s45b_blocks = s45b_x[:2_000_000 // 64 * 64].reshape(-1, 64)
s45b_amax = np.abs(s45b_blocks).max(1, keepdims=True)
for s45b_name, s45b_lv in (("NF4", s45b_nf4), ("INT4 absmax", s45b_int4), ("Lloyd-Max levels / max", s45b_c4 / np.abs(s45b_c4).max())):
    q = s45b_nearest(s45b_blocks / s45b_amax, s45b_lv) * s45b_amax
    print(f"blocks of 64 with absmax scale, {s45b_name:22s}: MSE {np.mean((q - s45b_blocks) ** 2):.5f}")

# 2. Vector quantization at 2 bits per dimension: k-means codebooks in 1, 2 and 4 dimensions.
def s45b_kmeans(data, k, iters, rng):
    cent = data[rng.choice(len(data), k, replace=False)].copy()
    for _ in range(iters):
        d2 = (data ** 2).sum(1)[:, None] - 2 * data @ cent.T + (cent ** 2).sum(1)[None]
        lab = d2.argmin(1)
        for j in range(k):
            m = lab == j
            if m.any(): cent[j] = data[m].mean(0)
    d2 = (data ** 2).sum(1)[:, None] - 2 * data @ cent.T + (cent ** 2).sum(1)[None]
    return cent, d2.min(1).mean() / data.shape[1]
for s45b_dim in (1, 2, 4):
    train = s45b_rng.normal(size=(60_000, s45b_dim))
    cent, _ = s45b_kmeans(train, 4 ** s45b_dim, 40, s45b_rng)
    test = s45b_rng.normal(size=(60_000, s45b_dim))
    d2 = (test ** 2).sum(1)[:, None] - 2 * test @ cent.T + (cent ** 2).sum(1)[None]
    print(f"2 bits/dim, {s45b_dim}-D codebook of {4 ** s45b_dim:3d} vectors: MSE per dim {d2.min(1).mean() / s45b_dim:.4f}")
print(f"Lloyd-Max scalar 2-bit MSE {np.mean((s45b_x - s45b_nearest(s45b_x, s45b_lloyd_max(4)[0])) ** 2):.4f}; rate-distortion bound 2^(-2R) = {2 ** -4:.4f}")

# 3. GPTQ processed back to front is Babai's nearest-plane algorithm; its error bound.
s45b_d = 64
s45b_A = s45b_rng.normal(size=(s45b_d, s45b_d)) / np.sqrt(s45b_d)
s45b_X = (s45b_A @ s45b_rng.normal(size=(s45b_d, 4096))) * np.linspace(0.3, 3, s45b_d)[:, None]
s45b_H = s45b_X @ s45b_X.T / 4096
s45b_R = np.linalg.cholesky(s45b_H).T                                    # H = R^T R, R upper triangular
s45b_step = 0.05
def s45b_gptq_back(w, H, s):
    w = w.copy(); q = np.zeros_like(w); d = len(w)
    for i in range(d - 1, -1, -1):                                       # quantize the last coordinate first
        q[i] = s * np.round(w[i] / s)
        if i > 0:                                                        # OBS: re-optimize w[:i] given q[i:]
            Hs = H[:i, :i]; w[:i] += np.linalg.solve(Hs, H[:i, i:i + 1] @ np.array([w[i] - q[i]]))
    return q
def s45b_babai(target, B):
    """Nearest-plane: basis columns B (upper triangular), Gram-Schmidt lengths on the diagonal."""
    t = target.copy(); c = np.zeros(B.shape[1])
    for i in range(B.shape[1] - 1, -1, -1):
        c[i] = np.round(t[i] / B[i, i]); t -= c[i] * B[:, i]
    return c
s45b_same = 0; s45b_err_g = []; s45b_err_r = []; s45b_bound = s45b_step ** 2 / 4 * np.sum(np.diag(s45b_R) ** 2)
for _ in range(200):
    w = s45b_rng.normal(size=s45b_d) * 0.3
    qg = s45b_gptq_back(w, s45b_H, s45b_step)
    qb = s45b_step * s45b_babai(s45b_R @ w, s45b_R * s45b_step)
    s45b_same += np.allclose(qg, qb)
    e = w - qg; s45b_err_g.append(e @ s45b_H @ e)
    er = w - s45b_step * np.round(w / s45b_step); s45b_err_r.append(er @ s45b_H @ er)
assert s45b_same == 200 and max(s45b_err_g) <= s45b_bound
print(f"GPTQ (back to front) equals Babai on {s45b_same}/200 rows; H-weighted error: GPTQ {np.mean(s45b_err_g):.5f} "
      f"(predicted s^2/12 sum R_ii^2 = {s45b_step ** 2 / 12 * np.sum(np.diag(s45b_R) ** 2):.5f}, worst-case bound {s45b_bound:.5f}), "
      f"RTN {np.mean(s45b_err_r):.5f} (predicted s^2/12 tr H = {s45b_step ** 2 / 12 * np.trace(s45b_H):.5f})")

# 4. AWQ: scaling input channel j of W by s_j (and dividing x_j by s_j) before group quantization.
s45b_din, s45b_dout = 256, 128
s45b_mag = np.ones(s45b_din); s45b_mag[s45b_rng.choice(s45b_din, 4, replace=False)] = 20.0   # salient channels
s45b_Xa = s45b_rng.normal(size=(2048, s45b_din)) * s45b_mag
s45b_W = s45b_rng.normal(size=(s45b_dout, s45b_din)) / np.sqrt(s45b_din)
def s45b_qgroup(W, bits=3, g=128):
    Wg = W.reshape(W.shape[0], -1, g); sc = np.abs(Wg).max(2, keepdims=True) / (2 ** (bits - 1) - 1)
    return (np.clip(np.round(Wg / sc), -(2 ** (bits - 1)), 2 ** (bits - 1) - 1) * sc).reshape(W.shape)
s45b_ref = s45b_Xa @ s45b_W.T
s45b_abar = np.abs(s45b_Xa).mean(0)
for s45b_al in (0.0, 0.25, 0.5, 0.75, 1.0):
    sj = s45b_abar ** s45b_al; sj /= np.sqrt(sj.max() * sj.min())
    Wq = s45b_qgroup(s45b_W * sj[None, :]) / sj[None, :]
    print(f"AWQ alpha={s45b_al:.2f}: 3-bit group-128 relative output error {np.linalg.norm(s45b_Xa @ Wq.T - s45b_ref) / np.linalg.norm(s45b_ref):.4f}")

# 5. Incoherence: a random-sign Hadamard rotation spreads outliers; RMSNorm commutes with it, LayerNorm does not.
s45b_n = 4096
s45b_Hn = hadamard(s45b_n) / np.sqrt(s45b_n); s45b_D = s45b_rng.choice([-1.0, 1.0], s45b_n)
s45b_act = s45b_rng.standard_t(3, size=(256, s45b_n)); s45b_act[:, :6] *= 40.0              # heavy tails + outlier channels
s45b_rot = (s45b_act * s45b_D) @ s45b_Hn
def s45b_peak(Z): return np.mean(np.abs(Z).max(1) / np.sqrt((Z ** 2).mean(1)))
print(f"max/RMS per token: before {s45b_peak(s45b_act):.1f}, after rotation {s45b_peak(s45b_rot):.2f}; "
      f"concentration bound sqrt(2 ln(2n/0.01)) = {np.sqrt(2 * np.log(2 * s45b_n / 0.01)):.2f}")
def s45b_q4_token(Z):
    sc = np.abs(Z).max(1, keepdims=True) / 7; return np.clip(np.round(Z / sc), -8, 7) * sc
s45b_Wr = s45b_rng.normal(size=(s45b_n, 256)) / np.sqrt(s45b_n)
s45b_y = s45b_act @ s45b_Wr
s45b_y0 = s45b_q4_token(s45b_act) @ s45b_Wr
s45b_y1 = s45b_q4_token(s45b_rot) @ (s45b_Hn.T @ (s45b_D[:, None] * s45b_Wr))    # weights rotated by the inverse
print(f"4-bit per-token activations: relative output error {np.linalg.norm(s45b_y0 - s45b_y) / np.linalg.norm(s45b_y):.4f} unrotated, "
      f"{np.linalg.norm(s45b_y1 - s45b_y) / np.linalg.norm(s45b_y):.4f} rotated")
s45b_Q, _ = np.linalg.qr(s45b_rng.normal(size=(64, 64)))
s45b_v = s45b_rng.normal(size=(8, 64)) + 2.0
s45b_rms = lambda z: z / np.sqrt((z ** 2).mean(1, keepdims=True))
s45b_ln = lambda z: (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)
print(f"RMSNorm(xQ) - RMSNorm(x)Q: {np.abs(s45b_rms(s45b_v @ s45b_Q) - s45b_rms(s45b_v) @ s45b_Q).max():.1e}; "
      f"LayerNorm(xQ) - LayerNorm(x)Q: {np.abs(s45b_ln(s45b_v @ s45b_Q) - s45b_ln(s45b_v) @ s45b_Q).max():.2f}")

# 6. Microscaling FP4 formats against INT4 with group scales, on Gaussian and Student-t(3) data.
s45b_e2m1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6.0]); s45b_e2m1 = np.r_[-s45b_e2m1[::-1], s45b_e2m1[1:]]
def s45b_round_e4m3(v):
    v = np.asarray(v, float); out = np.zeros_like(v); nz = v > 0
    e = np.clip(np.floor(np.log2(v[nz])), -6, 8); m = np.round(v[nz] / 2.0 ** e * 8) / 8
    out[nz] = np.minimum(m * 2.0 ** e, 448.0); return out
def s45b_mxfp4(x):
    b = x.reshape(-1, 32); amax = np.abs(b).max(1, keepdims=True)
    X = 2.0 ** (np.floor(np.log2(amax)) - 2)                              # E8M0 scale, emax(E2M1) = 2
    return (s45b_nearest(np.clip(b / X, -6, 6), s45b_e2m1) * X).ravel()
def s45b_nvfp4(x):
    gs = np.abs(x).max() / (448 * 6)                                      # FP32 tensor scale
    b = x.reshape(-1, 16) / gs; sc = s45b_round_e4m3(np.abs(b).max(1, keepdims=True) / 6)
    return (s45b_nearest(np.clip(b / sc, -6, 6), s45b_e2m1) * sc * gs).ravel()
def s45b_int4g(x, g=128):
    b = x.reshape(-1, g); sc = (np.abs(b).max(1, keepdims=True) / 7).astype(np.float16).astype(float)
    return (np.clip(np.round(b / sc), -8, 7) * sc).ravel()
for s45b_dist, s45b_data in (("Gaussian", s45b_rng.normal(size=2 ** 20)), ("Student-t(3)", s45b_rng.standard_t(3, size=2 ** 20))):
    row = []
    for s45b_fmt, s45b_f, s45b_bits in (("INT4 g128 fp16 scale", s45b_int4g, 4 + 16 / 128), ("MXFP4", s45b_mxfp4, 4 + 8 / 32), ("NVFP4", s45b_nvfp4, 4 + 8 / 16)):
        e = s45b_f(s45b_data) - s45b_data
        row.append(f"{s45b_fmt} ({s45b_bits:.3f} b) SQNR {10 * np.log10(np.mean(s45b_data ** 2) / np.mean(e ** 2)):.2f} dB")
    print(f"{s45b_dist:12s}: " + "; ".join(row))
s45b_ratio = np.abs(s45b_rng.normal(size=(100000, 32))).max(1)
s45b_ratio = s45b_ratio / 2.0 ** (np.floor(np.log2(s45b_ratio)) - 2)
print(f"MXFP4: block max / scale lies in [4, 8); fraction of Gaussian blocks whose max exceeds 6 and is clipped: {np.mean(s45b_ratio > 6):.3f}")
```

**Measured results.** *Scalar quantizers.* For a standard normal distribution with 16 levels, Lloyd–Max reached a mean squared error of 0.00950 (20.22 dB) and the best uniform grid 0.01155 (19.37 dB). In blocks of 64, divided by their largest value, NF4 gave 0.00846, symmetric INT4 0.01161, and Lloyd–Max levels stretched to the block maximum 0.00791. So NF4 is much better than whole numbers on such data, but it is not the choice with the least squared error.

*Vector codes.* At 2 bits per number, lists found by k-means reached 0.1182 in one dimension (theory for Lloyd–Max: 0.1176), 0.1107 in two and 0.0983 in four. The limit is 0.0625. The way is long, which is why the best methods use eight dimensions or more.

*GPTQ.* On 200 rows with correlated inputs, GPTQ from back to front and Babai's algorithm returned the same grid points in all 200 cases. The mean error was 0.01269, where the formula predicts 0.01284, and never exceeded the bound 0.03852. Rounding to nearest gave 0.04343, prediction 0.04335.

*AWQ.* Four input channels were made twenty times larger than the rest. The relative output error at 3 bits was 0.2690 without stretching, 0.1736 at $\alpha=0.25$, 0.2138 at 0.5, 0.3012 at 0.75 and 0.3530 at 1. Moderate stretching helps and strong stretching hurts, as derived.

*Rotation.* For activations with heavy tails and six outlier channels in dimension 4,096, the mean ratio of maximum to RMS per token fell from 37.3 to 3.27 (bound 5.22), and the relative output error of 4-bit activations from 0.4859 to 0.1253. RMSNorm commuted with a random rotation to $1.8\times10^{-15}$. LayerNorm differed by 3.20.

*FP4 formats.*

| Format | Bits per number | Normal data | Data with outliers (Student, 3 degrees of freedom) |
|---|---:|---:|---:|
| INT4, FP16 scale per 128 | 4.125 | 18.62 dB | 12.95 dB |
| MXFP4 | 4.25 | 18.79 | 16.98 |
| NVFP4 | 4.5 | 20.44 | 20.81 |

With the power-of-two scale, 29.8% of the blocks of normal data had their largest value cut. The formats use different numbers of bits and the data are artificial. So the table shows where each error comes from and not which format a given model should use.

### Train a small language model to compress it

So far we rounded random matrices. Now the methods shall compete on a real, though tiny, language model. The program trains it from nothing, five times with different random numbers. On our machine, which other jobs used as well, this took between one and three minutes in total. The programs of the next sections continue with these five models, so they must be run in the same session.

The artificial language has sentences such as "person 17, lives in, city 5, stop" with two ordinary words in between. There are 400 persons, three relations and 24 possible values for each. The facts are drawn at random, so nothing helps but remembering them: 1,200 facts. Persons are mentioned with very different frequencies, like words in real texts. The first is mentioned 134 times as often as the last. This lets us ask later what compression does to *rare* knowledge.

The model is a usual Transformer with two blocks, 128 channels, attention with four heads, and 469,120 weights. 393,216 of them lie in the eight matrices that we will compress.

```python
# A small language model that must remember facts, trained from nothing.
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_default_dtype(torch.float32)
torch.set_num_threads(8)
PEOPLE, RELATIONS, VALUES = 400, 3, 24
WORDS = 40
VOCAB = PEOPLE + RELATIONS + RELATIONS * VALUES + WORDS + 1
STOP = VOCAB - 1

class World:
    """Facts such as (person 17, lives in, city 5), and ordinary phrases."""
    def __init__(self, seed):
        g = torch.Generator().manual_seed(seed)
        self.value = torch.randint(VALUES, (PEOPLE, RELATIONS), generator=g)
        # Person k is mentioned with a frequency proportional to 1 / (k + 3).
        self.often = 1.0 / (torch.arange(PEOPLE) + 3.0)
        # After each word three others are possible.
        self.next = torch.randint(WORDS, (WORDS, 3), generator=g)

    def facts(self, person, relation):
        first = PEOPLE + RELATIONS + relation * VALUES
        return first + self.value[person, relation]

    def batch(self, rows, g, sentences=12):
        """Each sentence: person, relation, value, two words, stop."""
        n = rows * sentences
        person = torch.multinomial(self.often, n, True, generator=g)
        relation = torch.randint(RELATIONS, (n,), generator=g)
        word = torch.randint(WORDS, (n,), generator=g)
        pick = torch.multinomial(torch.tensor([0.7, 0.2, 0.1]), n, True,
                                 generator=g)
        second = self.next[word, pick]
        base = PEOPLE + RELATIONS + RELATIONS * VALUES
        s = torch.stack([person, PEOPLE + relation, self.facts(person, relation),
                         base + word, base + second,
                         torch.full((n,), STOP)], 1)
        return s.reshape(rows, -1)

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, 4 * d, bias=False)
        self.down = nn.Linear(4 * d, d, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, t, 3, self.heads, -1).unbind(2)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                           v.transpose(1, 2), is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.gelu(self.up(self.n2(x))))

class SmallLM(nn.Module):
    def __init__(self, d=128, layers=2, heads=4, length=72):
        super().__init__()
        self.token = nn.Embedding(VOCAB, d)
        self.place = nn.Embedding(length, d)
        nn.init.normal_(self.token.weight, std=0.02)
        nn.init.normal_(self.place.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.RMSNorm(d)

    def forward(self, ids):
        x = self.token(ids) + self.place.weight[:ids.shape[1]]
        for block in self.blocks:
            x = block(x)
        return self.norm(x) @ self.token.weight.T

def train(seed, steps=600, lr=3e-3):
    torch.manual_seed(seed)
    world, g = World(seed), torch.Generator().manual_seed(1000 + seed)
    model = SmallLM()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    for _ in range(steps):
        ids = world.batch(48, g)
        logits = model(ids[:, :-1])
        loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
    return model.eval(), world

@torch.no_grad()
def recall(model, world):
    """Share of facts answered correctly: often, sometimes, rarely mentioned."""
    person = torch.arange(PEOPLE).repeat_interleave(RELATIONS)
    relation = torch.arange(RELATIONS).repeat(PEOPLE)
    answer = model(torch.stack([person, PEOPLE + relation], 1))[:, -1].argmax(-1)
    right = (answer == world.facts(person, relation)).float()
    return [right[person < 40].mean().item(),
            right[(person >= 40) & (person < 160)].mean().item(),
            right[person >= 160].mean().item()]

t = time.time()
trained = [train(seed) for seed in range(5)]
print(f"five models with {sum(p.numel() for p in trained[0][0].parameters()):,} "
      f"parameters each, {time.time() - t:.0f} seconds")
print("facts recalled:", [recall(m, w) for m, w in trained][0])
```

The models recall practically all facts: on average 99.5% of those about the 40 most frequent persons, 98.3% of the middle group and 97.3% of the rare one. One of the five models had not quite finished learning.

### The tools

Here are complete implementations of all methods, short enough to read. Compare `gptq` with the derivation: `miss` is the rounding error divided by $U_{ii}$, and the last line of the loop repairs the later columns. `second_moments` shows how calibration works in practice. A *hook*, a function that PyTorch calls with the inputs of a layer, adds up $x^\top x$ for all tokens.

```python
# Tools: every function takes W (outputs x inputs) and returns its replacement.
import copy
import torch
from scipy.linalg import hadamard

def scales(W, bits, group, search=True):
    """One FP16 scale per group; tries smaller ranges and keeps the best."""
    G = W.reshape(W.shape[0], -1, group)
    top = 2 ** (bits - 1) - 1
    full = G.abs().amax(-1, keepdim=True).clamp_min(1e-8) / max(top, 1)
    best, least = full, torch.full_like(full, float("inf"))
    for shrink in torch.linspace(1.0, 0.4, 25) if search else [1.0]:
        s = full * shrink
        miss = ((G / s).round().clamp(-top - 1, top) * s - G).square()
        miss = miss.sum(-1, keepdim=True)
        best = torch.where(miss < least, s, best)
        least = torch.minimum(miss, least)
    return best.half().float()

def nearest(W, bits, group, search=True):
    s = scales(W, bits, group, search)
    top = 2 ** (bits - 1) - 1
    G = W.reshape(W.shape[0], -1, group)
    return ((G / s).round().clamp(-top - 1, top) * s).reshape(W.shape)

def factor(H, damp=0.01):
    """Upper triangular U with inverse(H + damping) = U^T U."""
    H = H + damp * H.diag().mean() * torch.eye(len(H))
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(H.double()))
    return torch.linalg.cholesky(inverse, upper=True).float()

def gptq(W, H, bits, group, keep=None):
    """Column by column. keep: optional mask, removed weights become zero."""
    s = scales(W if keep is None else W * keep, bits, group)
    s = s.repeat_interleave(group, -1).reshape(W.shape)
    U, W, Q = factor(H), W.clone(), torch.zeros_like(W)
    top = 2 ** (bits - 1) - 1
    for j in range(W.shape[1]):
        q = (W[:, j] / s[:, j]).round().clamp(-top - 1, top) * s[:, j]
        Q[:, j] = q if keep is None else q * keep[:, j]
        miss = (W[:, j] - Q[:, j]) / U[j, j]
        W[:, j:] -= miss[:, None] * U[j, j:]
    return Q

def output_error(W, V, H):
    D = W - V
    return torch.sum((D @ H) * D).item()

def awq(W, H, bits, group):
    """Stretch input j by size_j ** alpha; choose alpha by the output error."""
    size = H.diag().sqrt().clamp_min(1e-8)
    tried = []
    for alpha in torch.linspace(0, 1, 11):
        s = size**alpha
        V = nearest(W * s, bits, group) / s
        tried.append((output_error(W, V, H), V))
    return min(tried, key=lambda t: t[0])[1]

def rotated(W, H, bits, group, g, method):
    """Quantize W R; the runtime must also rotate the inputs by R."""
    n = W.shape[1]
    sign = torch.randint(0, 2, (n,), generator=g) * 2.0 - 1
    R = sign[:, None] * torch.tensor(hadamard(n) / n**0.5).float()
    if method == "gptq":
        return gptq(W @ R, R.T @ H @ R, bits, group) @ R.T
    return nearest(W @ R, bits, group) @ R.T

def strongest(score, share):
    """True for the best share of every row."""
    k = round(share * score.shape[1])
    keep = torch.zeros_like(score, dtype=torch.bool)
    return keep.scatter_(1, score.topk(k, 1).indices, True)

def sparse_gpt(W, H, share):
    """The mask is chosen first, then the kept weights are refitted exactly."""
    U = factor(H)
    inverse = (U.T @ U).diag()
    keep = strongest(W.square() / inverse, share)
    Hd = (H + 0.01 * H.diag().mean() * torch.eye(len(H))).double()
    V = torch.zeros_like(W)
    for i in range(len(W)):
        k = keep[i].nonzero().flatten()
        right = Hd[k] @ W[i].double()
        V[i, k] = torch.linalg.solve(Hd[k][:, k], right).float()
    return V

def low_rank(W, H, rank, whiten=True):
    n = W.shape[1]
    A = H + 0.01 * H.diag().mean() * torch.eye(n) if whiten else torch.eye(n)
    L = torch.linalg.cholesky(A.double())
    U, S, Vt = torch.linalg.svd(W.double() @ L, full_matrices=False)
    left = U[:, :rank] * S[:rank]
    right = torch.linalg.solve_triangular(L, Vt[:rank], upper=False, left=False)
    return (left @ right).float()

def linear_layers(model):
    return {n: m for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear)}

@torch.no_grad()
def second_moments(model, batches):
    """X^T X of the inputs of every linear layer, summed over all tokens."""
    H, hooks = {}, []
    for name, layer in linear_layers(model).items():
        def hook(_, inputs, __, name=name):
            x = inputs[0].flatten(0, -2)
            H[name] = H.get(name, 0) + x.T @ x
        hooks.append(layer.register_forward_hook(hook))
    for ids in batches:
        model(ids)
    for h in hooks:
        h.remove()
    return H

@torch.no_grad()
def compress(model, replace):
    """replace(name, W) gives the new matrix of each linear layer."""
    small = copy.deepcopy(model)
    for name, layer in linear_layers(small).items():
        layer.weight.copy_(replace(name, layer.weight.clone()))
    return small
```

### Same bytes, different methods

Every method now gets the same number of bytes, 3.5 bits per weight. For quantization this means 3 bits and an FP16 scale for each 32 weights. A pruned matrix may keep 15.6% of its weights in FP16, plus one bit per position that says where they are. A low-rank matrix may have as many numbers in FP16 as fit. For comparison there are lines with 8.5, 4.5 and 2.5 bits. The KL column is the mean divergence between the predictions of the original and the compressed model. The last columns count correctly recalled facts.

```python
# Same bytes, different methods: five trained models, 3.5 bits per weight.
@torch.no_grad()
def compare(model, small, world, ids):
    """Loss, KL from the original, share of equal first choices, recall."""
    a = F.log_softmax(model(ids[:, :-1]), -1)
    b = F.log_softmax(small(ids[:, :-1]), -1)
    loss = -b.gather(-1, ids[:, 1:, None]).mean().item()
    kl = (a.exp() * (a - b)).sum(-1).mean().item()
    same = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
    return [loss, kl, same] + recall(small, world)

def methods(H, g):
    def rank(W, bits=16, budget=3.5):
        m, n = W.shape
        return int(budget * m * n / (bits * (m + n)))
    half = lambda W, h: strongest(W.abs() * h.diag().sqrt(), 0.5)
    # A pruned matrix stores one bit per position and FP16 for what it keeps.
    share = (3.5 - 1) / 16
    return {
        "8 bits, nearest (8.5)": lambda n, W: nearest(W, 8, 32),
        "4 bits, nearest (4.5)": lambda n, W: nearest(W, 4, 32),
        "4 bits, GPTQ (4.5)": lambda n, W: gptq(W, H[n], 4, 32),
        "3 bits, nearest, full range": lambda n, W: nearest(W, 3, 32, False),
        "3 bits, nearest, best range": lambda n, W: nearest(W, 3, 32),
        "3 bits, AWQ-like": lambda n, W: awq(W, H[n], 3, 32),
        "3 bits, rotated": lambda n, W: rotated(W, H[n], 3, 32, g, "nearest"),
        "3 bits, GPTQ": lambda n, W: gptq(W, H[n], 3, 32),
        "3 bits, rotated, GPTQ": lambda n, W: rotated(W, H[n], 3, 32, g, "gptq"),
        "half pruned, 4 bits, GPTQ":
            lambda n, W: gptq(W, H[n], 4, 32, half(W, H[n])),
        "pruned to 16%, magnitude": lambda n, W: W * strongest(W.abs(), share),
        "pruned to 16%, Wanda":
            lambda n, W: W * strongest(W.abs() * H[n].diag().sqrt(), share),
        "pruned to 16%, refitted": lambda n, W: sparse_gpt(W, H[n], share),
        "low rank, SVD": lambda n, W: low_rank(W, H[n], rank(W), False),
        "low rank, whitened": lambda n, W: low_rank(W, H[n], rank(W)),
        "2 bits, nearest (2.5)": lambda n, W: nearest(W, 2, 32),
        "2 bits, GPTQ (2.5)": lambda n, W: gptq(W, H[n], 2, 32),
    }

measured, results = [], {}
for seed, (model, world) in enumerate(trained):
    g = torch.Generator().manual_seed(50 + seed)
    H = second_moments(model, [world.batch(64, g) for _ in range(4)])
    test = world.batch(200, g)
    measured.append((H, test))
    row = compare(model, model, world, test)
    results.setdefault("original (32)", []).append(row)
    for name, replace in methods(H, g).items():
        row = compare(model, compress(model, replace), world, test)
        results.setdefault(name, []).append(row)

print(f"{'':28s}  loss   added loss      KL   same   recall often/some/rare")
base = torch.tensor(results["original (32)"])
for name, rows in results.items():
    r = torch.tensor(rows)
    m, extra = r.mean(0), r[:, 0] - base[:, 0]
    print(f"{name:28s}{m[0]:6.3f} {extra.mean():7.4f} ± "
          f"{extra.std() / 5**0.5:6.4f} {m[1]:7.4f} {100 * m[2]:5.1f}%   "
          + " ".join(f"{100 * v:5.1f}" for v in m[3:]))
```

| Method (bits per weight, all included) | Added loss | KL from the original | Facts recalled: frequent | middle | rare |
|---|---:|---:|---:|---:|---:|
| original | 0 | 0 | 99.5% | 98.3% | 97.3% |
| 8 bits, nearest (8.5) | 0.0000 | 0.0000 | 99.5 | 98.3 | 97.3 |
| 4 bits, nearest (4.5) | 0.0011 ± 0.0005 | 0.0006 | 99.5 | 98.2 | 97.2 |
| 4 bits, GPTQ (4.5) | 0.0003 ± 0.0001 | 0.0001 | 99.5 | 98.2 | 97.3 |
| **3.5 bits:** 3 bits, nearest, full range | 0.0056 ± 0.0027 | 0.0040 | 99.0 | 96.7 | 95.6 |
| 3 bits, nearest, best range | 0.0057 ± 0.0036 | 0.0042 | 99.3 | 96.6 | 95.5 |
| 3 bits, AWQ-like | 0.0048 ± 0.0028 | 0.0035 | 99.3 | 97.3 | 95.8 |
| 3 bits, rotated | 0.0038 ± 0.0014 | 0.0025 | 99.3 | 97.4 | 95.9 |
| 3 bits, GPTQ | 0.0012 ± 0.0006 | 0.0008 | 99.3 | 98.3 | 96.8 |
| 3 bits, rotated, GPTQ | 0.0013 ± 0.0006 | 0.0008 | 99.3 | 97.7 | 96.1 |
| half pruned, rest 4 bits, GPTQ | 0.0099 ± 0.0035 | 0.0075 | 97.3 | 95.3 | 92.8 |
| 16% kept, magnitude | 1.069 ± 0.132 | 1.048 | 39.5 | 23.7 | 19.8 |
| 16% kept, Wanda | 1.185 ± 0.153 | 1.162 | 22.2 | 13.1 | 11.6 |
| 16% kept, refitted | 0.330 ± 0.022 | 0.318 | 41.8 | 31.4 | 23.5 |
| low rank, SVD | 0.887 ± 0.185 | 0.872 | 22.3 | 14.4 | 12.1 |
| low rank, whitened | 0.381 ± 0.029 | 0.371 | 38.7 | 24.4 | 19.9 |
| 2 bits, nearest (2.5) | 0.0502 ± 0.0134 | 0.0416 | 95.7 | 87.6 | 81.8 |
| 2 bits, GPTQ (2.5) | 0.0165 ± 0.0059 | 0.0120 | 98.7 | 95.8 | 92.4 |

(Means over five models, ± one standard error. The large errors of the 3-bit rows come from the one model that had not finished learning; it suffers most. The training is sensitive to the order of additions, which depends on the number of threads: another run of the same program changed the third digit of the losses and up to 7 points of the recall of the pruned models, and none of the conclusions. The pruning and low-rank methods are explained in later parts; the table is repeated there in words.)

![Divergence from the original model at 3.5 bits per weight, on a logarithmic scale, for the methods of the table.](../diagrams/compression-methods-same-bytes.svg)

What can we learn?

*At equal bytes, rounding wins by far.* Three bits for all weights cost almost nothing. Keeping a sixth of the weights exactly destroys the model. In this model nearly all weights are used, so it is better to know all of them roughly than a few exactly. The picture for pruning is less bad if the training may continue afterwards; we come to this.

*Error compensation is worth almost one bit.* GPTQ with 3 bits is nearly as good as rounding to nearest with 4. For pruning and low rank, looking at the inputs also reduces the damage, by a factor of two to three and a half.

*Two famous ideas did not help here.* The AWQ-like stretching is about equal to plain rounding. The rotation helps rounding to nearest a little, and combined with GPTQ it does not help. Wanda is not better than simple magnitude. None of this contradicts the papers, whose models have hundreds or thousands of times more weights per matrix and strong outlier channels. Our small model has none. *A method against outliers needs outliers.* The next section adds some.

*The damage is not spread evenly.* With 2 bits and nearest rounding, 4 points of the frequent facts are lost and 15 of the rare ones. The loss rose by only 3%.

One more number of the program is instructive: the share of positions at which both models have the same first choice. For 4 bits and nearest rounding it is only 93%, although the predictions are almost identical. Most disagreements must come from positions where the next token is a matter of chance, such as the first word of a phrase, and tiny changes decide which of many equal candidates comes first. So agreement of the first choice, counted over all positions, exaggerates. It should be counted where the original is reasonably sure.

### The same models with outliers

Large models have channels with large activations. We can give them to our models without changing what they calculate: three channels of each normalization are multiplied by 40, and the matrix behind it divides these channels by 40. Every output stays the same. Only the *numbers inside* now look like those of a large model. We quantize the weights with 3 bits as before and, separately, the inputs of each matrix with one scale per token.

```python
# The same models with a large channel, as large language models have it. The
# function does not change: the normalization makes three channels 40 times
# larger, and the next matrix divides them by 40 again.
@torch.no_grad()
def with_outliers(model, factor=40.0, channels=(5, 40, 77)):
    big = copy.deepcopy(model)
    for block in big.blocks:
        for norm, layer in ((block.n1, block.qkv), (block.n2, block.up)):
            for c in channels:
                norm.weight[c] *= factor
                layer.weight[:, c] /= factor
    return big

def round_inputs(model, bits, R=None):
    """Round the inputs of every matrix, one scale per token, maybe rotated."""
    top, hooks = 2 ** (bits - 1) - 1, []
    def hook(layer, inputs):
        x = inputs[0]
        if R is not None and x.shape[-1] == len(R):
            x = x @ R
        s = x.abs().amax(-1, keepdim=True).clamp_min(1e-8) / top
        x = (x / s).round() * s
        if R is not None and x.shape[-1] == len(R):
            x = x @ R.T
        return (x,)
    for layer in linear_layers(model).values():
        hooks.append(layer.register_forward_pre_hook(hook))
    return hooks

table = {}
for (model, world), (_, test) in zip(trained, measured):
    g = torch.Generator().manual_seed(9)
    sign = torch.randint(0, 2, (128,), generator=g) * 2.0 - 1
    R = sign[:, None] * torch.tensor(hadamard(128) / 128**0.5).float()
    for kind, m in (("ordinary", model), ("with outliers", with_outliers(model))):
        H = second_moments(m, [world.batch(64, g) for _ in range(4)])
        tests = {
            "original": lambda n, W: W,
            "weights 3 bits, nearest": lambda n, W: nearest(W, 3, 32),
            "weights 3 bits, AWQ-like": lambda n, W: awq(W, H[n], 3, 32),
            "weights 3 bits, rotated": lambda n, W: rotated(W, H[n], 3, 32, g, ""),
            "weights 3 bits, GPTQ": lambda n, W: gptq(W, H[n], 3, 32),
            "... rotated, GPTQ": lambda n, W: rotated(W, H[n], 3, 32, g, "gptq"),
        }
        for name, replace in tests.items():
            row = compare(model, compress(m, replace), world, test)
            table.setdefault(name, {}).setdefault(kind, []).append(row)
        for bits in (8, 4):
            for label, turn in (("", None), (", rotated", R)):
                copy_of = copy.deepcopy(m)
                round_inputs(copy_of, bits, turn)
                row = compare(model, copy_of, world, test)
                name = f"inputs {bits} bits{label}"
                table.setdefault(name, {}).setdefault(kind, []).append(row)

print(f"{'KL from the original model':28s} ordinary   with outliers   recall, rare")
for name, kinds in table.items():
    a = torch.tensor(kinds["ordinary"]).mean(0)
    b = torch.tensor(kinds["with outliers"]).mean(0)
    print(f"{name:28s} {a[1]:8.4f}   {b[1]:13.4f}   "
          f"{100 * a[-1]:5.1f} -> {100 * b[-1]:5.1f}")
```

| KL from the original | Ordinary | With outlier channels | Rare facts, with outliers |
|---|---:|---:|---:|
| weights 3 bits, nearest | 0.0042 | 0.0117 | 92.4% |
| weights 3 bits, AWQ-like | 0.0040 | 0.0030 | 96.6 |
| weights 3 bits, rotated | 0.0028 | 0.3976 | 35.3 |
| weights 3 bits, GPTQ | 0.0007 | 0.0016 | 96.0 |
| weights 3 bits, rotated, GPTQ | 0.0007 | 0.0028 | 96.3 |
| inputs 8 bits | 0.0000 | 0.0023 | 95.4 |
| inputs 8 bits, rotated | 0.0000 | 0.0001 | 97.4 |
| inputs 4 bits | 0.0105 | 4.9882 | 1.8 |
| inputs 4 bits, rotated | 0.0107 | 0.0889 | 71.6 |

Now AWQ earns its reputation. Plain rounding gets almost three times worse, since the weights of the large channels are now tiny and are rounded to zero. The stretching undoes this completely.

For the *activations* the rotation is decisive. With 4 bits and outliers the model is destroyed. With the rotation most of it survives, although 0.09 is still eight times worse than without outliers: the outlier has been spread, but its energy is still there and enlarges the step for everybody.

And there is a surprise. Rotating the *weights* and rounding them to nearest makes the result thirty times worse than plain rounding. Why? The propagation formula says it. After the rotation all weight errors are about equal in size and independent, so the output error is $\sigma_e^2\Vert x\Vert^2$. The length of $x$ is now dominated by three huge channels. Without the rotation, the weights of these channels are tiny, and an error in them cannot be larger than they are. So a rotation makes the errors *even*, and even errors are bad if the inputs are not even. GPTQ, which knows the inputs, repairs most of it. The rule: *rotate for the sake of activations, and when you rotate weights, round them with a method that sees the inputs.*

### Mixed precision by sensitivity

Must all matrices have the same number of bits? Some are more sensitive than others. To find out, round only one matrix at a time and measure the KL divergence from the original.

**The rule for a budget.** Suppose that the damage adds up over the layers, and that the damage of layer $l$ with $n_l$ weights falls with its bits $b_l$ like $D_l=n_lc_l4^{-b_l}$. (A quarter for each bit is the $s^2/12$ rule. The number $c_l$ is the sensitivity per weight.) We minimize the sum of all $D_l$ for a fixed total $\sum_ln_lb_l$. With a Lagrange multiplier $\mu$, the derivative with respect to $b_l$ gives $-n_lc_l4^{-b_l}\ln4+\mu n_l=0$. So $c_l4^{-b_l}$ must be the same for all layers: *at the optimum every weight causes the same damage*. Solving for the bits, with the average $\bar b$ and the weighted geometric mean $\bar c$ of the sensitivities,

```math
b_l=\bar b+\tfrac12\log_2\frac{c_l}{\bar c}.
```

A layer that is 16 times more sensitive than the average deserves two more bits. Since bits are whole numbers and the formula is only a model, one uses measured damages and a greedy search in practice: start with the fewest bits everywhere, and spend each further bit where it removes most damage per byte.

```python
# Which matrices are sensitive? Three bits for one at a time, then a budget.
def one_layer(model, world, test, H, name, bits):
    small = compress(model, lambda n, W: gptq(W, H[n], bits, 32)
                     if n == name else W)
    return compare(model, small, world, test)[1]

names = list(linear_layers(trained[0][0]))
damage = torch.zeros(5, len(names), 3)
sums = []
for k, ((model, world), (H, test)) in enumerate(zip(trained, measured)):
    for i, name in enumerate(names):
        for j, bits in enumerate((2, 3, 4)):
            damage[k, i, j] = one_layer(model, world, test, H, name, bits)
    small = compress(model, lambda n, W: gptq(W, H[n], 2, 32))
    sums.append((damage[k, :, 0].sum().item(),
                 compare(model, small, world, test)[1]))
size = torch.tensor([linear_layers(trained[0][0])[n].weight.numel()
                     for n in names])
print("KL when only this matrix has      2 bits    3 bits    4 bits   weights")
for i, name in enumerate(names):
    print(f"   {name:28s}" + " ".join(f"{v:9.5f}" for v in damage[:, i].mean(0))
          + f"  {size[i]:8d}")
print("all with 2 bits: sum of the single damages, measured together")
print("  ", [f"{a:.4f} {b:.4f}" for a, b in sums])

def allocate(damage, budget):
    """Greedy: spend the next bit where it removes most damage per weight."""
    bits = torch.full((len(names),), 2)
    while True:
        best, where = 0.0, None
        for i in range(len(names)):
            if bits[i] < 4:
                j = int(bits[i]) - 2
                gain = (damage[i, j] - damage[i, j + 1]) / size[i]
                fits = (bits * size).sum() + size[i] <= budget * size.sum()
                if fits and gain > best:
                    best, where = gain, i
        if where is None:
            return bits
        bits[where] += 1

for k, ((model, world), (H, test)) in enumerate(zip(trained, measured)):
    plan = allocate(damage[k], 3.0)
    of = dict(zip(names, plan.tolist()))
    mixed = compress(model, lambda n, W: gptq(W, H[n], of[n], 32))
    same = compress(model, lambda n, W: gptq(W, H[n], 3, 32))
    fresh = world.batch(200, torch.Generator().manual_seed(500 + k))
    print(f"model {k}: bits {plan.tolist()}, average "
          f"{(plan * size).sum() / size.sum():.2f}; KL mixed "
          f"{compare(model, mixed, world, fresh)[1]:.5f}, all 3 bits "
          f"{compare(model, same, world, fresh)[1]:.5f}")
```

| Matrix | 2 bits | 3 bits | 4 bits |
|---|---:|---:|---:|
| block 1: queries, keys, values | 0.00756 | 0.00044 | 0.00007 |
| block 1: attention output | 0.00141 | 0.00015 | 0.00005 |
| block 1: MLP, first matrix | 0.00065 | 0.00003 | 0.00001 |
| block 1: MLP, second matrix | 0.00132 | 0.00004 | 0.00000 |
| block 2: queries, keys, values | 0.00007 | 0.00000 | 0.00000 |
| block 2: attention output | 0.00002 | 0.00000 | 0.00000 |
| block 2: MLP, first matrix | 0.00035 | 0.00003 | 0.00000 |
| block 2: MLP, second matrix | 0.00058 | 0.00003 | 0.00000 |

(KL if only this matrix is rounded, with GPTQ. The program counts the blocks from 0.)

The sensitivities differ by a factor of several hundred. The attention of the second block hardly matters, that of the first block matters most. With an average of 3 bits, all five models got the same plan: 4 bits for the attention of the first block, 2 bits for that of the second, 3 bits for all MLP matrices. Measured on fresh data, the mixed models have about half the divergence of the models with 3 bits everywhere, at the same size.

The program also tests the assumption that damages add up. In four of the five models all matrices together cause 1.4 to 2.3 times the sum of the single damages; in one it is only two thirds of the sum. So the assumption is wrong in detail, and the plan built on it was still useful. The final check must be made with all matrices rounded.

For large models this is done with the diagonal or trace of a Hessian instead of a measurement for each layer ([HAWQ-V2](https://arxiv.org/abs/1911.03852), 2019, was an early version for image networks), and the tools can do it automatically: `llama-quantize` accepts a target size and chooses a type for each matrix.

### Practice

**1.** The inputs of a layer have $XX^\top$ with diagonal (4, 4) and 0 beside it. What does GPTQ do differently from rounding to nearest?

*Solution.* Nothing. The inverse is diagonal, so no weight can repair another.

**2.** In our layer on paper, round the *third* weight first (scale 0.5). By how much do the others change?

*Solution.* 0.2 goes to 0, so $e=-0.2$. The column of the inverse for the third weight is (4, −170, 107)/22. The changes are −0.2 · 4/107 = −0.007 and −0.2 · (−170)/107 = +0.318. The new values are 1.093 and −0.082. These are also the values of the repair after pruning, because rounding to 0 and pruning are the same here.

**3.** A layer has one input channel that is 50 times larger than the others. Weights and activations shall be stored with 8 bits, the weights with a scale per output. Name three possible measures.

*Solution.* SmoothQuant scaling; a rotation of the inputs with the opposite rotation in the weights; calculating this one channel separately in FP16. If the activations may stay in 16 bits, there is no problem for the weights at 8 bits.

## Training with rounding, and very few bits

### Quantization-aware training

If the model must live with rounded weights, why not train it with them? In **quantization-aware training** (QAT) the forward pass rounds and immediately decodes again. This is called **fake quantization**: the numbers are still 16- or 32-bit numbers, but they take only the values of the grid. The network sees the rounding error during training and learns weights that tolerate it.

The difficulty is the backward pass. The rounding function is a staircase. On each step it is flat, so its derivative is zero, and at the edges it jumps. A gradient of zero teaches nothing.

The **straight-through estimator** (STE) simply pretends. In the backward pass it treats the rounding as if it were the function $\hat x=x$, with the derivative 1, as long as $x$ lies inside the clipping range, and 0 outside. The name comes from [Bengio et al.](https://arxiv.org/abs/1308.3432) (2013). Chapter 2 introduces it in general.

Two versions of each weight exist during the training. The **hidden** or latent weight is a normal number. The gradient changes it in small steps. The **used** weight is the hidden one after rounding. It changes only when the hidden weight crosses the middle between two grid points.

```python
# Training through a rounding: the straight-through estimator on one weight.
import torch

def fake_quantize(w, scale, low_code, high_code):
    codes = (w / scale).round().clamp(low_code, high_code)
    hard = codes * scale
    # Outside the range the gradient shall be zero, so clip before the trick.
    soft = w.clamp(low_code * scale, high_code * scale)
    # Forward: hard. Backward: only soft has a gradient.
    return soft + (hard - soft).detach()

# Inputs 1 and 2, wished outputs 0.8 and 1.6: the best real weight is 0.8.
x = torch.tensor([1.0, 2.0])
y = 0.8 * x
w = torch.tensor(0.2, requires_grad=True)
scale, rate = 0.5, 0.08
print("step  hidden weight  used weight   loss   gradient")
for step in range(9):
    used = fake_quantize(w, scale, -2, 2)
    loss = ((used * x - y) ** 2).mean()
    loss.backward()
    print(f"{step:4d} {w.item():12.3f} {used.item():12.1f} {loss.item():9.3f}"
          f" {w.grad.item():9.2f}")
    with torch.no_grad():
        w -= rate * w.grad
        w.grad = None
```

| Step | Hidden weight | Used weight | Loss | Gradient |
|---:|---:|---:|---:|---:|
| 0 | 0.20 | 0 | 1.600 | −4.0 |
| 1 | 0.52 | 0.5 | 0.225 | −1.5 |
| 2 | 0.64 | 0.5 | 0.225 | −1.5 |
| 3 | 0.76 | 1.0 | 0.100 | +1.0 |
| 4 | 0.68 | 0.5 | 0.225 | −1.5 |
| 5 | 0.80 | 1.0 | 0.100 | +1.0 |
| 6 | 0.72 | 0.5 | 0.225 | −1.5 |

The best real weight is 0.8, and the grid has the step 0.5. Let us calculate the first step. The used weight is 0, so the outputs are 0 instead of 0.8 and 1.6. The loss is (0.64 + 2.56)/2 = 1.6. The gradient with respect to the *used* weight is the mean of $2(\hat wx-y)x$: (−1.6 − 6.4)/2 = −4. The estimator gives this number to the hidden weight: 0.2 + 0.08 · 4 = 0.52.

In the first steps the method does what we want. The hidden weight collects small changes until the used weight moves. But then the used weight jumps between 0.5 and 1.0 for ever. At 0.5 the gradient pushes up, at 1.0 it pushes down. The loss jumps between 0.225 and 0.1, and where the training ends is a matter of chance.

*How to write it in an interview.* The line `soft + (hard - soft).detach()` is the whole trick. In the forward pass `soft` cancels and `hard` remains. In the backward pass the part in `detach` is a constant, and only `soft` has a derivative. A frequent mistake is to forget the clipping, so that a hidden weight can run far outside the range without any effect on the output.

### The straight-through estimator is a biased gradient

Is there a loss function of which the STE is the true gradient? Not in general. Fake quantization computes $\hat x=s\lfloor x/s\rceil$, where $\lfloor\cdot\rceil$ rounds to the nearest whole number. Its true derivative is zero almost everywhere, so the STE is certainly not the gradient of the real loss. One could also smooth the loss: average $L(\hat x)$ over small random shifts of $x$. This average has a useful derivative. For a shift that is uniform over one grid step, the derivative is the difference quotient $[L((k+1)s)-L(ks)]/s$ between the two neighbours. The STE uses the slope $L'$ at *one* of them instead. For a loss with little curvature the two are similar. In the table above the difference quotient between 0.5 and 1.0 is (0.1 − 0.225)/0.5 = −0.25 for all hidden weights in between: it says "go up a little". The STE says −1.5 or +1.0, depending on the side.

It works in practice because the hidden weight adds up many small steps, and over many steps the direction is usually right. The known failure is the jumping that we saw. It is called **oscillation**. It disturbs the statistics of batch normalization, and the final weights depend on the moment at which the training stops. Remedies are a learning rate that falls to zero, freezing weights that jump too often, or pulling the hidden weights slowly toward the grid.

### Learning the scale

The scale can be trained, too. This is the idea of **LSQ**, learned step size quantization ([Esser et al.](https://arxiv.org/abs/1902.08153), 2019). Write $v=x/s$ and use the STE for the rounding. Inside the range the output is $\hat x=s\cdot\mathrm{round}(v)$. The product rule gives

```math
\frac{\partial\hat x}{\partial s}=\mathrm{round}(v)+s\cdot1\cdot\frac{\partial v}{\partial s}=\mathrm{round}(v)-v,
```

because $\partial v/\partial s=-x/s^2=-v/s$. Outside the range the output is $s$ times the last code, so the derivative is that code. Read the result: a weight that lies on a grid point does not care about the scale. A clipped weight, with $v$ above the last code $Q$, contributes $+Q$: if the output should be larger, the scale grows. The scale receives the sum over thousands of weights, so its gradient is much larger than that of a single weight. The authors divide it by $\sqrt{nQ}$ for $n$ weights.

### Very low bits

With 4 bits there are 16 codes, and rounding afterwards usually works. With 2 bits there are four, and below that almost nothing remains of the original weights. Three formats are studied.

*Binary weights* (1 bit) take the values $\pm c$. The best $c$ for given weights is their mean absolute value, as we calculated. *Ternary weights* take −1, 0 and 1 times $c$. Three possibilities carry $\log_23=1.58$ bits of information, hence the name "1.58-bit model". In storage one can pack five of them into a byte, because $3^5=243$ is less than 256. This gives 1.6 bits per weight. The format TQ1_0 of llama.cpp does this and needs 1.69 bits with the scale. *Two bits* are easier for a computer, whose words are powers of two, and offer one more level.

What is gained in arithmetic? With weights −1, 0 and 1 no multiplication is needed: add, subtract or skip. On processors without fast matrix units this can be a real advantage.

**BitNet b1.58** ([Ma et al.](https://arxiv.org/abs/2402.17764), 2024) trains ternary models *from the beginning* with the STE. The rule is short: divide the matrix by its mean absolute value, round to −1, 0 or 1. The activations have 8 bits. The authors report that such models match 16-bit models of the same size, and later published a [model](https://arxiv.org/abs/2504.12285) with 2 billion weights trained on 4 trillion tokens. Two points help to judge this. The comparison is at the same number of weights and at the sizes that were tried. And during the training the hidden weights are full numbers, so the training is not cheaper.

Is it better to have many bad weights or few good ones? [ParetoQ](https://arxiv.org/abs/2502.02631) (2025) compared 1 to 4 bits with one method of training. At equal size of the file, models with 2 bits, 3 bits and three values were about equal and better than those with 4 bits and 1 bit. The authors also see a transition: at 3 bits and more, the fine-tuned weights stay close to the original ones, and at 2 bits and less the network finds new ones. So for very few bits, "compressing" a model means training it again.

### An experiment from 4 bits to 1 bit

The program compares three ways for a small network on handwritten digits: round after training; continue the training with the rounding, for as many steps as before; train with the rounding from the start. It contains LSQ as its own backward rule. There are 12 random divisions of the data.

```python
# From 4 bits to 1 bit: round after training, or train with the rounding.
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits

torch.set_default_dtype(torch.float32)
torch.set_num_threads(4)
digits = load_digits()
images = torch.tensor(digits.data / 16.0 - 0.3, dtype=torch.float32)
labels = torch.tensor(digits.target)
RUNS = 12
order = torch.stack([torch.randperm(1797, generator=torch.Generator().manual_seed(s))
                     for s in range(RUNS)])
train_rows, test_rows = order[:, :1200], order[:, 1200:]

class Round(torch.autograd.Function):
    """Learned step size: round(w / s) * s with a gradient for w and for s."""
    @staticmethod
    def forward(ctx, w, s, low, high):
        v = w / s
        q = v.round().clamp(low, high)
        ctx.save_for_backward(v, q)
        ctx.ends = low, high
        return q * s

    @staticmethod
    def backward(ctx, up):
        v, q = ctx.saved_tensors
        inside = (v >= ctx.ends[0]) & (v <= ctx.ends[1])
        # Inside: d/dw = 1 and d/ds = q - v. At the ends: 0 and the end code.
        step = torch.where(inside, q - v, q)
        size = (up[0].numel() * max(ctx.ends[1], 1)) ** -0.5
        return up * inside, (up * step).sum((1, 2), True) * size, None, None

def rounded(w, s, kind):
    if kind == "1 bit":
        level = w.abs().mean((1, 2), True)
        hard = torch.where(w >= 0, level, -level)
        return w + (hard - w).detach()
    if kind == "ternary":
        level = w.abs().mean((1, 2), True)
        hard = (w / level).round().clamp(-1, 1) * level
        return w + (hard - w).detach()
    bits = int(kind[0])
    return Round.apply(w, s, -(2 ** (bits - 1)), 2 ** (bits - 1) - 1)

def first_scale(w, kind):
    """Least squared error over a grid of scales, one per matrix and run."""
    if not kind or kind in ("1 bit", "ternary"):
        return torch.ones(RUNS, 1, 1)
    top = 2 ** (int(kind[0]) - 1) - 1
    full = w.abs().amax((1, 2), True) / max(top, 1)
    tried = torch.linspace(0.05, 1, 60)
    miss = torch.stack([((w / (full * t)).round().clamp(-top - 1, top) * full * t
                         - w).square().sum((1, 2)) for t in tried])
    return full * tried[miss.argmin(0)][:, None, None]

def output(net, x, kind, s):
    W1, b1, W2, b2 = net
    if kind:
        W1, W2 = rounded(W1, s[0], kind), rounded(W2, s[1], kind)
    return F.relu(x @ W1 + b1) @ W2 + b2

def learn(kind=None, start=None, steps=600, lr=3e-3):
    g = torch.Generator().manual_seed(1)
    if start is None:
        start = [torch.randn(RUNS, 64, 48, generator=g) / 8, torch.zeros(RUNS, 1, 48),
                 torch.randn(RUNS, 48, 10, generator=g) / 7, torch.zeros(RUNS, 1, 10)]
    net = [p.clone().requires_grad_() for p in start]
    s = [first_scale(net[i].detach(), kind).requires_grad_() for i in (0, 2)]
    opt = torch.optim.Adam([{"params": net}, {"params": s, "lr": lr / 10}], lr=lr)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        pick = train_rows.gather(1, torch.randint(1200, (RUNS, 64), generator=g))
        z = output(net, images[pick], kind, s)
        loss = RUNS * F.cross_entropy(z.flatten(0, 1), labels[pick].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
    return [p.detach() for p in net], [v.detach() for v in s]

@torch.no_grad()
def wrong(net, kind=None, s=None):
    z = output(net, images[test_rows], kind, s)
    return 100 * (z.argmax(-1) != labels[test_rows]).float().mean(1)

full, _ = learn()
base = wrong(full)
longer = wrong(learn(None, full)[0])
print(f"full precision: {base.mean():.2f}% wrong, trained twice as long: "
      f"{(longer - base).mean():+.2f} ± {(longer - base).std() / RUNS**0.5:.2f}")
print("weights   rounded afterwards   trained further with rounding   from the start")
for kind in ("4 bits", "3 bits", "2 bits", "ternary", "1 bit"):
    s = [first_scale(full[i], kind) for i in (0, 2)]
    after = learn(kind, full)
    scratch = learn(kind)
    results = [wrong(full, kind, s), wrong(after[0], kind, after[1]),
               wrong(scratch[0], kind, scratch[1])]
    print(f"{kind:8s}" + "".join(f"{(r - base).mean():+12.2f} ± "
          f"{(r - base).std() / RUNS**0.5:.2f}    " for r in results))
```

| Weights | Rounded afterwards | Trained further with rounding | Rounding from the start |
|---|---:|---:|---:|
| 4 bits | +0.31 ± 0.11 | −0.81 ± 0.12 | +0.14 ± 0.07 |
| 3 bits | +0.89 ± 0.22 | −0.67 ± 0.10 | +0.10 ± 0.09 |
| 2 bits | +3.32 ± 0.60 | −0.53 ± 0.09 | +1.02 ± 0.17 |
| three values | +8.92 ± 0.99 | +0.15 ± 0.11 | +1.34 ± 0.16 |
| 1 bit | +19.97 ± 3.05 | +0.47 ± 0.19 | +1.69 ± 0.22 |

(Change of the test errors in percentage points against full precision, which has 3.13% errors.)

At first sight the second column says that rounding *improves* the network. This would be a wrong conclusion, and the program prints the control that shows it: the network in full precision, trained further for the same number of steps, also gets better, by 0.78 ± 0.11 points. So the 4-bit network is as good as an equally trained full network, and not better. Whoever compares a QAT model with the original must give the original the same additional training.

The table shows the usual pattern clearly. The fewer the bits, the more is lost by rounding afterwards, and the more is recovered by training. Starting from a trained network is better than training with rounding from the start, at this number of steps.

### Which one, and when?

Post-training quantization needs a few hundred texts and minutes to hours. For 8 bits, and usually for 4-bit weights, it is enough. QAT needs the training pipeline, data, and a small fraction of the original training. It is worth it for very few bits, for quantized activations in 4 bits, for small models, and when the model will be copied to millions of devices.

For language models the best target of this training is usually the original model itself. The rounded model learns to reproduce the probabilities of the unrounded one: distillation with teacher and student of the same architecture. This is called **quantization-aware distillation** (QAD). It needs no labels. [LLM-QAT](https://arxiv.org/abs/2305.17888) (2023) even let the model write its own training texts. In 2026 it became a common last step. [QATFactory](https://arxiv.org/abs/2609.39223) (preprint, September 2026) reports for a model with 9 billion weights an average accuracy of 68.9% in NVFP4 after QAD against 65.4% for the best method without training, and 66.0% against 56.4% in MXFP4.

In torchao one describes the wanted format once and uses the same description twice: `quantize_(model, QATConfig(base_config, step="prepare"))` inserts the fake quantization, then follows the usual training loop, and `quantize_(model, QATConfig(base_config, step="convert"))` replaces it by real quantization ([documentation of December 2026](https://docs.pytorch.org/ao/main/workflows/qat.html)). The older modules under `torch.ao.quantization` are being retired; the PyTorch documentation points to torchao.

### QLoRA

A quantized model can also serve as the frozen base of a fine-tuning. **QLoRA** ([Dettmers et al.](https://arxiv.org/abs/2305.14314), 2023) stores the base in 4 bits and trains small additional matrices, LoRA adapters (Chapter 58), in 16 bits. The gradient flows *through* the frozen weights, which are decoded for each layer just before use, into the adapters. Nothing is rounded during the backward pass, so no STE is needed.

Three ingredients make it work. The format **NF4**, which we know. **Double quantization**, which stores the scales of the blocks in 8 bits and saves about 0.37 bits per weight. And **paged optimizers**, which move the states of the optimizer to the memory of the host when the GPU is full. A model with 65 billion weights can then be fine-tuned on one GPU with 48 GB (Chapter 40 has the memory count).

One caution. After the training, the adapters fit the *rounded* base. If they are added to the unrounded one, the result is slightly different. And if they are added to the rounded base and the sum is rounded again, a new error arises. [LoftQ](https://arxiv.org/abs/2310.08659) starts the adapters so that they repair a part of the rounding error from the first step.

### Precision scaling laws

How does the damage of rounding depend on the size of the model and on its training? One might expect that a well-trained model is robust. The opposite was found.

[Kumar et al.](https://arxiv.org/abs/2411.04330) (2024) trained many small models and rounded them afterwards. For a model with $N$ weights, trained on $D$ tokens and rounded to $P$ bits, the added loss followed

```math
\delta(N,D,P)=C\,\frac{D^{\gamma_D}}{N^{\gamma_N}}\,e^{-P/\gamma},
```

with positive constants. So the damage falls exponentially with the bits, falls with the size, and *grows with the amount of training data*. The two exponents were similar, so roughly the ratio $D/N$ counts, the number of tokens per weight. [Ouyang et al.](https://arxiv.org/abs/2411.17691) (2024) found the same tendency in over 1,500 rounded checkpoints. A plausible explanation is that longer training packs more information into each weight, so that the same rounding destroys more. The fits do not prove this.

**There can be a best amount of data.** Add the damage to the usual scaling law (Chapter 12), in which the loss falls with the size and the data:

```math
L(N,D)=E+\frac a{N^\alpha}+\frac b{D^\beta}+C\,\frac{D^{\gamma}}{N^{\gamma}}\,e^{-P/c}.
```

(We use one exponent $\gamma$ for both and call the constant in the exponential $c$.) The third term falls with $D$, the last grows. At the best $D$ their derivatives cancel: $\beta bD^{-\beta-1}=\gamma CN^{-\gamma}e^{-P/c}D^{\gamma-1}$. Solve for $D$:

```math
D^\ast=\Big(\frac{\beta b}{\gamma C}\,N^\gamma e^{P/c}\Big)^{1/(\beta+\gamma)}.
```

Beyond $D^\ast$ more training makes the *rounded* model worse, although the original still improves. The best amount grows with the size and exponentially with the bits.

**The cost of use.** Another law asks how large a model should be if it will be used a lot. Training costs about $6ND$ operations, and answering about $2N$ per token (Chapter 12). If $T$ tokens will be answered, the total is $6ND+2NT$. For a wanted quality, a smaller model must be trained on more tokens. Without use, $T=0$, the known optimum of Chinchilla results. With much use, the second term counts, and it only contains $N$. So the model should be smaller and trained longer. [Sardana, Frankle and colleagues](https://arxiv.org/abs/2401.00448) (2023) worked this out and conclude that for about a billion requests models should be smaller and trained longer than Chinchilla says.

Now put both laws together: use pushes toward many tokens per weight, and many tokens per weight make rounding more harmful. The program plays with this. All its constants are invented and only show the form.

```python
# When does more training make the quantized model worse? And who pays for use?
import numpy as np

# Loss = a / N**alpha + b / D**beta + C * D**g / N**g * exp(-bits / c).
# N in billions of weights, D in billions of tokens. All constants are invented.
a, alpha, b, beta, C, g, c = 1.0, 0.33, 3.2, 0.4, 0.5, 0.5, 1.3

def loss(N, D, bits):
    return a / N**alpha + b / D**beta + C * (D / N) ** g * np.exp(-bits / c)

def best_data(N, bits):
    return (beta * b * N**g * np.exp(bits / c) / (g * C)) ** (1 / (beta + g))

N, D = 1.0, np.geomspace(10, 1e6, 20001)
for bits in (3, 4, 6, 8):
    found = D[loss(N, D, bits).argmin()]
    assert abs(np.log(found / best_data(N, bits))) < 0.01
    print(f"{bits} bits: best number of tokens {best_data(N, bits):9.0f} billion, "
          f"loss there {loss(N, best_data(N, bits), bits):.3f}, "
          f"loss at 100,000 billion {loss(N, 1e5, bits):.3f}")

# Equal quality, different sizes: training 6 N D, use 2 N per answered token.
quality = a / 10**alpha + b / 200**beta
sizes = np.linspace(2, 40, 3801)
rest = quality - a / sizes**alpha
sizes, rest = sizes[rest > 0], rest[rest > 0]
tokens = (b / rest) ** (1 / beta)
for answered in (0, 1000, 100_000):
    cost = 6 * sizes * tokens + 2 * sizes * answered
    k = cost.argmin()
    print(f"{answered:7,d} billion answered tokens: best size {sizes[k]:.1f} billion "
          f"weights, trained on {tokens[k]:.0f} billion tokens")
```

With these invented constants, the best amount of data is 187 billion tokens for a model of one billion weights that will be rounded to 4 bits, and 5,723 billion for 8 bits. In the second part, the best size falls from 10.1 billion weights without use to 2.4 billion with 100,000 billion answered tokens, and the training grows from 199 to 6,126 billion tokens.

How far can one trust such laws? The fits of Kumar et al. used models of up to 1.7 billion weights and 26 billion tokens, and simple rounding. Better methods change the constants. A preprint of October 2026 ([Kim et al.](https://arxiv.org/abs/2610.17637)) fits a law for training in 4 bits with separate terms for forward and backward pass, and concludes, unlike earlier laws, that the best precision *rises* with the budget. The practical lesson is modest and safe: a recipe that was tested on a lightly trained model need not work for a heavily trained one. Test it on yours.

### Practice

**1.** A hidden weight is 0.74, the scale 0.5, the gradient at the used weight is −0.3 and the learning rate 0.1. What are the used weights before and after the step?

*Solution.* Before: 0.74/0.5 = 1.48, rounded to 1, used weight 0.5. The hidden weight becomes 0.77, and 1.54 is rounded to 2: used weight 1.0. A small step of 0.03 caused a jump of 0.5.

**2.** The ternary weights of a layer are stored with five weights per byte and one FP16 scale for 256 weights. How many bits per weight are this, if the bytes are filled as well as possible?

*Solution.* 256/5 = 51.2, so 52 bytes, plus 2 bytes for the scale: 54 bytes or 432 bits, which is 1.69 bits per weight.

**3.** The gradient of LSQ for the scale is round(v) − v inside the range. What is it for v = 1.4 and for v = 1.6, and what does the sign mean?

*Solution.* −0.4 and +0.4. For 1.4 the output is 1 step, below the input. If the loss wants a larger output (negative gradient at the output), the product is positive and the scale shrinks, which brings 1.4 closer to the next code. For 1.6 it is the other way round.

## Pruning

### Criteria

**Pruning** removes weights. The question is which. A good **criterion**, or score, says for each weight how much would be lost without it, and costs little to calculate.

**Magnitude.** Remove the weights with the smallest absolute value. This needs no data and is a strong baseline. But one must say *among which* weights one compares. A single threshold for the whole network can empty complete layers whose weights happen to be small. Comparing within each layer or each row is safer for Transformers.

**Curvature.** Near a minimum of the loss the first derivative is zero, and a small change $\delta$ of the weights costs about $\frac12\delta^\top H\delta$, where $H$ is the matrix of second derivatives of the loss. Removing the weight $w_q$ alone means $\delta_q=-w_q$. **Optimal Brain Damage** (OBD; LeCun, Denker and Solla, 1990) keeps only the diagonal of $H$ and gets the damage $\Delta\mathcal{L}\approx\frac12H_{qq}w_q^2$. A small weight in a steep direction can matter more than a large one in a flat direction. **Optimal Brain Surgeon** (OBS, 1993) uses the whole matrix and lets the other weights repair the loss. The damage is $`\Delta\mathcal{L}=w_q^2/(2[H^{-1}]_{qq})`$. This is the formula of GPTQ with the new value 0.

**SparseGPT** ([Frantar and Alistarh](https://arxiv.org/abs/2301.00774), 2023) applies this column by column to the layers of large language models, and reports that at least 50% of the weights can be removed in one pass, without training, at a small loss.

**Wanda** ([Sun et al.](https://arxiv.org/abs/2306.11695), 2023) uses the score $|W_{ij}|\cdot\Vert X_{j,:}\Vert_2$: the size of the weight times the size of the input that it multiplies. The scores are compared within each row. No weight is changed afterwards. It protects small weights at large inputs, which magnitude alone would remove.

**Movement** ([Sanh et al.](https://arxiv.org/abs/2005.07683), 2020) looks at a fine-tuning. A weight that moves toward zero is becoming less important, one that moves away more. The score adds up $-w\thinspace \partial\mathcal{L}/\partial w$ over the steps. If the gradient has the opposite sign of the weight, the step makes the weight larger, and the score grows.

An implementation is a frequent interview task. The score and the selection are separate functions, and the result is a mask, not a changed matrix, so that a training loop can apply it again after each step.

```python
# Pruning by three scores, with a mask that a training loop can keep.
import torch

def keep_mask(score, share, per_row=True):
    """True where a weight stays. score: (outputs, inputs)."""
    if per_row:
        k = round(share * score.shape[1])
        # Positions of the k best weights of every row: (outputs, k).
        best = score.topk(k, dim=1).indices
        return torch.zeros_like(score, dtype=torch.bool).scatter(1, best, True)
    k = round(share * score.numel())
    best = score.flatten().topk(k).indices
    mask = torch.zeros(score.numel(), dtype=torch.bool)
    mask[best] = True
    return mask.view_as(score)

def two_of_four(score):
    """Of each four neighbouring inputs the two best stay."""
    groups = score.reshape(score.shape[0], -1, 4)
    best = groups.topk(2, dim=2).indices
    mask = torch.zeros_like(groups, dtype=torch.bool).scatter(2, best, True)
    return mask.reshape(score.shape)

W = torch.tensor([[0.9, -0.8, 0.7, 0.1], [0.05, 0.04, -0.03, 0.02]])
# Recorded inputs, (tokens, inputs). The last input is large.
X = torch.tensor([[1.0, 0.0, 1.0, 10.0], [0.0, 1.0, 1.0, -9.0]])
magnitude = W.abs()
wanda = W.abs() * X.norm(dim=0)
print("sizes of the inputs", X.norm(dim=0).numpy().round(2))
print("Wanda's scores     ", wanda.numpy().round(3))
masks = {
    "magnitude, whole matrix": keep_mask(magnitude, 0.5, per_row=False),
    "magnitude, each row": keep_mask(magnitude, 0.5),
    "Wanda, each row": keep_mask(wanda, 0.5),
}
for name, mask in masks.items():
    error = ((X @ (W * mask - W).T) ** 2).sum(0)
    print(f"{name:24s}{mask.int().tolist()}  squared output errors "
          f"{error.numpy().round(3)}")

score = torch.tensor([[9.0, 8, 7, 6, 1, 2, 4, 3]])
print("half of the row   ", keep_mask(score, 0.5).int().tolist()[0])
print("two of every four ", two_of_four(score).int().tolist()[0])
```

Follow the first row, (0.9, −0.8, 0.7, 0.1). By magnitude, half of the row means 0.9 and −0.8. But the fourth input is large: its size over the recorded tokens is 13.45, and the others have 1, 1 and 1.41. So Wanda's scores are 0.9, 0.8, 0.99 and 1.345, and the third and the fourth weight stay. The squared error of the output falls from 2.93 to 1.45. In the second row all weights are small. A threshold for the whole matrix removes this row completely and keeps the first one untouched.

### Pruning as second-order compression

How do these criteria hang together? Look again at the loss at the outputs of a layer, $\Vert(W-\hat W)X\Vert_F^2$. For one row its Hessian is $2XX^\top$, and the diagonal entry for input $j$ is $2\Vert X_{j,:}\Vert^2$. The damage by OBD is therefore

```math
\tfrac12\cdot2\Vert X_{j,:}\Vert^2\,w_j^2=\big(|w_j|\,\Vert X_{j,:}\Vert\big)^2 .
```

This is the square of Wanda's score. So Wanda is exactly OBD for the layer output, compared within each row, without repair. It assumes in effect that the inputs are uncorrelated.

SparseGPT is the full version. It scores with $`w_j^2/[H_F^{-1}]_{jj}`$, where $F$ is the set of columns that are not yet treated, chooses the mask for a block of 128 columns at a time, and repairs the later columns after each removed weight, with the same factorization as GPTQ. (Compare the function `gptq` above: a removed weight is simply rounded to 0. This is how our experiment combined both.)

On paper: for the row (1.1, −0.4, 0.2) the OBS damages, without the factor 1/2, are $1.21\cdot11=13.3$, $0.16\cdot22/274=0.0128$ and $0.04\cdot22/107=0.0082$. The third weight is the cheapest, as we found, and the second nearly as cheap. Wanda's scores are 4.79, 1.20 and 0.94, with the same order. But Wanda believes that removing the third costs 0.88, and not that it can be repaired to 0.008.

**Two limits of these methods.** The mask is chosen with scores that were calculated before the repairs of the same block, so it can be out of date. And the sum of single damages is not the damage of removing many: if two inputs are equal, each of the two weights can be removed cheaply, but not both.

### Structure and speed

Now the question that decides about the use: what does a zero save?

**Scattered zeros** (unstructured sparsity) give the best quality for a given number of removed weights. To save bytes one must store the positions. With 16-bit weights and one bit per position, half of the weights cost 8 + 1 = 9 bits per place instead of 16. To save time, the processor must find the next nonzero, which breaks the regular access to the memory on which it depends. On GPUs, general sparse formats are faster than dense products only when most weights are gone.

**Two of every four** (semi-structured 2:4 sparsity). GPUs of NVIDIA since the Ampere generation have matrix units that accept a matrix in which each group of four neighbours along the inputs has at most two nonzeros. They store the two values and two bits of position for each. With 16-bit weights this needs (2 · 16 + 2 · 2)/64 = 56% of the bytes, and up to twice the throughput of the product. The position of the zeros is restricted, so more quality is lost than with free 50%. The pattern must fit exactly: in a row of eight weights, the mask (1, 1, 0, 0 | 1, 0, 1, 0) has two in each group and can use such a unit. The mask (1, 1, 1, 1 | 0, 0, 0, 0) has as many zeros and cannot. Data type, shape and alignment must fit as well.

**Whole neurons, heads or layers** (structured pruning) leave a smaller dense model, which is faster on every processor. The loss of quality is the largest, and a training afterwards is part of the method.

We measured the first two on a real GPU, and the replacement by two factors of the next part. The matrix has 16,384 outputs and 4,096 inputs.

```python
# Zeros and factors on a real GPU. Without CUDA the program only says so.
import time
import warnings
import torch

def clock(f, repeat=40):
    times = []
    for i in range(repeat + 5):
        torch.cuda.synchronize()
        t = time.perf_counter()
        f()
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - t))
    return sorted(times[5:])[repeat // 2]

@torch.inference_mode()
def measure(n=4096, out=16384, rank=1024):
    from torch.sparse import SparseSemiStructuredTensor, to_sparse_semi_structured
    warnings.filterwarnings("ignore")
    torch.manual_seed(0)
    half = {"device": "cuda", "dtype": torch.half}
    W = torch.randn(out, n, **half)
    # Two of every four neighbours along the inputs stay.
    groups = W.view(out, -1, 4)
    best = groups.abs().topk(2, -1).indices
    keep = torch.zeros_like(groups, dtype=torch.bool).scatter_(-1, best, True)
    W = (groups * keep).view(out, n)
    SparseSemiStructuredTensor._FORCE_CUTLASS = True
    S = to_sparse_semi_structured(W)
    U, V = torch.randn(out, rank, **half), torch.randn(rank, n, **half)
    print("inputs   dense with zeros   2:4 kernel   two factors   (ms)")
    for batch in (1, 64, 256, 1024, 4096):
        x = torch.randn(batch, n, **half)
        y = torch.nn.functional.linear(x, S)
        assert (y - x @ W.T).float().norm() < 1e-3 * y.float().norm()
        cells = [clock(lambda: x @ W.T),
                 clock(lambda: torch.nn.functional.linear(x, S)),
                 clock(lambda: (x @ V.T) @ U.T)]
        print(f"{batch:6d}" + "".join(f"{c:14.3f}" for c in cells))
    x, A = torch.randn(n, 256, device="cuda"), W.float()
    print("general sparse format (CSR, FP32, 256 inputs):", end="")
    for share in (0.5, 0.1, 0.02):
        kept = A.abs().topk(int(share * n), 1).indices
        T = torch.zeros_like(A).scatter_(1, kept, A.gather(1, kept))
        C = T.to_sparse_csr()
        print(f"  {share:.0%} kept {clock(lambda: C @ x):.2f} ms", end="")
    print(f"  dense {clock(lambda: A @ x):.2f} ms")

if torch.cuda.is_available():
    print(torch.cuda.get_device_name(), torch.__version__)
    measure()
else:
    print("no CUDA device: nothing measured")
```

| Input vectors at once | Dense, half of the weights zero | 2:4 kernel | Two factors of rank 1,024 |
|---:|---:|---:|---:|
| 1 | 0.177 ms | 0.190 ms | 0.064 ms |
| 64 | 0.246 | 0.183 | 0.082 |
| 256 | 0.612 | 0.346 | 0.211 |
| 1,024 | 2.08 | 1.04 | 0.79 |
| 4,096 | 7.89 | 4.54 | 2.59 |

(RTX 3090, PyTorch 2.8, FP16, median of 40 repetitions, and the middle one of three starts of the program, on 26 December 2026. PyTorch calls its support for this pattern a prototype.)

The dense product with zeros needs the same time as without, of course. The 2:4 kernel is 1.7 to 2 times faster from 256 inputs on, close to its promise. With one input it gains nothing, although it reads almost half the bytes. So this kernel does not turn saved bytes into saved time, and it is a method for prefill and training, not for writing token by token. The factors have 31% of the numbers and need about a third of the time everywhere.

The general sparse format CSR (compressed sparse rows), measured in FP32 with 256 inputs, needed 14.9 ms with half of the weights, 2.9 ms with 10% and 0.62 ms with 2%, against 1.9 ms for the dense product. So on this machine, scattered zeros begin to pay somewhere between 90% and 98%.

The gain of a whole model is smaller than that of the product. NVIDIA showed 1.3 to 1.5 times for BERT-Large in INT8 when the hardware was introduced (a talk of 2020, a vendor's claim that we know from a search extract). The notes of torchao mention 1.1 times for the inference of one image model.

### Neurons, heads, layers and experts

**Neurons.** If the neuron $i$ of an MLP is removed, the row $i$ of the first matrix goes, and the column $i$ of the second. In a gated MLP (SwiGLU, Chapter 16) there are two first matrices, and both lose the row. This bookkeeping of **dependencies** is most of the work. The channels of the residual stream are the hardest case: every layer writes into them, so one channel can only be removed everywhere at once.

The program removes half of the neurons, checks that setting them to zero gives the same, measures the time of both, and shows what happens to grouped attention heads.

```python
# Remove whole neurons and heads: which matrices change, and what is then faster?
import time
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float32)
torch.manual_seed(455)
d, hidden, heads, size = 256, 1024, 8, 32
# The neurons come in related groups, as if the layer had learned them twice.
which = torch.randint(300, (hidden,))
up = (torch.randn(300, d)[which] + 0.3 * torch.randn(hidden, d)) / 16
gate = (torch.randn(300, d)[which] + 0.3 * torch.randn(hidden, d)) / 16
down = torch.randn(d, hidden) / 32
x = torch.randn(512, d)

def swiglu(x, up, gate, down):
    return (F.silu(x @ gate.T) * (x @ up.T)) @ down.T

# Neuron i is row i of up and of gate, and column i of down: all three must go.
use = F.silu(x @ gate.T) * (x @ up.T)
score = use.square().mean(0).sqrt() * down.norm(dim=0)
keep = score.topk(hidden // 2).indices.sort().values
masked = down.clone()
masked[:, [i for i in range(hidden) if i not in set(keep.tolist())]] = 0
small = up[keep], gate[keep], down[:, keep]
full = swiglu(x, up, gate, down)
assert torch.allclose(swiglu(x, up, gate, masked), swiglu(x, *small), atol=1e-5)

# Compensation: fit the columns that stay to the outputs of all neurons.
z = use[:, keep]
more = torch.randn(8192, d)
Z = F.silu(more @ gate.T) * (more @ up.T)
target = Z @ down.T
fitted = torch.linalg.lstsq(Z[:, keep], target).solution.T
error = lambda y: ((y - full).norm() / full.norm()).item()
print(f"half of the neurons: error {error(swiglu(x, *small)):.3f}, with refitted "
      f"output matrix {error(swiglu(x, up[keep], gate[keep], fitted)):.3f}")

def clock(f, repeat=60):
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return 1000 * sorted(times)[repeat // 2]

batch = torch.randn(2048, d)
rows = {"all neurons": lambda: swiglu(batch, up, gate, down),
        "half set to zero": lambda: swiglu(batch, up, gate, masked),
        "half removed": lambda: swiglu(batch, *small)}
torch.set_num_threads(1)
print("milliseconds:", ", ".join(f"{k} {clock(f):.1f}" for k, f in rows.items()))
torch.set_num_threads(4)

# Heads with grouped keys: 8 query heads share 2 key/value heads.
q, o = torch.randn(heads * size, d), torch.randn(d, heads * size)
kv = torch.randn(2 * size, d)
stay = [0, 1, 2, 3, 4, 6]
rows = torch.cat([torch.arange(h * size, (h + 1) * size) for h in stay])
print("query and output matrices:", tuple(q[rows].shape), tuple(o[:, rows].shape))
print("query heads per key head:", [sum(h // 4 == k for h in stay) for k in (0, 1)],
      "- a kernel with equal groups cannot use this")
```

On one CPU core the full layer took 24.2 ms, the one with half of the neurons set to zero 23.9 ms, and the one in which they are really removed 11.8 ms. (Times vary between runs.) Removing half of the neurons changed the output by 63% of its size in this artificial layer, whose neurons come in related groups. Fitting the remaining output columns by least squares to the original outputs, the same idea of repair again, reduced this to 52%. This is still bad. Structured pruning by half is almost never good without training.

**Heads.** A head is a slice of the matrices for queries, keys, values and output. In many models several query heads share one head of keys and values (grouped-query attention, Chapter 17). Then one cannot remove query heads freely: in the program 8 heads in two groups become 4 and 2, and a kernel that expects equal groups cannot use this. That many heads can be removed from trained models was shown early ([Michel et al.](https://arxiv.org/abs/1905.10650); [Voita et al.](https://arxiv.org/abs/1905.09418), both 2019). Heads with a recognizable task, such as looking at the previous word, were the last that could go.

**Layers.** In a network with residual connections each layer *adds* something to the stream. If it adds little, one can leave it out, and the shapes still fit. The time falls in proportion. [ShortGPT](https://arxiv.org/abs/2403.03853) and [Gromov et al.](https://arxiv.org/abs/2403.17887) (both 2024) find that in several open models many layers can go. Gromov et al. choose a block of layers by the similarity of their outputs, repair with a short fine-tuning, and lose little on question answering until up to half of the layers are gone. One must read this carefully. It shows that these layers are not needed for *these tests*. [Lima et al.](https://arxiv.org/abs/2612.27951) (preprint, December 2026) show how the test itself can mislead in the other direction: after removing eight layers from the second half, a model could no longer answer with the right *letter*, while its inner state still contained the right answer, and a short training on the format restored most of the score.

**Experts.** A mixture-of-experts model (Chapter 20) has many parallel networks of which each token uses a few. Whole experts can be removed. The score should include how often and how strongly the router uses an expert. [REAP](https://arxiv.org/abs/2510.13999) (2025) does this and reports nearly unchanged results in writing code with half of the experts. The danger is clear: experts for topics that the calibration data do not contain look useless.

**With training afterwards.** The successful recipes for smaller language models cut and then train. [Sheared LLaMA](https://arxiv.org/abs/2310.06694) (2023) cut a model with 7 billion weights to 1.3 and 2.7 billion and continued the pretraining, at 3% of the computing of training such models from the beginning, by the authors' count. [Minitron](https://arxiv.org/abs/2407.14679) (2024) combined the removal of layers, neurons, heads and channels with distillation from the original model, and needed up to 40 times fewer training tokens. An old warning belongs beside these results. [Liu et al.](https://arxiv.org/abs/1810.05270) (2018) found for image networks that a small network of the same final shape, trained from random weights, was often as good as the pruned one. So the baseline "the same small architecture, trained normally with the same budget" is part of every honest report. And [Blalock et al.](https://arxiv.org/abs/2003.03033) (2020), who compared 81 papers on pruning, found that missing common benchmarks made it hard to say which methods are better at all.

### Lottery tickets

Dense networks can be pruned after training. Could one have trained the small network from the beginning? Usually not: with a new random start it trains worse. The **lottery ticket hypothesis** ([Frankle and Carbin](https://arxiv.org/abs/1803.03635), 2018) is a surprising observation about this. Train a dense network. Remove the smallest weights. Set the remaining ones back to *their own initial values*, and train again. This sparse network can reach the accuracy of the dense one. It had won a lottery at the initialization, in the authors' words.

For larger networks it only works if the weights are set back to a point early in the training, not to the very start ([Frankle et al.](https://arxiv.org/abs/1912.05671), 2019). This seems to be the point after which two trainings with different random batches end in the same connected region of low loss.

It is a finding about training and no method for saving computing, because one must train the dense network first to find the ticket.

### Laboratory: SparseGPT, Wanda and whitened low rank

The program compares magnitude, Wanda and SparseGPT on one layer with correlated inputs and eight outlier inputs. It checks the identity between Wanda and OBD, and it compares two ways to find a low-rank replacement, which the next part explains.

```python
# Pruning with second-order compensation (SparseGPT) vs Wanda vs magnitude, and
# activation-aware low rank by whitening.
import numpy as np

s45c_rng = np.random.default_rng(4560)
s45c_din, s45c_dout, s45c_n = 256, 128, 4096
s45c_A = s45c_rng.normal(size=(s45c_din, s45c_din)) / np.sqrt(s45c_din)
def s45c_inputs(n, rng):
    X = (s45c_A @ rng.normal(size=(s45c_din, n))) * np.linspace(0.3, 2, s45c_din)[:, None]
    X[:8] *= 8.0                                                         # a few outlier features
    return X
s45c_X = s45c_inputs(s45c_n, s45c_rng); s45c_Xt = s45c_inputs(s45c_n, s45c_rng)
s45c_W = s45c_rng.normal(size=(s45c_dout, s45c_din)) / np.sqrt(s45c_din)
s45c_H = s45c_X @ s45c_X.T; s45c_H += 0.01 * np.mean(np.diag(s45c_H)) * np.eye(s45c_din)
def s45c_err(Wp): return np.linalg.norm((s45c_W - Wp) @ s45c_Xt) / np.linalg.norm(s45c_W @ s45c_Xt)
def s45c_mask_from_score(score, pattern):
    M = np.ones_like(score, bool)
    if pattern == "50%":
        idx = np.argsort(score, 1)[:, : score.shape[1] // 2]; np.put_along_axis(M, idx, False, 1)
    else:                                                                # 2:4 along the input dimension
        g = score.reshape(score.shape[0], -1, 4); idx = np.argsort(g, 2)[:, :, :2]
        Mg = np.ones_like(g, bool); np.put_along_axis(Mg, idx, False, 2); M = Mg.reshape(score.shape)
    return M
def s45c_sparsegpt(W, H, pattern, block=32):
    U = np.linalg.cholesky(np.linalg.inv(H)).T                           # H^{-1} = U^T U, U upper triangular
    W = W.copy(); d = W.shape[1]; M = np.ones_like(W, bool)
    for b0 in range(0, d, block):
        b1 = min(d, b0 + block)
        sal = W[:, b0:b1] ** 2 / np.diag(U)[b0:b1][None, :] ** 2          # OBS saliency with current updates
        M[:, b0:b1] = s45c_mask_from_score(sal, pattern)
        for j in range(b0, b1):
            e = np.where(M[:, j], 0.0, W[:, j]) / U[j, j]
            W[:, j:] -= e[:, None] * U[j, j:][None, :]                     # compensate later columns
            W[~M[:, j], j] = 0.0
    return W
for s45c_pat, s45c_blocks in (("50%", (128, 256)), ("2:4", (32, 128))):
    mag = s45c_W * s45c_mask_from_score(np.abs(s45c_W), s45c_pat)
    wanda = s45c_W * s45c_mask_from_score(np.abs(s45c_W) * np.linalg.norm(s45c_X, axis=1)[None, :], s45c_pat)
    sg = []
    for s45c_b in s45c_blocks:
        sgpt = s45c_sparsegpt(s45c_W, s45c_H, s45c_pat, block=s45c_b)
        assert np.isclose((sgpt == 0).mean(), 0.5, atol=1e-9); sg.append(f"SparseGPT (mask blocks of {s45c_b}) {s45c_err(sgpt):.4f}")
    print(f"{s45c_pat:3s} sparsity, held-out relative output error: magnitude {s45c_err(mag):.4f}, Wanda {s45c_err(wanda):.4f}, " + ", ".join(sg))
# Wanda's score squared is the diagonal (OBD) saliency of the layer-output loss.
s45c_obd = 0.5 * np.diag(2 * s45c_X @ s45c_X.T)[None, :] * s45c_W ** 2
assert np.allclose(s45c_obd, (np.abs(s45c_W) * np.linalg.norm(s45c_X, axis=1)[None, :]) ** 2)

# Low rank: plain truncated SVD of W vs truncated SVD of W L with X X^T = L L^T (whitening).
s45c_Wl = s45c_rng.normal(size=(s45c_dout, s45c_din)) / np.sqrt(s45c_din)
s45c_C = s45c_X @ s45c_X.T / s45c_n
s45c_L = np.linalg.cholesky(s45c_C)
for s45c_r in (16, 32, 64):
    U, S, Vt = np.linalg.svd(s45c_Wl, full_matrices=False); plain = (U[:, :s45c_r] * S[:s45c_r]) @ Vt[:s45c_r]
    U2, S2, Vt2 = np.linalg.svd(s45c_Wl @ s45c_L, full_matrices=False)
    white = ((U2[:, :s45c_r] * S2[:s45c_r]) @ Vt2[:s45c_r]) @ np.linalg.inv(s45c_L)
    e_plain = np.linalg.norm((s45c_Wl - plain) @ s45c_Xt) / np.linalg.norm(s45c_Wl @ s45c_Xt)
    e_white = np.linalg.norm((s45c_Wl - white) @ s45c_Xt) / np.linalg.norm(s45c_Wl @ s45c_Xt)
    calib = np.linalg.norm((s45c_Wl - white) @ s45c_L); tail = np.sqrt(np.sum(S2[s45c_r:] ** 2))
    assert np.isclose(calib, tail)
    print(f"rank {s45c_r:3d}: held-out relative output error, plain SVD {e_plain:.4f}, whitened SVD {e_white:.4f}")
```

**Measured results.** Relative errors of the output on new inputs:

| Half of the weights removed | Magnitude | Wanda | SparseGPT, smaller mask blocks | SparseGPT, larger mask blocks |
|---|---:|---:|---:|---:|
| anywhere in the row | 0.2707 | 0.2037 | 0.2167 (128 columns) | 0.1797 (256) |
| two of every four | 0.3588 | 0.3579 | 0.3075 (32) | 0.3211 (128) |

The square of Wanda's score was equal to the OBD damage. Two claims of the theory can be seen. The repair helps most where the pattern is restricted, 2:4, since the mask is then far from ideal. And with a fixed share for each block and outdated scores, SparseGPT can be slightly worse than the simple Wanda (0.2167 against 0.2037). A more expensive method is not better in every case.

For the low rank, looking at the inputs reduced the error from 0.8384 to 0.7535 at rank 16, from 0.6994 to 0.5724 at rank 32 and from 0.4502 to 0.3133 at rank 64. On the calibration data the error was equal to the discarded singular values, as the next part derives.

### Practice

**1.** A row is (0.5, −0.1, 0.4, 0.2), the sizes of the inputs are (1, 10, 1, 1). Which two weights stay by magnitude, by Wanda, and by Wanda with the pattern "one of every two"?

*Solution.* Magnitude: 0.5 and 0.4. Wanda's scores are 0.5, 1.0, 0.4, 0.2, so 0.5 and −0.1 stay. With one of every two: from the first pair −0.1, from the second 0.4.

**2.** 50% of the weights are removed at random places and the rest is stored in 4 bits, with one bit per position for the mask. How many bits per place are this? Compare with keeping all weights in 3 bits.

*Solution.* 1 + 0.5 · 4 = 3 bits, without scales. The same size as 3 bits for all. In our experiment the second choice was clearly better: a KL of 0.0008 against 0.0075.

**3.** Somebody removes neuron 5 of an MLP by deleting row 5 of the first matrix and row 5 of the second. What happens?

*Solution.* The second matrix has one row for each output channel, so this deletes an output channel instead of the input from neuron 5. Usually the shapes no longer fit and the program stops. The column 5 of the second matrix must go.

## Low-rank factorization and weight sharing

### Two small matrices instead of one

A matrix of $m$ rows and $n$ columns has $mn$ numbers. If it is written as a product of an $m\times r$ and an $r\times n$ matrix, there are $r(m+n)$. This is less if $r< mn/(m+n)$. For 4,096 rows and columns the break-even rank is 2,048. The number of multiplications falls in the same proportion.

Which product is best? By the Eckart–Young–Mirsky theorem (Chapter 1) the closest matrix of rank $r$ to $W=U\Sigma V^\top$ is the truncated singular value decomposition $W_r=U_r\Sigma_rV_r^\top$: keep the $r$ largest singular values. The remaining error is $\big(\sum_{i>r}\sigma_i^2\big)^{1/2}$ in the Frobenius norm, the root of the sum of all squared entries.

Weights of trained language models have no sharp end in their singular values. Many medium ones follow each other, so this simple method loses quality quickly. Low rank is much more successful for the *change* of a matrix during fine-tuning (LoRA) than for the matrix itself.

### Activation-aware low rank by whitening

As before, the error of the matrix is the wrong goal, and the error of the outputs is the right one. For low rank the better problem can be solved exactly.

Let $XX^\top/n=LL^\top$ be a Cholesky factorization of the second moments of the inputs. For any matrix $D$ we have $\Vert DX\Vert_F^2=\mathrm{tr}(DXX^\top D^\top)=n\thinspace \mathrm{tr}(DLL^\top D^\top)=n\Vert DL\Vert_F^2$. So with $D=W-\hat W$, the output error is $n$ times the squared error of $WL-\hat WL$. Give the products names, $Z=WL$ and $\hat Z=\hat WL$. Since $L$ is invertible, $\hat Z$ runs through all matrices of rank at most $r$ when $\hat W$ does. So this is the ordinary problem for $Z$, and its solution is the truncated decomposition $Z_r$. Going back:

```math
\hat W=(WL)_r\thinspace L^{-1},\qquad\Vert(W-\hat W)L\Vert_F^2=\sum_{i>r}\sigma_i(WL)^2.
```

Each singular value that we discard now says exactly how much output error it causes. The name **whitening** comes from signal processing: the transformed inputs $L^{-1}X$ are uncorrelated and have equal variance, like white noise. [SVD-LLM](https://arxiv.org/abs/2403.07378) (2024) uses this for language models. The calibration must be representative, and a small constant on the diagonal of $XX^\top$ keeps $L$ invertible.

As code this is a function that replaces one linear layer by two. Interviewers like it because the shapes must be right.

```python
# Replace one linear layer by two smaller ones.
import torch
import torch.nn as nn

@torch.no_grad()
def factorize(layer, rank, H=None):
    """H: second moment X^T X of the inputs, or None for the plain SVD."""
    # W: (outputs, inputs).
    W = layer.weight.double()
    if H is None:
        L = torch.eye(W.shape[1], dtype=torch.float64)
    else:
        L = torch.linalg.cholesky(H.double())
    # Errors of W L count like errors of the outputs.
    U, S, Vt = torch.linalg.svd(W @ L, full_matrices=False)
    # (outputs, rank) and (rank, inputs).
    left = U[:, :rank] * S[:rank]
    right = Vt[:rank] @ torch.linalg.inv(L)
    first = nn.Linear(W.shape[1], rank, bias=False)
    second = nn.Linear(rank, W.shape[0], bias=layer.bias is not None)
    first.weight.copy_(right)
    second.weight.copy_(left)
    if layer.bias is not None:
        second.bias.copy_(layer.bias)
    return nn.Sequential(first, second)

layer = nn.Linear(3, 2, bias=False)
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[1.1, -0.4, 0.2], [-0.5, 0.3, 0.1]]))
X = torch.tensor([[3.0, 2, 3], [0, 1, 2], [3, 0, 0], [1, 2, 3]])
for name, H in (("plain", None), ("seen from the inputs", X.T @ X)):
    small = factorize(layer, 1, H)
    error = ((small(X) - layer(X)) ** 2).sum().item()
    print(f"{name:22s} squared output error {error:.4f}, numbers "
          f"{sum(p.numel() for p in small.parameters())}")
big = nn.Linear(4096, 4096, bias=False)
print("break-even rank for 4096 x 4096:",
      big.weight.numel() // sum(big.weight.shape))
```

For our layer on paper this gives the two errors that we know, 1.387 and 0.974. The singular values of $WL$ (with $XX^\top$ not divided by the number of inputs) are 4.833 and 0.987, and $0.987^2=0.974$: the formula in numbers.

In the experiment with the small language model, whitening reduced the KL from 0.87 to 0.37 at equal bytes. Both are far worse than rounding to 3 bits, at 0.0008 to 0.004. A standardized comparison of five published SVD methods, [LowRankArena](https://arxiv.org/abs/2608.26389) (preprint, August 2026), finds that the order of the methods changes with the model and the compression, that multiple-choice scores can hide a large loss in perplexity, and that the gain in speed is often limited.

### More than two factors: tensors

A **tensor** here is an array with more than two axes. A convolution kernel has four: output channels, input channels, height and width. There are several ways to write it with fewer numbers (Chapter 10 defines these decompositions).

The **Tucker decomposition** of a kernel with $o$ outputs, $i$ inputs and $k\times k$ positions uses a matrix from $i$ to $r_i$ channels, a small kernel between $r_i$ and $r_o$ channels, and a matrix from $r_o$ to $o$. In the network these are three convolutions: 1 × 1, $k\times k$, 1 × 1. Instead of $oik^2$ numbers there are $ir_i+r_ir_ok^2+or_o$. The **CP decomposition** goes further and uses only one-dimensional pieces; [Lebedev et al.](https://arxiv.org/abs/1412.6553) (2014) replaced one convolution by four small ones in this way.

A large matrix can be treated as a tensor, too. Split the row number of a 256 × 256 matrix into two numbers from 0 to 15, and the column number as well. Now there are four axes, and one can factor the array so that each factor contains one half of the row and one half of the column number. This is the **tensor train** for matrices ([Novikov et al.](https://arxiv.org/abs/1509.06569), 2015). It finds a different kind of regularity from the ordinary rank.

```python
# Fewer numbers by factoring: a convolution (Tucker) and a matrix (tensor train).
import numpy as np

rng = np.random.default_rng(454)

def part(M, r):
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    return U[:, :r], S[:r, None] * Vt[:r]

# A kernel with 64 output and 64 input channels and 3 x 3 positions, made of
# 12 hidden output and 10 hidden input channels, plus noise.
core = rng.normal(size=(12, 10, 3, 3))
A, B = rng.normal(size=(64, 12)), rng.normal(size=(64, 10))
K = np.einsum("oa,ib,abhw->oihw", A, B, core)
K += 0.05 * K.std() * rng.normal(size=K.shape)
for ro, ri in ((12, 10), (8, 8), (4, 4)):
    # Leading directions of the output channels and of the input channels.
    Uo = part(K.reshape(64, -1), ro)[0]
    Ui = part(K.transpose(1, 0, 2, 3).reshape(64, -1), ri)[0]
    small = np.einsum("oa,ib,oihw->abhw", Uo, Ui, K)
    again = np.einsum("oa,ib,abhw->oihw", Uo, Ui, small)
    count = Uo.size + Ui.size + small.size
    print(f"Tucker {ro:2d},{ri:2d}: {K.size} -> {count} numbers "
          f"({K.size / count:.0f} times fewer), "
          f"error {np.linalg.norm(again - K) / np.linalg.norm(K):.3f}")

# A 256 x 256 matrix as a chain of two small tensors: row = (i1, i2), column =
# (j1, j2) with 16 values each; group (i1, j1) against (i2, j2).
def two_cores(W, r):
    T = W.reshape(16, 16, 16, 16).transpose(0, 2, 1, 3).reshape(256, 256)
    G1, G2 = part(T, r)
    back = (G1 @ G2).reshape(16, 16, 16, 16).transpose(0, 2, 1, 3)
    return G1.size + G2.size, back.reshape(256, 256)

kron = np.kron(rng.normal(size=(16, 16)), rng.normal(size=(16, 16)))
noise = rng.normal(size=(256, 256))
for name, W in (("a Kronecker product", kron), ("a random matrix", noise)):
    n, back = two_cores(W, 8)
    U, V = part(W, 8)
    print(f"{name}: two cores of rank 8 ({n} numbers) error "
          f"{np.linalg.norm(back - W) / np.linalg.norm(W):.3f}, ordinary rank 8 "
          f"({U.size + V.size} numbers) error "
          f"{np.linalg.norm(U @ V - W) / np.linalg.norm(W):.3f}")
```

The kernel was built with a hidden structure of 12 and 10 channels plus a little noise. The decomposition with these sizes needs 15 times fewer numbers and has an error of 4.8%, about the noise. With smaller sizes the error jumps to 46% and 79%. For a matrix that is a Kronecker product (every entry of a small matrix multiplied by another small matrix) the two cores are exact, while an ordinary product with as many numbers has an error of 87%. For a random matrix both are useless. *A factorization saves numbers only if the matrix has the regularity that the format can express.* A trained network need not have it, so such formats work best if the network is trained in them.

### Weight sharing and embeddings

In **weight sharing** many weights point to the same number. Group the weights with k-means (Chapter 10), store a table of $k$ means, and for each weight only the number of its group. **Deep Compression** ([Han et al.](https://arxiv.org/abs/1510.00149), 2015) combined pruning, shared weights and Huffman coding (short codes for frequent symbols) and reported files 35 to 49 times smaller for the image networks of that time.

```python
# Weight sharing: k-means in one dimension, codes and a small table.
import numpy as np

def share_weights(w, k, rounds=20, show=False):
    """Returns the table (k,) and one code per weight."""
    # Start with levels at equal distances over the range.
    table = np.linspace(w.min(), w.max(), k)
    for r in range(rounds):
        # 1. Each weight goes to the nearest level: (weights, k) distances.
        codes = np.abs(w[:, None] - table[None, :]).argmin(axis=1)
        # 2. Each level moves to the mean of its weights.
        new = table.copy()
        for j in range(k):
            if np.any(codes == j):
                new[j] = w[codes == j].mean()
        if show:
            print(f"round {r + 1}: codes {codes.tolist()}, "
                  f"table {new.round(3).tolist()}, "
                  f"squared error {np.sum((new[codes] - w) ** 2):.4f}")
        if np.allclose(new, table):
            break
        table = new
    return table, codes

w = np.array([-0.9, -0.1, 0.0, 0.15, 0.25, 0.9, 1.1])
table, codes = share_weights(w, 4, show=True)
bits = 2 * len(w) + 32 * len(table)
print(f"7 weights in FP32: {32 * len(w)} bits; shared: {bits} bits")
bits = 2 * 10**6 + 32 * 4
print(f"one million weights: {32 * 10**6 / bits:.1f} times smaller")
```

The seven weights and the four levels are easy to follow. The first table is −0.9, −0.233, 0.433 and 1.1. The weights −0.1 and 0 are nearest to −0.233, 0.15 and 0.25 to 0.433, and 0.9 and 1.1 to 1.1. Then each level moves to the mean of its weights: −0.9, −0.05, 0.2, 1.0. The second round changes nothing, so the method stops with a squared error of 0.03. This is the Lloyd–Max method on data instead of a density.

For seven weights the table costs more than it saves. For a million weights the file is 16 times smaller than in FP32. But the kernel must look up each weight, so this saves bytes and hardly time.

**Embeddings.** The table of word vectors can be factored: vocabulary × 128 times 128 × width, as in [ALBERT](https://arxiv.org/abs/1909.11942) (2019), which also uses the same weights in all layers. Or several rare words share a row through a hash function. Using the same matrix for the input and the output of a language model saves one of the two tables without any loss of information, if the model is trained this way.

### Practice

**1.** A layer has 1,024 inputs and 4,096 outputs. Which ranks save at least half of the numbers?

*Solution.* $r\cdot5120\le4194304/2$, so $r\le409$.

**2.** A kernel has 128 outputs, 128 inputs and 3 × 3 positions. How many numbers does the Tucker form with $r_o=r_i=32$ have?

*Solution.* 128 · 32 + 32 · 32 · 9 + 128 · 32 = 4,096 + 9,216 + 4,096 = 17,408 instead of 147,456, 8.5 times fewer.

**3.** Why can plain SVD be much worse than whitened SVD if one input is constant and very large?

*Solution.* The large input multiplies its column of $W$, so every error in this column is multiplied by it. Plain SVD does not know this and may leave an error there. Whitening multiplies the column by the size of the input first, so its direction gets a large singular value and is kept.

## Combining and evaluating methods

### In which order?

The methods can be combined, and their savings multiply, but so do their risks. A usual order is: first change the architecture, then train, then round.

Distillation into a smaller architecture and structured pruning need training, so they come first. If weights are to be removed at scattered places, this is done before the rounding or together with it, because the scales should fit the remaining weights. Rounding comes last, with scales from data that resemble the use. If the loss is too large, a short training with fake quantization follows, with the unrounded model as the teacher. At the very end the weights are packed in the layout of the runtime, and this file is what gets tested.

Is the order proven to be best? No. A factorial study of small language models ([Nema et al.](https://arxiv.org/abs/2611.00464), preprint, October 2026) found no significant effect of the order among those combinations that worked at all. But removing many weights by magnitude together with NF4 made the models collapse in all 16 cases that they tried. Combinations must be tested as combinations.

### Repair with the labels or with the teacher

In the race at equal bytes, pruning and low rank looked hopeless. This was a race without any training afterwards. Now each compressed model may train for 100 steps, a sixth of the original training. We compare two goals: the correct next tokens (labels), and the probabilities of the original model (teacher). The mask, the ranks and the scales stay fixed.

```python
# Repair after compression: 100 steps, with the labels or with the teacher.
class TwoBits(nn.Module):
    """Trains hidden full weights; the forward pass sees only 2-bit weights."""
    def __init__(self, W, H):
        super().__init__()
        self.weight = nn.Parameter(W.clone())
        self.register_buffer("scale", scales(W, 2, 32))

    def rounded(self):
        G = self.weight.reshape(len(self.weight), -1, 32)
        hard = (G / self.scale).round().clamp(-2, 1) * self.scale
        # Straight-through: use the rounded value, differentiate as if it were G.
        return (G + (hard - G).detach()).reshape(self.weight.shape)

    def forward(self, x):
        return x @ self.rounded().T

class Masked(nn.Module):
    """Keeps the same 16% of the weights and trains only them."""
    def __init__(self, W, H):
        super().__init__()
        W = sparse_gpt(W, H, (3.5 - 1) / 16)
        self.register_buffer("mask", (W != 0).float())
        self.weight = nn.Parameter(W)

    def forward(self, x):
        return x @ (self.weight * self.mask).T

class Factors(nn.Module):
    def __init__(self, W, H):
        super().__init__()
        rank = int(3.5 * W.numel() / (16 * sum(W.shape)))
        U, S, Vt = torch.linalg.svd(low_rank(W, H, rank), full_matrices=False)
        self.A = nn.Parameter(U[:, :rank] * S[:rank].sqrt())
        self.B = nn.Parameter(S[:rank, None].sqrt() * Vt[:rank])

    def forward(self, x):
        return x @ self.B.T @ self.A.T

def squeezed(model, H, kind):
    small = copy.deepcopy(model)
    for name, layer in linear_layers(model).items():
        block = small.blocks[int(name.split(".")[1])]
        setattr(block, name.split(".")[2], kind(layer.weight.detach(), H[name]))
    return small

def repair(small, model, world, use_teacher, seed, steps=100):
    parts = [p for b in small.blocks for p in b.parameters()]
    opt = torch.optim.Adam(parts, lr=1e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        ids = world.batch(48, g)
        logq = F.log_softmax(small(ids[:, :-1]), -1)
        if use_teacher:
            with torch.no_grad():
                logp = F.log_softmax(model(ids[:, :-1]), -1)
            loss = (logp.exp() * (logp - logq)).sum(-1).mean()
        else:
            loss = -logq.gather(-1, ids[:, 1:, None]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
    return small

print(f"{'':10s}{'start':>18s}{'100 steps, labels':>22s}{'100 steps, teacher':>22s}")
for kind in (TwoBits, Masked, Factors):
    rows = []
    for k in range(3):
        (model, world), (H, test) = trained[k], measured[k]
        start = squeezed(model, H, kind)
        row = [compare(model, start, world, test)]
        for use_teacher in (False, True):
            small = repair(copy.deepcopy(start), model, world, use_teacher, 70 + k)
            row.append(compare(model, small, world, test))
        rows.append(row)
    r = torch.tensor(rows)
    text = [f"KL {r[:, i, 1].mean():.4f} rare {100 * r[:, i, -1].mean():3.0f}%"
            for i in range(3)]
    print(f"{kind.__name__:10s}{text[0]:>20s}{text[1]:>22s}{text[2]:>22s}")
```

| Format | At the start | 100 steps with labels | 100 steps with the teacher |
|---|---|---|---|
| 2 bits (2.5 with scales) | KL 0.0477, rare facts 79% | 0.0030, 95% | 0.0011, 95% |
| 16% of the weights (3.5) | 0.3119, 26% | 0.0267, 84% | 0.0256, 85% |
| low rank (3.5) | 0.3665, 20% | 0.0688, 61% | 0.0675, 61% |

(Means over three models.)

A short training repairs a great deal: about twelve times less divergence for the pruned model, five times for the low-rank one, fifteen to forty times for the one with 2 bits. The order of the three formats does not change. The model with 2 bits after the repair is close to GPTQ with 3 bits, and it needs one bit less.

Teacher or labels? For 2 bits the teacher leaves less divergence, which is what it was asked to minimize, but the recall of rare facts is the same within the scatter. For the other two there is hardly a difference. The labels here are perfect and unlimited, since our program can write any number of true sentences. In reality the original training data are often not available, and the teacher can comment on any text. That is the stronger argument for the teacher. The factorial study cited above came to a similar result: most of the recovery came from the additional training and not from the teacher's signal.

### Perplexity is not enough

The usual number for a language model is the **perplexity**, $e$ to the power of the mean loss per token. It is easy to measure and moves smoothly with the damage. But the mean hides three things.

*The tail.* Most tokens of a text are easy, and compression hardly touches them. In our experiment with 2 bits the loss rose by 3%, and a sixth of the rare facts were gone. This was not a special property of our toy. [Hooker et al.](https://arxiv.org/abs/1911.05248) (2019) found the same for images: equal average accuracy, and the losses concentrated on rare and atypical examples. [Singh et al.](https://arxiv.org/abs/2610.04403) (preprint, October 2026) asked 27 strongly rounded language models for definitions of rare words. Small models with about 2.6 bits could still use such words and could no longer explain them, and two models with almost the same change of perplexity (45% and 48%) lost 4% and 44% of their definitions.

*Languages and groups.* [Marchisio et al.](https://arxiv.org/abs/2407.03211) (2024) report that languages with non-Latin scripts suffer most, and that automatic tests hide much of it: for Japanese an average drop of 1.7% in automatic tests stood against 16.0% in the judgement of people.

*Long texts.* A test that scores one token at a time never lets the model stumble over its own mistakes. When it writes a thousand tokens or uses tools in twenty steps, small differences accumulate. [Kennedy and Kennedy](https://arxiv.org/abs/2607.28196) (preprint, 2026) describe low-rank models that passed the usual checks and then invented steps in written procedures. Reasoning models have a problem of their own: after rounding they may think *longer* ([Bao et al.](https://arxiv.org/abs/2609.39801), preprint, 2026). If a step is 20% faster and the answer 30% longer, nothing was gained. So measure the time for a solved task and not the time for a token.

**What to test.** Compare with the original on the same inputs. Include the real tasks with their formats and lengths; writing freely and not only choosing between A and D; rare knowledge and the smaller languages; long contexts, with facts at the beginning; code and arithmetic, where one wrong token spoils all; the calibration of the probabilities (Chapter 11) if somebody uses them; and safety.

### Flips: the same score, other answers

Two models can both have 70% correct answers and disagree on a tenth of the questions. [Dutta et al.](https://arxiv.org/abs/2407.09141) (2024) call an answer that changes from right to wrong or from wrong to right a **flip**. A user who relied on an answer that is now wrong is not consoled by another one that is now right. So report the share of flips beside the accuracy, and a distance such as the KL divergence between the probabilities.

Flips also decide how many questions a test needs. Let $n$ questions be answered by both models. Let $l$ be the number of answers that were lost (right before, wrong now) and $g$ the number that were gained. The difference in accuracy is $(g-l)/n$. Questions with the same result do not appear in it. For each question the difference is −1, 0 or 1, so its variance is $(l+g)/n-((g-l)/n)^2$, and the standard error of the mean is the root of this divided by $\sqrt n$.

With 1,000 questions, 60 lost and 50 gained, the difference is −1.0 points, the variance 0.11 − 0.0001, and the standard error $\sqrt{0.1099/1000}$ = 1.05 points. So the interval reaches from about −3 to +1: nothing is shown. With 15 lost and 5 gained the difference is again −1.0, but the standard error is 0.45, and the interval ends below zero.

An exact test uses only the changed answers. If the compressed model were as good, lost and gained would be equally likely, like the sides of a coin. The **sign test** (here also called McNemar's exact test) asks how probable a division as uneven as the observed one is.

```python
# Is the compressed model worse? Paired answers to the same questions.
import numpy as np
from math import comb

def exact_test(lost, won):
    """Two-sided sign test (McNemar's exact test) on the changed answers."""
    n, k = lost + won, min(lost, won)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)

def interval(lost, won, n):
    """Difference in accuracy, in percentage points, with a 95% interval."""
    d = (won - lost) / n
    se = np.sqrt((lost + won) / n - d**2) / np.sqrt(n)
    return 100 * d, 100 * (d - 1.96 * se), 100 * (d + 1.96 * se)

for n, lost, won in ((1000, 60, 50), (1000, 15, 5), (10_000, 600, 500)):
    d, low, high = interval(lost, won, n)
    print(f"{n:6d} questions, {lost} lost, {won} won: flips "
          f"{100 * (lost + won) / n:.1f}%, difference {d:+.2f} "
          f"[{low:+.2f}, {high:+.2f}], p = {exact_test(lost, won):.3f}")

# How many questions show a true loss of one point? 80% power, 5% level.
def needed(p_lost, p_won):
    d, both = p_lost - p_won, p_lost + p_won
    return (1.96 * np.sqrt(both) + 0.84 * np.sqrt(both - d**2)) ** 2 / d**2

for p_lost, p_won in ((0.015, 0.005), (0.06, 0.05), (0.11, 0.10)):
    print(f"flips {100 * (p_lost + p_won):.0f}%: about {needed(p_lost, p_won):,.0f} "
          f"questions, unpaired at 70% accuracy "
          f"{2 * 0.21 * (1.96 + 0.84) ** 2 / 0.01**2:,.0f}")

rng = np.random.default_rng(453)
n = int(needed(0.06, 0.05))
hits = 0
for _ in range(2000):
    lost, won, _ = rng.multinomial(n, [0.06, 0.05, 0.89])
    d, low, high = interval(lost, won, n)
    hits += high < 0
print(f"simulation with {n} questions: loss detected in {100 * hits / 2000:.0f}%")
```

| Changed answers | Questions needed to detect a true loss of one point | The same without pairing |
|---:|---:|---:|
| 2% | 1,566 | 32,928 |
| 11% | 8,622 | 32,928 |
| 21% | 16,462 | 32,928 |

(With a probability of 80%, at the 5% level. The simulation in the program finds 78% for the middle row.) "Without pairing" means that the two models answer different questions, at 70% accuracy. Using the *same* questions for both models saves a factor of 2 to 20. A test with 100 questions cannot say anything about losses of one point, in any design.

And if ten configurations are tried and the best is chosen on the test set, its score is too good (Chapter 11). Choose on one set and report on another. Quantization has its own randomness as well, from the calibration sample. Repeat it with several samples before believing a difference between two methods.

### Safety and security

Tests of safety are usually made with the original. Do they hold for the compressed model? The findings differ. [Hong et al.](https://arxiv.org/abs/2403.15447) (2024) found that 4-bit quantization kept the trustworthiness of their models and pruning by half did not. A careful audit of December 2026 ([Sagtani and Garg](https://arxiv.org/abs/2612.24159), preprint) with a plan fixed in advance finds effects that depend on the model family: with NF4, one model lost 5 points on a test for social bias and another nothing. Several suspicious differences between groups did not survive the correction for multiple tests. [Agnihotri et al.](https://arxiv.org/abs/2611.27424) (preprint, November 2026) found one model more willing to follow unsafe requests after quantization, and attacks that work only on the rounded model. Nobody can derive the result for your model from this. Test the file that you deploy.

There are two special risks. *A trap that opens with the rounding.* [Egashira et al.](https://arxiv.org/abs/2405.18137) (2024) constructed models that behave well in full precision and badly after a standard quantization. They used that a whole box of real weights is rounded to the same codes: inside this box one can train the bad behaviour away without changing the rounded model. So a model from an unknown source must be tested in the form in which it is used.

*Forgetting that returns.* If a model was trained to forget a text, for example for legal reasons, the changes of the weights are often tiny, and rounding can undo them. [Yuan and Yuan](https://arxiv.org/abs/2611.38614) (preprint, November 2026) name one cause that we know from Chapter 40: with BF16 weights and rounding to nearest, most small updates never arrived.

### What to report

A useful report contains the size of the file and the bits per weight with everything included; time to the first token, time per token and throughput, with the hardware, the version of the runtime, batch sizes and lengths; peak memory with the KV cache; quality on the tasks named above, with intervals and flips against the original; the calibration data; and what was *not* quantized. Give the compression ratio and the speedup as two numbers. They are two different things.

### Practice

**1.** The compressed model has 71.0% and the original 70.8% on 2,000 questions. Your colleague says that compression improved the model. What do you say?

*Solution.* The difference is 4 questions. Even if only 40 answers changed, its standard error is $\sqrt{40}$ = 6.3 questions. The data are compatible with a loss of half a point. Look at the flips and test more.

**2.** After 4-bit quantization the time per token falls from 20 to 14 ms. The average answer of the reasoning model grows from 2,000 to 3,000 tokens, and the accuracy falls from 80% to 75%. Is it faster?

*Solution.* Per answer it needs 42 s instead of 40 s. Per *correct* answer it needs 56 s instead of 50 s. It is slower.

**3.** Which single additional test would you demand if the summary of a compressed model says only "perplexity +0.5%"?

*Solution.* The real task, written freely, with paired answers of both models. If only one number is possible, the task success with its flips says most.

## Deployment

### File formats and runtimes, in short

A compressed model is a file plus a program that can use it. Three things with similar names must be kept apart. An **algorithm**, such as GPTQ or AWQ, finds good codes. A **format** says how codes and scales are stored. A **kernel** multiplies with them. GPTQ can fill many formats, and one format can come from many algorithms.

**GGUF** is the file format of llama.cpp and related programs for personal computers. One file contains the weights, the vocabulary and all settings. Its types have names such as Q4_0: groups of 32 weights with an FP16 scale, 4.5 bits per weight. The "K" types, such as Q4_K, use groups inside larger groups of 256, with scales that are themselves quantized. A name such as Q4_K_M describes a *mixture* of types for different matrices. An *importance matrix* (imatrix) contains sizes of the inputs from calibration texts and lets the rounding respect them.

The documentation of llama.cpp contains a table for Llama 3.1 8B that illustrates several points of this chapter ([opened in December 2026](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md); the hardware is not named there):

| Type | Bits per weight | Size | Reading a prompt, tokens/s | Writing, tokens/s |
|---|---:|---:|---:|---:|
| F16 | 16.00 | 14.96 GiB | 923 | 29 |
| Q8_0 | 8.50 | 7.95 | 865 | 51 |
| Q6_K | 6.56 | 6.14 | 812 | 59 |
| Q4_K_M | 4.89 | 4.58 | 822 | 72 |
| Q2_K | 3.16 | 2.95 | 784 | 80 |

Writing becomes 2.5 times faster with 3.3 times fewer bytes. Reading the prompt does not become faster at all, but a little slower. This is the difference between waiting for the memory and waiting for the arithmetic, in somebody else's numbers. And the step from Q4_K_M to Q2_K brings only 11% more speed.

**Servers.** vLLM and similar systems read models from the Hugging Face hub, in which the weights lie in files called *safetensors* and a configuration names the quantization. Its documentation (December 2026) lists GPTQ, AWQ, bitsandbytes, GGUF and formats of NVIDIA, AMD and Intel, and recommends its companion LLM Compressor for making such files. Support depends on the generation of the GPU: in its table FP8 for weights and activations needs an Ada or Hopper GPU or an AMD GPU, and not the older Ampere. In the other direction, new GPUs drop old formats. An audit of August 2026 ([Chen](https://arxiv.org/abs/2608.11693), preprint) reports that on NVIDIA's Blackwell Ultra (B300) the specified throughput for INT8 is about 30 times lower than for FP8, while on H200 and B200 both are equal. So a W8A8 file that was the best choice on one server can be a bad one on the next.

**Libraries for making such models.** NVIDIA's Model Optimizer covers quantization, pruning and distillation for its own runtimes. torchao does the same for PyTorch; its authors announced that new development moves into PyTorch itself and into the projects that use it, and vLLM marks its support for torchao files as deprecated. bitsandbytes provides the NF4 of QLoRA and 8-bit layers. All these statements are from the documents of December 2026 and will age. Look at the present version before you decide.

### Phones and small devices

On a phone the memory for a model is a few gigabytes shared with everything else, the bandwidth is a tenth or less of that of a server GPU, and heat limits every longer calculation (Chapter 87). So decoding is limited by reading, and few bits per weight pay directly.

The special units for neural networks (NPU, neural processing unit) are strict. Many accept only fixed shapes, 8-bit activations with static scales, and certain operations. An operation that is missing is sent to the CPU, and the copying can cost more than everything else. So the first question is not "which method?" but "which formats does this unit execute?" ExecuTorch, PyTorch's runtime for devices, therefore lets every hardware backend bring its own quantizer, which knows the allowed combinations ([documentation](https://github.com/pytorch/executorch/blob/main/docs/source/quantization-overview.md)).

On a microcontroller with a few hundred kilobytes there may be no floating-point unit. Then everything is calculated in whole numbers as in our integer layer, and the peak size of the activations is as important as that of the weights.

Test on the device, with the final file, after it has become warm. The numbers of the converted model can differ from those of PyTorch even without quantization, because operations are combined or rounded in another way.

An interview study with 30 engineers who make models for devices ([Hohman et al.](https://arxiv.org/abs/2310.04621), 2023) describes how much of this work is experience: measure early on the device, before the model is finished, and fix a budget for size and time at the beginning.

### A procedure to choose a method

*First, name the goal and the limit.* "The model must answer within 300 ms on this phone and use less than 2 GB" is a goal. "Make it smaller" is not. Measure the original: is the time spent on reading or on arithmetic, or somewhere else, for example in the tokenizer or the network?

*Second, take what is almost free.* Weights and activations in FP8 or INT8, if the hardware has fast units for it. For language models on a single GPU or a computer, weights in 4 bits with small groups and an existing good method. This needs an afternoon.

*Third, measure quality on the real task,* paired with the original, before trying anything more complicated. Often one is done here.

*Fourth, if the quality is too low,* look for the place of the damage. Round one layer at a time. Give sensitive matrices more bits. Use smaller groups. Check the calibration data and the chat template. Look for outliers in the activations and use scaling or rotation. Then use training with rounding, with the original as teacher.

*Fifth, if it is still too large or too slow,* fewer bits will not help, or the limit is arithmetic. Then change the architecture: a smaller model from the same family is the first candidate, because somebody else has already trained it. Then structured pruning with distillation, or distillation into an own student.

*Sixth, test the final file on the final device,* and keep the original and the whole recipe. A new version of the model needs all of it again.

| Situation | Reasonable first choice | Because |
|---|---|---|
| One user, a computer or phone | 4-bit weights in small groups | reading is the limit |
| Server with many parallel requests | FP8 for weights and activations | arithmetic is the limit |
| Newest GPUs with FP4 units, large load | NVFP4 for both, with a short QAD | arithmetic in 4 bits is faster still |
| Model does not fit by a factor of 8 | smaller model or distillation; 2 bits with training as an alternative | simple rounding afterwards loses too much at 2 bits |
| Microcontroller | 8-bit integers, static scales, QAT | no floating-point unit |
| Narrow task, much traffic | distillation into a small special model | most of the large model is not needed |

The table is an orientation from the arguments of this chapter and no measured result.

**A test of your own understanding:** "You quantized a model to INT8 and lost four points of accuracy. How do you find out why?" *(This question appears in an [article on interviews for on-device work](https://www.techinterview.org/post/3233477226/on-device-ai-inference-interview-questions/) of August 2026, which does not claim that candidates reported it.)* First make sure that the comparison is fair: the same preprocessing, the same questions, the unquantized model in the same runtime. If this already loses points, the conversion is guilty and not the rounding. Then quantize only the weights, and only the activations. Usually the activations are the cause. Compare the outputs of each layer with the original, as a signal-to-noise ratio, and find the first layer where it falls sharply. Look at its histogram: outliers, a static range from unsuitable calibration data, one scale for channels of very different size, or a symmetric grid for numbers on one side. Repair this layer, by a finer scale, a better range, or 16 bits, and measure again.

## Implementation laboratory

The program contains compact versions of the main calculations in PyTorch: the gradient of distillation and its factor, the 2-bit grid with its special cases, the signal-to-noise ratio against the formula, GPTQ against rounding to nearest, SmoothQuant, pruning by magnitude and Wanda, and the truncated decomposition.

```python
import torch, torch.nn.functional as F, math
torch.manual_seed(0); torch.set_default_dtype(torch.float64)

# 1. Distillation gradient: d KL(p_T || p_S) / d z_S = (p_S - p_T) / tau, and its magnitude scales as 1/tau^2.
zT, zS = torch.randn(10) * 3, (torch.randn(10) * 3).requires_grad_()
for tau in (1.0, 4.0, 16.0):
    kl = F.kl_div(F.log_softmax(zS / tau, -1), F.softmax(zT / tau, -1), reduction="sum")
    g, = torch.autograd.grad(kl, zS)
    analytic = (F.softmax(zS / tau, -1) - F.softmax(zT / tau, -1)) / tau
    print(f"tau={tau:4.0f}: autograd vs analytic {(g - analytic).abs().max().item():.1e}; |grad| * tau^2 = {g.norm().item() * tau ** 2:.3f}")

# Finite differences on the temperature-scaled objective and shift invariance.
def soft_loss(student, teacher, temperature):
    return temperature**2 * F.kl_div(F.log_softmax(student / temperature, -1),
                                      F.softmax(teacher / temperature, -1),
                                      reduction="sum")

direction = torch.linspace(-1, 1, len(zS))
step = 1e-5
for tau in (1.0, 4.0, 16.0):
    loss = soft_loss(zS, zT, tau)
    grad, = torch.autograd.grad(loss, zS)
    difference = (soft_loss(zS + step * direction, zT, tau)
                  - soft_loss(zS - step * direction, zT, tau)) / (2 * step)
    torch.testing.assert_close(difference, grad @ direction, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(soft_loss(zS + 7, zT - 13, tau), loss)

# Fit one affine range in float64 using the tie rule stated in the chapter.
def encode_u2(calibration, inputs):
    lo = min(0.0, calibration.min().item())
    hi = max(0.0, calibration.max().item())
    scale = (hi - lo) / 3 if hi != lo else 1.0
    zero_point = round(-lo / scale)
    codes = ((inputs / scale).round() + zero_point).clamp(0, 3).to(torch.int64)
    return codes, scale, zero_point

zeros = torch.zeros(4)
codes, scale, zero_point = encode_u2(zeros, zeros)
torch.testing.assert_close((codes - zero_point) * scale, zeros)
constant = torch.full((4,), 2.)
codes, scale, zero_point = encode_u2(constant, torch.tensor([0., 2.]))
torch.testing.assert_close((codes - zero_point) * scale, torch.tensor([0., 2.]))
codes, scale, zero_point = encode_u2(torch.tensor([-.5, 1.]),
                                      torch.tensor([-3., -.25, 0., .25, .75, 4.]))
assert codes.tolist() == [0, 1, 1, 1, 3, 3]
assert (scale, zero_point) == (.5, 1)
activation = torch.tensor([2, 0]) - 1
weight = torch.tensor([3, 2]) - 2
assert .5 * .25 * (activation @ weight).item() == .125
print("Distillation finite differences and affine quantization boundary cases passed.")

# 2. SQNR of a Gaussian vs bits: measured with MSE-optimal clipping vs 6.02 b + 10 log10(3 sigma^2 / beta^2).
x = torch.randn(1_000_000)
def quant_sym(x, beta, b):
    # This even-level grid uses both endpoints; zero is halfway between two levels.
    max_code = 2 ** b - 1
    step = 2 * beta / max_code
    code = ((x + beta) / step).round().clamp(0, max_code)
    return code * step - beta


fixture = torch.tensor([-4.0, -3.0, -2.0, 0.0, 3.0, 4.0], dtype=torch.float64)
torch.testing.assert_close(quant_sym(fixture, beta=3.0, b=2),
                           torch.tensor([-3.0, -3.0, -3.0, 1.0, 3.0, 3.0], dtype=fixture.dtype))

for b in (4, 6, 8):
    best = min((((x - quant_sym(x, beta, b)) ** 2).mean().item(), beta) for beta in torch.linspace(1.5, 6, 46).tolist())
    mse, beta = best
    print(f"b={b}: best range +/-{beta:.2f} sigma, SQNR {10 * math.log10(1 / mse):.2f} dB; "
          f"uniform-noise formula at that range {6.02 * b + 10 * math.log10(3 / beta ** 2):.2f} dB")

# 3. GPTQ vs round-to-nearest (RTN), 3-bit per-row symmetric weights, correlated calibration inputs.
d_in, d_out, n = 256, 128, 4096
A = torch.randn(d_in, d_in) / math.sqrt(d_in); Xcal = (A @ torch.randn(d_in, n)) * torch.linspace(0.2, 3, d_in)[:, None]
Xtest = (A @ torch.randn(d_in, n)) * torch.linspace(0.2, 3, d_in)[:, None]
W = torch.randn(d_out, d_in) / math.sqrt(d_in)
bits = 3; qmax = 2 ** (bits - 1) - 1
def positive_scale(amax, max_code):
    return torch.where(amax > 0, amax / max_code, torch.ones_like(amax))


scale = positive_scale(W.abs().amax(dim=1, keepdim=True), qmax)
rtn = lambda w, s: (w / s).round().clamp(-qmax, qmax) * s
W_rtn = rtn(W, scale)
def gptq(W, X, scale, damp=0.01):
    H = X @ X.T; H += damp * H.diag().mean() * torch.eye(H.shape[0])
    U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)  # rows of chol(H^-1)
    W = W.clone(); Q = torch.zeros_like(W)
    for i in range(W.shape[1]):
        q = rtn(W[:, i:i + 1], scale)[:, 0]; Q[:, i] = q
        err = (W[:, i] - q) / U[i, i]
        W[:, i:] -= err[:, None] * U[i, i:][None, :]          # OBS compensation of the not-yet-quantized columns
    return Q
W_gptq = gptq(W, Xcal, scale)
rel = lambda Wq, X: ((W - Wq) @ X).norm().item() / (W @ X).norm().item()
print(f"3-bit relative output error on held-out inputs: RTN {rel(W_rtn, Xtest):.4f}, GPTQ {rel(W_gptq, Xtest):.4f}")

# 4. Activation outliers: per-tensor INT8 activations with and without SmoothQuant.
T = 512
Xa = torch.randn(T, d_in); Xa[:, :4] *= 60                                   # four outlier channels
Wl = torch.randn(d_in, d_out) / math.sqrt(d_in)
def q8_tensor(t):
    scale = positive_scale(t.abs().amax(), 127)
    return (t / scale).round().clamp(-127, 127) * scale


def q8_cols(t):
    scale = positive_scale(t.abs().amax(dim=0, keepdim=True), 127)
    return (t / scale).round().clamp(-127, 127) * scale


zeros = torch.zeros(3, 2)
torch.testing.assert_close(q8_tensor(zeros), zeros)
zero_and_constant = torch.tensor([[0.0, 2.0], [0.0, 2.0], [0.0, 2.0]])
torch.testing.assert_close(q8_cols(zero_and_constant), zero_and_constant)

ref = Xa @ Wl
naive = q8_tensor(Xa) @ q8_cols(Wl)
sm = Xa.abs().max(0).values ** 0.5 / Wl.abs().max(1).values ** 0.5            # alpha = 0.5
smooth = q8_tensor(Xa / sm) @ q8_cols(Wl * sm[:, None])
err = lambda Y: ((Y - ref).norm() / ref.norm()).item()
print(f"W8A8 relative error: per-tensor activations {err(naive):.4f}, with SmoothQuant {err(smooth):.4f}")

# 5. 50% pruning: magnitude vs Wanda (|W| * ||x_j||) on inputs with outlier features.
Xp = torch.randn(n, d_in); Xp[:, :8] *= 20
Wp = torch.randn(d_out, d_in) / math.sqrt(d_in)
def prune(score):
    k = d_in // 2; idx = score.argsort(1)[:, :k]; M = torch.ones_like(Wp); M.scatter_(1, idx, 0.); return Wp * M
for name, score in (("magnitude", Wp.abs()), ("Wanda", Wp.abs() * Xp.norm(dim=0)[None, :])):
    Wq = prune(score); print(f"{name:9s} 50% pruning: relative output error {((Xp @ (Wp - Wq).T).norm() / (Xp @ Wp.T).norm()).item():.4f}")

# 6. Eckart-Young: truncated SVD error equals the tail singular values.
M_ = torch.randn(200, 150); U, S, Vh = torch.linalg.svd(M_, full_matrices=False); r = 40
print(f"rank-{r} SVD error {(M_ - U[:, :r] @ torch.diag(S[:r]) @ Vh[:r]).norm():.6f} vs sqrt(sum tail sigma^2) {S[r:].pow(2).sum().sqrt():.6f}")
```

**Measured results.** The gradients by automatic differentiation and by the formula agreed to $10^{-16}$. The size of the gradient times $\tau^2$ was 1.115, 1.112 and 1.026 for the temperatures 1, 4 and 16: nearly constant, as the factor promises.

For normal data the best clipping range grew with the bits: ±2.5 standard deviations at 4 bits, ±3.3 at 6 and ±3.9 at 8. The measured signal-to-noise ratios were 19.4, 29.8 and 40.6 dB, against 20.9, 30.5 and 41.1 dB from the formula at the same range. The formula leaves out clipping and uses $2^b$ instead of $2^b-1$ steps, so it is too optimistic, most of all at 4 bits. Two more bits brought 10 to 11 dB and not 12, because the best range also becomes wider.

With 3 bits per weight and correlated inputs, GPTQ reduced the relative output error on new inputs from 0.293 to 0.256, by 13%. The gain depends on the correlation of the inputs. With four activation channels 60 times larger than the rest, 8-bit weights and activations had an error of 0.066, and SmoothQuant reduced it to 0.012. With eight large inputs, removing half of the weights by magnitude gave an error of 0.261, and Wanda 0.074. The error of the truncated decomposition was equal to the discarded singular values to six decimals.

### Research state, 2024–2026

Where does the field stand at the end of 2026? The following summary rests on abstracts and documents. Many works of 2026 are preprints without review, and we repeated none of them.

**Rounding afterwards** combines three ideas that we derived: rotations or scalings against outliers, rounding with error compensation, and codes for groups of weights at 2 bits. New work optimizes them together instead of one after the other. [Toftrup et al.](https://arxiv.org/abs/2610.40345) (October) choose ranges, transformations and rounding with one goal, the change of the final output. [Prutianova et al.](https://arxiv.org/abs/2610.41822) (October) train vector codes with a straight-through estimator and report a loss of 1% on question answering for a 70-billion model with 2 bits.

**Formats of the hardware** now lead the methods. For NVFP4 and MXFP4, codes and scales must be legal in the format, and one cannot optimize a real scale and round it afterwards; [Gu et al.](https://arxiv.org/abs/2612.04850) (December) search directly among the allowed values. [Kurz et al.](https://arxiv.org/abs/2611.39201) (November) build one file whose 8-bit weights contain the 4-bit weights, so that a server can change the precision for each request, for example for prefill and decoding.

**Distillation** of language models is now mostly on-policy, and it is the usual repair after rounding to 4 bits and below. **Pruning** of single weights has lost ground for language models, as in our experiment, while the removal of layers, neurons and experts with training is used in practice.

**New kinds of models bring new questions.** In looped models, which apply the same layers several times, a rounding error enters again in every round. For pruning such models, [Nain et al.](https://arxiv.org/abs/2612.20448) (December) find that leaving out complete rounds costs much less than leaving out layers within rounds.

Open questions are: how to predict from the original model and the task what compression will destroy, without testing everything; how rounding changes long chains of thought and the use of tools; and whether the laws for precision, fitted on small models, hold for the most heavily trained ones.

## Interview questions with model answers

**"Why multiply the distillation loss by $\tau^2$?"** The gradient of the softened KL with respect to a student logit is $(p^S-p^T)/\tau$. One factor $1/\tau$ is visible, and a second is hidden, because at high temperature both distributions are nearly uniform and their difference also shrinks like $1/\tau$. Multiplying by $\tau^2$ keeps the size of this term independent of the temperature relative to the loss on the labels. If the soft term is the only one and the optimizer is Adam, the factor changes nothing.

**"Derive the GPTQ/OBS update."** Minimize $\frac12\delta^\top H\delta$ under the condition that one coordinate changes by a given amount, $\delta_q=e$. A Lagrange multiplier gives $`\delta=\frac{e}{[H^{-1}]_{qq}}H^{-1}e_q`$, with the loss $`e^2/(2[H^{-1}]_{qq})`$. Here $e$ is the new value minus the old one and $H=2XX^\top$ comes from the calibration inputs. GPTQ repeats this column by column and changes only the columns that are not yet rounded.

**"Why are LLM activations hard to quantize, and what does SmoothQuant do?"** A few channels are 10 to 100 times larger than the others for nearly all tokens. One scale for the tensor or the token must cover them, and the rest is rounded to a few steps. SmoothQuant divides each channel of the activations by $s_j$ and multiplies the matching weights by $s_j$. The product stays exactly the same, and the difficulty moves into the weights, which tolerate it better since they have a scale per output.

**"Is a 4-bit model four times faster?"** No. It reads about 3.5 times fewer bytes, scales included. That helps if reading is the limit, as in decoding with small batches. Unpacking costs instructions. With large batches or in prefill the arithmetic is the limit, and the gain disappears or becomes a loss. Measure with the real kernels.

**"Magnitude pruning versus Wanda?"** Magnitude looks only at the weight. Wanda multiplies by the size of the input, so a small weight at a large input stays. Its square is the damage of the layer output under a diagonal Hessian. Neither repairs the other weights; SparseGPT does.

**"When is 50% unstructured sparsity faster?"** On GPUs practically never with general formats; in our measurement they began to pay between 90% and 98% zeros. The exception is the pattern 2:4 with the special matrix units, up to twice as fast in the product at large batches. Stored in a sparse format, it does save memory.

**"Explain quantization-aware training and knowledge distillation: purpose, mechanism, pitfalls, and how you would check that they helped a production model."** *(Reported: Waymo, technical screen, PracHub, November 2025, in our wording.)* QAT rounds in the forward pass and passes the gradient through as if there were no rounding, so that the weights learn to tolerate the grid. It is needed for few bits and for activations in integers. Pitfalls: a fake quantizer that does not match the runtime, weights that jump between two grid points, statistics of batch normalization. Distillation trains a small model on the output distribution of a large one. Pitfalls: a teacher that has memorized the training data, its errors, and a missing baseline. For both I would compare with the same model trained equally long without the method, on the same questions, report changed answers with an interval, and measure latency with the final file on the final hardware.

**"You must serve a 70B model on one GPU with 80 GB. What is your plan?"** *(A similar question stands in an [article on inference interviews](https://www.techinterview.org/post/3233477292/gptq-awq-fp8-llm-inference-interview/) of August 2026, which does not claim that it was reported.)* 16 bits need 140 GB, 8 bits 70 GB, which leaves almost nothing for the cache. 4-bit weights with small groups need about 39 GB. Then about 35 GB remain for the cache and the runtime. I would take a tested method, calibrate it with data like ours, and compare paired answers on our tasks with the original on several GPUs. Then I would measure latency at the expected load. If many requests run in parallel, two GPUs with FP8 may be cheaper per token.

**"Your quantized model passes the perplexity check but fails on code. Why?"** Perplexity is a mean over tokens, and most tokens are easy. In code one wrong token spoils the program, and errors add up over a long answer. Perhaps the calibration texts contained no code. I would look at the flips on the code tasks, round one layer at a time to find the sensitive ones, give them more bits, and calibrate with code.

**"Forward or reverse KL for distilling a language model?"** Forward averages over the teacher's distribution and punishes missing mass, so the student covers everything. Reverse averages over the student's and punishes answers that the teacher would not give, so it commits. For a weak student that writes text, reverse often gives better samples. More important is usually on whose texts the loss is calculated: training on the student's own texts teaches it to recover from its own errors.

## Hard interview questions with worked answers

As in Chapter 1, each answer gives what a strong candidate would say and the follow-ups. Compression questions combine three things: numerical analysis (how large is the error?), optimization (what should the small model match?) and hardware (which saving becomes a speedup?). A program at the end checks the numbers of Q1, Q2, Q3 and Q6.

**Q1 (math). "What is the error of uniform $b$-bit quantization, and how does it scale with $b$?"**

A uniform quantizer with step $\Delta$ sends each value to the nearest grid point. If the values spread over many steps, the error is about uniform between $-\Delta/2$ and $\Delta/2$, with mean zero and variance $\Delta^2/12$. For a range from $-R$ to $R$ covered by $2^b$ levels, $\Delta=2R/2^b$. Each further bit halves $\Delta$ and quarters the variance, which is 6.02 dB.

The range is the crux. For normally distributed weights, cutting the range at a few standard deviations makes the step finer for most values and costs large errors for a few. The best point depends on $b$: about 2.5 standard deviations for 4 bits and 4 for 8 bits. One outlier that forces $R$ to be large increases the error of every other value that shares its scale. That is why the granularity of the scales matters so much.

*Follow-up: when is this variance wrong?* With clipping, with 1 to 3 bits, and for values that already lie on a few points.

**Q2 (depth). "Per-tensor, per-channel, or per-group scales: what is the trade-off?"**

With one scale for the matrix, its largest entry sets the step for all. One scale per output row adapts to rows of different size and costs almost nothing in time, because it can be multiplied to the finished output. One scale for each group of, say, 128 neighbours limits the influence of an outlier further. This is common for 4-bit weights, costs 16/128 = 0.125 bits per weight, and must be applied inside the loop.

In the program a normal matrix of 64 × 512 gets one row that is 20 times larger and a few entries of 40. With 4 bits and one scale, almost every ordinary weight becomes zero: the error is 1.00, as large as the weights. With a scale per row it is 0.18, with groups of 128 it is 0.17.

Activations are harder. A scale per token is cheap and can be calculated at run time. But the outliers of language models sit in certain channels of *every* token, so it does not isolate them, and a scale per channel cannot be moved out of the sum.

*Follow-up: how then?* By the transformations of Q3 and Q10.

**Q3 (math). "Explain the equivalence transform behind SmoothQuant and AWQ."**

For $Y=XW$, dividing the channel $j$ of $X$ by $s_j$ and multiplying the row $j$ of $W$ by $s_j$ changes nothing: $Y=(X\mathrm{diag}(s)^{-1})(\mathrm{diag}(s)W)$. What changes is which numbers get rounded.

SmoothQuant chooses $s_j=\max\vert X_j\vert^\alpha/\max\vert W_j\vert^{1-\alpha}$ with $\alpha\approx0.5$. It shrinks outliers of the activations and lets the weights grow, so that both can be stored in 8 bits. AWQ quantizes only weights. It enlarges the weights at large inputs so that they are rounded more finely relative to their size, and searches the strength by the output error on calibration data. In both cases the division of $X$ is included in the layer before and costs nothing.

The program confirms that the transform is exact. With one channel 50 times larger, the error of 8-bit weights and activations falls from $`5.2\%`$ to $`1.2\%`$.

*Follow-up: why not always stretch strongly?* The stretched weights become the largest of their group and make the step coarser for all others.

**Q4 (depth). "How does quantization-aware training learn through rounding, and when is it worth the cost?"**

The forward pass rounds and decodes. The backward pass treats the rounding as the identity inside the range (Chapter 2, Q11). A hidden weight in full precision adds up small steps, until its rounded value moves. Learned step size quantization also trains the scale: its derivative is round(x/s) − x/s inside the range and the end code outside.

QAT recovers much of the loss at 2 to 4 bits, and helps small or sensitive models. It needs a training pipeline, data and computing like a fine-tuning. For language models in 8 bits, and for 4-bit weights, methods without training with a few hundred texts are usually enough. For 4-bit activations or 2-bit weights a short training with the original model as the teacher has become common.

*Follow-up: how do you make the comparison fair?* Give the full-precision model the same number of additional steps. In our experiment this alone improved it by 0.78 points.

**Q5 (depth). "Distilling a large language model into a small one: forward KL, reverse KL, or on-policy distillation?"**

Word-level distillation uses given texts and minimizes at each position the forward KL from the teacher to the student. The student must give mass to everything that the teacher finds plausible. A small student may then mix several good answers into a bad one. Reverse KL, on the student's own samples, lets it concentrate; MiniLLM (Gu et al., 2023) reports better texts with it. (It is the same choice as in variational inference, Chapter 3, Q2.)

On-policy distillation (Agarwal et al., 2023) answers another question: whose prefixes? The student writes, the teacher judges each position. The student meets its own errors in training.

Sequence-level distillation, fine-tuning on answers of the teacher, is the simplest. It needs no logits and no common vocabulary, and the first distilled reasoning models used it (Chapter 36, Q7).

*Follow-up: what if I have only an API that returns text?* Then sequence-level distillation is what remains, and the terms of the provider must allow it.

**Q6 (depth). "What does 2:4 structured sparsity buy on GPUs, and why does unstructured sparsity usually not?"**

The matrix units of Ampere and later GPUs accept matrices with at most two nonzeros in every group of four neighbours. They store two values and two 2-bit positions. This halves the multiplications and, for 16-bit weights, reduces the bytes to 56%. The product becomes up to two times faster; we measured 1.7 to 2 times for large batches on an RTX 3090 and nothing for a single input. Whole networks gain less, since the other operations stay.

Scattered zeros need indices and irregular access. With half of the weights gone, the general sparse product was eight times *slower* than the dense one in our measurement. The pattern 2:4 costs more quality than free zeros of the same number, so one fine-tunes afterwards or uses SparseGPT.

*Follow-up: 2:4 sparsity or 8 bits?* Both save about half. INT8 or FP8 usually costs less quality and has wider support.

**Q7 (breadth). "What is the lottery ticket hypothesis, and what has held up?"**

Frankle and Carbin (2018) found in dense networks small subnetworks that reach the accuracy of the full one if they are trained alone *from the same initial values*: train, remove the smallest weights, set the rest back, train again. With a new random start the same mask does worse. For larger networks, going back to the start fails, and going back to an early point of the training works (Frankle et al., 2019). This is linked to the moment after which the training is stable against the noise of the batches.

The practical use is small, since finding the ticket needs the training of the dense network. The scientific value is the evidence that many weights help the optimization more than they are needed for the final function.

*Follow-up: does it save training time?* Not by itself. Only if tickets could be found before the training or transferred between tasks.

**Q8 (stats). "How much calibration data does post-training quantization need, and does its domain matter?"**

The usual amount is about 128 pieces of 2,048 tokens. The data estimate second-order statistics of the inputs of each layer. A layer with 4,096 inputs has a matrix with about 8 million different entries, but each piece gives 2,048 vectors, so 262,000 in all, 64 for each dimension. That is enough for a stable inverse with a little damping.

The kind of data matters more than the amount if the bits are few and the method has much freedom. Inputs that never occurred in the sample are not protected. GPTQ changes every weight and can fit accidents of the sample; AWQ chooses one number per layer and can hardly do so. Evaluate on the tasks of the application, because perplexity on general text hides losses in arithmetic or long contexts.

*Follow-up: how would you test whether your sample is large enough?* Quantize with three different samples and compare the scatter of the task results with the loss itself.

**Q9 (math). "What does GPTQ compute, geometrically, and how large can its error be?"**

For one row it minimizes $(w-q)^\top H(w-q)$ over grid points $q$. With $H=R^\top R$, $R$ upper triangular, this asks for the point $Rq$ of a skewed lattice that is nearest to $Rw$. Rounding the coordinates from last to first, each after correcting for the errors already made, is Babai's nearest-plane algorithm, and the correction is the OBS update.

Without clipping, the error is $s^2\sum_iR_{ii}^2f_i^2\le\frac{s^2}{4}\sum_iR_{ii}^2$ with rounding errors $f_i$ of at most half a step. If they are uniform, its mean is $\frac{s^2}{12}\sum_iR_{ii}^2$, against $\frac{s^2}{12}\mathrm{tr}H$ for rounding to nearest. In the laboratory the two algorithms agreed on 200 of 200 rows, the errors were 0.01269 and 0.04343 against predictions of 0.01284 and 0.04335, and the bound was never exceeded.

So calculate the ratio $\sum_iR_{ii}^2/\mathrm{tr}H$ before expecting a gain from GPTQ. It depends on the order of the columns.

*Follow-up: when is the bound useless?* When weights are clipped, since then the residual can be larger than half a step.

**Q10 (depth). "Why do rotation methods make 4-bit activations possible, and what must hold for them to be exact?"**

A random-sign Hadamard rotation makes each new coordinate a sum of many terms with random signs. By Hoeffding's inequality and a union bound, the ratio of maximum to RMS is at most $\sqrt{2\ln(2n/\delta)}$ with probability $1-\delta$, about 5.2 for $n=4096$, however concentrated the vector was. In the laboratory the ratio fell from 37.3 to 3.27 and the error of 4-bit activations from 0.486 to 0.125.

It is exact if the rotation is undone in the weights, $`xW=(xQ)(Q^\top W)`$, and if everything in between commutes with it. RMSNorm without its learned factors does, because rotations keep lengths. LayerNorm subtracts a mean and does not, so it is rewritten first. Rotations that cannot be moved into weights are calculated at run time.

*Follow-up: does a rotation also help the rounding of weights?* Only with care. If the inputs have outliers, a rotated matrix that is rounded to nearest spreads its error over all inputs, including the huge ones. In our experiment the result was thirty times worse; with GPTQ it was repaired.

**Q11 (stats). "Why does distilling from a teacher's probabilities help even when the student has the same architecture as the teacher?"**

If the labels are noisy draws, the loss with the true probabilities is the conditional mean of the loss with labels. It has the same expected value and less variance, by the law of total variance. In the laboratory a student trained on 200 examples had an excess risk of 0.1370 with labels, 0.0084 with a noisy teacher and 0.0007 with the true probabilities, and the variance of the single loss fell from 0.433 to 0.138.

The benefit depends on how well the teacher estimates the true probabilities (Menon et al.). A teacher that has memorized the same data gives back the labels, and in our experiment with digits it did not help at all. Students often do not match their teachers even when they could (Stanton et al.).

*Follow-up: what else can the teacher contribute there?* Targets for unlabelled inputs. This was the effect that we did measure.

**Q12 (math). "You have an average of 4 bits for a network whose layers have different sensitivity. How do you distribute them?"**

Model the damage of layer $l$ as $n_lc_l4^{-b_l}$. With a Lagrange multiplier for the total number of bits, $c_l4^{-b_l}$ must be equal for all layers. So $b_l=4+\frac12\log_2(c_l/\bar c)$ with the geometric mean $\bar c$, weighted by the sizes. If two layers of equal size have sensitivities 16 and 1, the geometric mean is 4, and they get 5 and 3 bits. The total damage is then proportional to 16/1024 + 1/64 = 0.031, against 17/256 = 0.066 with 4 bits for both.

In practice the damages are measured for each layer and bit width, and a greedy search or a small integer program chooses. The final result is measured again, because damages do not simply add up.

*Follow-up: what does the hardware say?* It may not have a fast path for 3 or 5 bits. Then the choice is only between the formats that it knows.

**Q13 (systems). "INT8 weights with BF16 arithmetic made our server slower, in prefill and in decoding. How can this be, and what would you change?"**

The weights are half as large, so it cannot be the reading. With many parallel requests the arithmetic is the limit in both phases. The kernel converts each weight to BF16 before the multiplication, and this work is added to unchanged arithmetic. The numbers that torchao publishes for Llama-3.1-8B on an H100 show such a case: 0.91 and 0.65 of the original throughput.

I would first check with a profile that the matrix products are the slow part. Then I would use a format in which the multiplication itself is faster, FP8 for weights and activations. If the reason for INT8 was memory, I would ask whether more memory for the cache, and so more parallel requests, outweighs the slower kernel.

*Follow-up: and for a single user?* There the weight-only format should win, because reading is the limit.

**Q14 (stats). "The quantized model scores 0.8 points lower on 1,200 questions. 54 answers were lost and 44 gained. Is it worse?"**

The difference is −10/1200 = −0.83 points. The variance per question is about 98/1200 = 0.0817, so the standard error is $\sqrt{0.0817/1200}$ = 0.83 points. The interval reaches from −2.5 to +0.8. This does not show a loss, and it does not exclude one of two points either.

But 98 of 1,200 answers changed, 8%. For a user this is a different model. I would look at the changed questions for a pattern, and add questions. To detect a true loss of 0.83 points at this rate of flips with 80% power, one needs about $(1.96+0.84)^2\cdot0.0817/0.0083^2\approx9{,}300$ questions.

*Follow-up: can you save questions?* Compare probabilities instead of right and wrong. They change continuously and carry more information per question.

**Q15 (design). "Compress a 7B assistant so that it runs on a phone with 6 GB for apps and 50 GB/s of bandwidth."**

In 4.5 bits it needs 3.9 GB, plus the cache. This may fit, but the system will often remove it from the memory. The bound for writing is 50/3.9 = 13 tokens per second before heat, which is slow. So a smaller model is the first question: 3 billion weights at 4.5 bits are 1.7 GB, with a bound of 30 tokens per second.

I would take the 3B model of the same family or make one by pruning and distillation, distil it on the tasks of the app with texts that the student writes, and finish with training in the format that the phone's unit supports. Then I would compare with the 7B model on paired tasks: rare languages, long contexts, refusals. If a quality gap remains for hard questions, send these to a server, if the user agrees.

*Follow-up: why not 2 bits for the 7B model?* It would have about the same size as the 3B model with 4 bits. Simple rounding afterwards loses too much there. With a training it is a real alternative, if the unit of the phone can read the format at all.

**Q16 (depth). "Your 4-bit student was trained with fake quantization to 71%, and the exported file has 66%. What went wrong?"**

The fake quantizer and the runtime do not calculate the same. I would compare one layer: the same input, the codes from training and from the file, then the output. Typical causes: another group size or axis for the scales; symmetric in one place and asymmetric in the other; ties rounded differently; scales stored in FP16 while the training used FP32; activations per tensor instead of per token; layers that the runtime also quantizes but the training did not, such as the output matrix; batch normalization merged into the convolution only at export; or a runtime that silently uses another kernel. The first difference in the chain of layers is the one to repair.

*Follow-up: how do you prevent it?* A test that exports a small model at the beginning of the project and compares its outputs, before anybody trains for days.

```python
# Checks for the interview answers of this section.
import numpy as np
rng = np.random.default_rng(0)

# Q1: uniform quantization error variance and 6 dB per bit.
x = rng.uniform(-1, 1, 1_000_000)
for b in (4, 6, 8):
    D = 2 / 2 ** b; xq = np.clip(np.round(x / D) * D, -1, 1); err = xq - x
    print(f"Q1 b={b}: error variance {err.var():.3e}, Delta^2/12 {D ** 2 / 12:.3e}, SQNR {10 * np.log10(x.var() / err.var()):.2f} dB")

# Q2: per-tensor vs per-row vs per-group 4-bit quantization of a matrix with an outlier row and outlier entries.
W = rng.standard_normal((64, 512)); W[3] *= 20; W[10, ::97] = 40
def quant(M, axis_groups):
    out = np.empty_like(M)
    for idx in axis_groups(M):
        amax = np.abs(M[idx]).max()
        scale = amax / 7 if amax > 0 else 1.0
        out[idx] = np.clip(np.round(M[idx] / scale), -7, 7) * scale
    return out
per_tensor = lambda M: [np.s_[:, :]]
per_row = lambda M: [np.s_[i, :] for i in range(M.shape[0])]
per_group = lambda M: [np.s_[i, j:j + 128] for i in range(M.shape[0]) for j in range(0, M.shape[1], 128)]
normal = np.ones(W.shape, bool); normal[3] = False; normal[10, ::97] = False
for name, g in (("per-tensor", per_tensor), ("per-row", per_row), ("per-group-128", per_group)):
    e = quant(W, g) - W; print(f"Q2 {name:14s}: RMS error on ordinary weights {np.sqrt((e[normal] ** 2).mean()):.4f}")

# Q3: the scaling transform is exact; with activation outliers it reduces 8-bit quantization error.
X = rng.standard_normal((256, 64)); X[:, 5] *= 50; Wl = rng.standard_normal((64, 32)); Y = X @ Wl
def q8(M):
    s = np.abs(M).max() / 127; return np.round(M / s) * s
alpha = 0.5; s = np.abs(X).max(0) ** alpha / np.abs(Wl).max(1) ** (1 - alpha)
Xs, Ws = X / s, Wl * s[:, None]
print("Q3 transform exactness:", np.abs(Xs @ Ws - Y).max(), " W8A8 relative error without / with smoothing:",
      round(np.linalg.norm(q8(X) @ q8(Wl) - Y) / np.linalg.norm(Y), 4), round(np.linalg.norm(q8(Xs) @ q8(Ws) - Y) / np.linalg.norm(Y), 4))

# Q6: a 2:4 mask keeps the two largest of every four weights.
w = rng.standard_normal(16); groups = w.reshape(-1, 4); mask = np.zeros_like(groups, bool)
np.put_along_axis(mask, np.argsort(-np.abs(groups), 1)[:, :2], True, 1)
print("Q6 nonzeros per group of four:", mask.sum(1).tolist(), " kept fraction of squared magnitude:", round((groups[mask] ** 2).sum() / (groups ** 2).sum(), 3))
```

## Exercises

The first eight exercises repeat main ideas. The others go from easy to hard. The program at the end checks the calculations.

**Exercise 45.1.** Compute the SQNR in dB for 8-bit uniform quantization of a signal uniformly distributed over the full range.

*Solution.* The variance of a uniform signal on the range from $-\beta$ to $\beta$ is $\beta^2/3$. So $3\sigma_x^2/\beta^2=1$, the second term of the formula is $10\log_{10}1=0$, and the SQNR is about 6.02 · 8 = 48.2 dB.

**Exercise 45.2.** Show that with $H=I$ (uncorrelated inputs of unit variance), GPTQ reduces to round-to-nearest.

*Solution.* The inverse is also $I$. The change of the other weights is proportional to the entries beside the diagonal in a column of the inverse, and these are zero. So each weight is rounded unchanged.

**Exercise 45.3.** A linear layer receives inputs whose first channel has standard deviation 50 and the rest 1. With weights i.i.d., which weights does Wanda keep that magnitude pruning may remove?

*Solution.* The weights of column 1, which multiply the large channel. Their score contains the factor 50, so even small ones rank above large weights elsewhere.

**Exercise 45.4.** When does a rank-$`r`$ factorization of an $m\times n$ layer reduce FLOPs?

*Solution.* When $r(m+n)< mn$, that is, $r< mn/(m+n)$. For a layer of 4,096 × 4,096 the limit is 2,048.

**Exercise 45.5.** Show that Wanda's score is the Optimal Brain Damage saliency of the layer-output loss with a diagonal Hessian.

*Solution.* For one row, $\Vert(w-\hat w)^\top X\Vert^2$ has the Hessian $2XX^\top$. Its diagonal entry for input $j$ is $2\Vert X_{j,:}\Vert^2$. So $\frac12H_{jj}w_j^2=(|w_j|\Vert X_{j,:}\Vert)^2$, the square of Wanda's score. A number and its square give the same order for positive numbers, so both give the same mask.

**Exercise 45.6.** Derive the optimal rank-$`r`$ approximation of $W$ under the output loss $\Vert(W-\hat W)X\Vert_F$.

*Solution.* With $XX^\top=LL^\top$ the loss equals $\Vert(W-\hat W)L\Vert_F$. Since $L$ is invertible, $\hat WL$ runs through all matrices of rank at most $r$. By Eckart–Young the best is $`\hat WL=(WL)_r`$, so $`\hat W=(WL)_rL^{-1}`$, with the loss $\big(\sum_{i>r}\sigma_i(WL)^2\big)^{1/2}$.

**Exercise 45.7.** How many bits per element does a block-scaled format with $b$-bit elements, block size $g$ and $k$-bit scales use, and what are the values for MXFP4, NVFP4 and INT4 with FP16 scales per 128?

*Solution.* $b+k/g$. This is 4 + 8/32 = 4.25, 4 + 8/16 = 4.5 (plus one FP32 number for the whole tensor), and 4 + 16/128 = 4.125.

**Exercise 45.8.** A kernel groups a row of 130 weights into groups of 64. Each weight uses four packed bits and each group has one 16-bit scale. The runtime can either pack just the valid weights or pad the final group to 64. How many bytes are needed by either layout, and what compression factor do they give relative to BF16? A larger layer uses many such rows. What else do you need to predict the latency?

*Solution.* 130/64 rounded up gives three groups, so the scales use 6 bytes. Without padding the codes take 130/2 = 65 bytes, together 71. With padding there are 3 · 64 = 192 codes, 96 bytes, together 102. BF16 would use 260 bytes, so the factors are 3.66 and 2.55, before alignment, headers or a zero point.

For the latency one must know which layout the fused kernel accepts, how it loads codes and scales, and whether reading, arithmetic or something else is the limit. The padded layout may be faster if it allows regular loads. Compare the real operators on the real shape, at comparable quality.

### Warm-up

**Exercise 45.9.** Quantize (0.9, −0.3, 0.45, −1.2) symmetrically with 4 bits. Give the scale, the codes and the decoded numbers.

*Solution.* The largest code is 7, so $s=1.2/7=0.1714$. The codes are 5.25 → 5, −1.75 → −2, 2.625 → 3, −7. Decoded: 0.857, −0.343, 0.514, −1.2.

**Exercise 45.10.** Activations lie between −0.5 and 3.5. Find scale and zero point for 8 unsigned bits. Is zero exact?

*Solution.* $s=4/255=0.01569$. The ideal zero point is 0.5/0.01569 = 31.9, rounded to 32. Zero has the code 32 and decodes to exactly 0. The range becomes −0.502 to 3.498.

**Exercise 45.11.** A model has 13 billion weights. How large is the file in FP16, with 8.5 and with 4.5 bits per weight?

*Solution.* 26 GB, 13.8 GB and 7.3 GB.

**Exercise 45.12.** Teacher probabilities at temperature 1 are (0.8, 0.2). What are they at temperature 2?

*Solution.* Dividing the logits by 2 takes the square root of the probabilities before normalizing: 0.894 and 0.447, together 1.342. So (0.667, 0.333).

**Exercise 45.13.** How many bits must one store for a pruned matrix with 80% zeros if one uses one bit per position and FP16 for the rest? How many if one stores a 16-bit index for each nonzero instead?

*Solution.* 1 + 0.2 · 16 = 4.2 bits per place. With indices 0.2 · 32 = 6.4 bits. Indices win when 0.0625 or less of the weights remain, because a share $d$ costs $16d$ in indices against 1 bit for the mask.

**Exercise 45.14.** An error of the weights is independent with standard deviation 0.01. The input vector has 1,000 entries of size 1 and one of size 100. What is the standard deviation of the output error, and what share of its variance comes from the large entry?

*Solution.* $\Vert x\Vert^2=1000+10000=11000$, so 0.01 · 104.9 = 1.05. The large entry gives 10,000/11,000 = 91%.

**Exercise 45.15.** Which of these masks fit the 2:4 pattern: (1,0,1,0,0,1,1,0), (1,1,1,0,0,0,0,1), (0,0,0,1,1,1,0,0)?

*Solution.* The first (2 and 2 nonzeros) and the third (1 and 2; at most two are allowed). The second has three in its first group.

**Exercise 45.16.** What does the straight-through estimator return as the gradient for a hidden weight of 1.3, if the grid ends at 1.0 and the gradient at the used weight is 0.4?

*Solution.* Zero, because the hidden weight lies outside the range. Some implementations let the gradient pass if it points back into the range. State which one you mean.

### Medium

**Exercise 45.17.** Derive the variance $s^2/12$ again, but for a quantizer that always rounds *down*. What are mean and mean squared error?

*Solution.* The error $\hat x-x$ is uniform between $-s$ and 0. Its mean is $-s/2$. Its mean square is $\frac1s\int_0^su^2du=s^2/3$, four times as large. The variance is $s^2/3-s^2/4=s^2/12$, the same as before. So rounding down adds a systematic error, and a correction of the bias removes it.

**Exercise 45.18.** For a Laplace distribution with density $\frac12e^{-|x|}$, find the best level of a one-bit symmetric quantizer and its error relative to the variance.

*Solution.* The best level is the mean of $|x|$, which is 1. The variance is 2. The error is $\mathbb E[x^2]-c^2=2-1=1$, half of the variance, against 36% for the normal distribution. Heavier tails make one bit worse.

**Exercise 45.19.** Two inputs have variance 1 and correlation $\rho$. By what factor does GPTQ reduce the expected error compared with rounding to nearest, if nothing is clipped? When is it one half?

*Solution.* $H$ has ones on the diagonal and $\rho$ beside it. The Cholesky factor has $R_{11}^2=1$ and $R_{22}^2=1-\rho^2$. The ratio is $(2-\rho^2)/2=1-\rho^2/2$. Even for $\rho=1$ it is only one half. With many correlated inputs the gain can be much larger, because more weights share the work.

**Exercise 45.20.** In AWQ, a group contains the weights (0.6, 0.1) with inputs of typical size (1, 10). The grid is symmetric with 3 bits (codes −3 to 3). Compare the output errors for the stretching factors 1, 3 and 12 of the second weight.

*Solution.* Factor 1: $s=0.2$; 0.6 is exact, 0.1 is half a step. Take the tie down to 0: error 0.1 · 10 = 1. (Up to 0.2 gives the same.) Factor 3: the second weight becomes 0.3, 1.5 steps, again a tie: 0.2 or 0.4, divided by 3 this is 0.067 or 0.133, error 0.33. Factor 12: it becomes 1.2 and sets the scale 0.4. It is exact. The first weight is 1.5 steps, a tie again: 0.4 or 0.8, error 0.2 · 1 = 0.2. Here strong stretching is best, because the second input is so much larger. With more ordinary weights in the group, all would suffer the coarse step.

**Exercise 45.21.** Calculate the factors of SmoothQuant for two channels with activation maxima 64 and 4 and weight maxima 0.25 and 1, with $\alpha=0.5$. What are the new maxima?

*Solution.* $s_1=8/0.5=16$, $s_2=2/1=2$. Activations: 64/16 = 4 and 4/2 = 2. Weights: 0.25 · 16 = 4 and 1 · 2 = 2. Both sides of each channel are equal, as they should be.

**Exercise 45.22.** Apply the normalized 4 × 4 Hadamard matrix with the rows (1,1,1,1), (1,−1,1,−1), (1,1,−1,−1), (1,−1,−1,1), divided by 2, to (8, 0, 0, 0) and to (4, 4, 4, 4). Give the ratio of maximum to RMS before and after.

*Solution.* (8, 0, 0, 0) becomes (4, 4, 4, 4): the ratio falls from 2 to 1. (4, 4, 4, 4) becomes (8, 0, 0, 0): it rises from 1 to 2. Flipping the signs of random positions first makes the second case unlikely for any given vector.

**Exercise 45.23.** A student is distilled only with the soft term, at temperature 4, and the optimizer is SGD with learning rate 0.1. Somebody forgets the factor 16. Which learning rate repairs this? And with Adam?

*Solution.* The gradient is 16 times too small, so 1.6 gives the same steps for plain SGD. With Adam nothing needs to be repaired, apart from the small constant in the denominator, because the step does not depend on the scale of the loss. If weight decay is part of the loss, the statement no longer holds.

**Exercise 45.24.** A teacher ensemble has two members with probabilities (0.98, 0.02) and (0.5, 0.5). Compare the mean of the probabilities with the renormalized geometric mean.

*Solution.* The arithmetic mean is (0.74, 0.26). The geometric means are $\sqrt{0.49}=0.7$ and $\sqrt{0.01}=0.1$, together 0.8, so (0.875, 0.125). The sure member has more influence in the second.

**Exercise 45.25.** Show that the divergence of a compressed model from the original gives the expected added loss exactly if the original is perfect.

*Solution.* If the data follow the original's distribution $p$, the loss of a model $q$ is $-\sum p\log q$ and that of the original $-\sum p\log p$. Their difference is $\sum p\log(p/q)=\mathrm{KL}(p\Vert q)$. In our table both numbers are close (0.0057 and 0.0042 for 3 bits), since the models had learned the language almost completely. For an imperfect original they can differ, even in sign.

**Exercise 45.26.** An integer layer needs the real factor $M=0.0003$. Find the shift $k$ and the whole number $m$ with $2^{29}\le m< 2^{30}$ such that $M\approx m2^{-k}$. How large is the relative error?

*Solution.* $\log_2M=-11.70$. We need $M2^k$ between $2^{29}$ and $2^{30}$, so $k=41$: 0.0003 · $2^{41}$ = 659,706,976.7, rounded to 659,706,977. The relative error is below $0.5/m\approx8\cdot10^{-10}$.

**Exercise 45.27.** A 7B model decodes on a device with 100 GB/s. Text of 4,000 tokens is in the cache with 131,072 bytes per token in 16 bits. How long does a token take at least with 4.5-bit weights, and how long if the cache is also stored in 4.5 bits?

*Solution.* Weights 3.94 GB. Cache 0.524 GB in 16 bits. Together 4.46 GB, 44.6 ms. With the quantized cache 0.147 GB, together 4.08 GB, 40.8 ms. With 100,000 tokens the cache would have 13.1 GB and would dominate.

### Hard

**Exercise 45.28.** Prove that removing the first variable from a quadratic problem removes the first row of $U$, where $H^{-1}=U^\top U$ with $U$ upper triangular. (This is what lets GPTQ use one factorization.)

*Solution.* Let $L=U^{-1}$, also upper triangular. Then $H=LL^\top$. Divide into the first index and the rest: $L$ has the blocks $l_{11}$, a row $l_{12}$, zero, and $L_{22}$. Then the block of $H$ for the remaining variables is $H_{22}=L_{22}L_{22}^\top$. Its inverse is $L_{22}^{-\top}L_{22}^{-1}$. For a block triangular matrix, the lower right block of the inverse is the inverse of the lower right block, so $L_{22}^{-1}=U_{22}$. Hence $H_{22}^{-1}=U_{22}^\top U_{22}$: just leave out the first row and column of $U$. Repeating this gives the statement for every step.

**Exercise 45.29.** Suppose that for a removed or rounded weight the others are repaired perfectly. Show that the damage $`e^2/(2[H^{-1}]_{qq})`$ is never larger than $\frac12H_{qq}e^2$, the damage without repair.

*Solution.* Without repair $`\delta=e\thinspace e_q`$ gives $\frac12H_{qq}e^2$. This $\delta$ is one of those that satisfy the condition $\delta_q=e$, and the repaired one is the best of them. So it cannot be worse. As a side result, $`[H^{-1}]_{qq}\ge1/H_{qq}`$ for every positive definite matrix.

**Exercise 45.30.** In the law of Kumar et al. with $\gamma_D=\gamma_N=0.5$ and $\gamma=1.3$, how many more bits keep the damage constant if the training data grow by a factor of 16?

*Solution.* The damage grows by $\sqrt{16}=4$. The bits must bring $e^{-\Delta P/1.3}=1/4$, so $\Delta P=1.3\ln4=1.8$ bits. The numbers of the constants are only an example.

**Exercise 45.31.** A teacher-forced student leaves the known states with probability 0.01 per step and returns with probability 0.1 per step. Which share of steps is spent outside in the long run? Compare with the estimate without return for 200 steps.

*Solution.* In the long run as many leave as return: $0.01(1-u)=0.1u$, so $u=0.01/0.11=0.091$. Without return, after 200 steps the probability of being outside is $1-0.99^{200}=0.87$, and the mean over the 200 steps is about 57%. The possibility to return changes quadratic growth into a plateau.

**Exercise 45.32.** Let the hidden weight $w$ be trained by the STE with a loss $\frac12(\hat w-t)^2$, step $s=1$, target $t=0.3$, learning rate $\eta$ small. Describe the motion of $w$ and the average of $\hat w$ over time.

*Solution.* If $w< 0.5$, $\hat w=0$, and the gradient is −0.3: $w$ rises by $0.3\eta$ per step. If $w>0.5$, $\hat w=1$, the gradient is 0.7, and $w$ falls by $0.7\eta$. So $w$ stays near 0.5 and jumps around it. In a long time rises and falls must cancel: with the share $p$ of steps above, $0.7p=0.3(1-p)$, so $p=0.3$. The average of $\hat w$ is 0.3, the target. The training finds the right mean over time, but a model that is stored at one moment has either 0 or 1.

**Exercise 45.33.** A question set has $n$ paired questions with a flip rate $f$ (lost plus gained) and no true difference. Somebody tests ten configurations and reports the best one. How large is the apparent gain about, for $n=1000$ and $f=0.1$?

*Solution.* The standard error of a difference is $\sqrt{0.1/1000}=1.0$ points. The largest of ten independent normal numbers is on average 1.54 standard deviations above the mean. So the best configuration seems to gain about 1.5 points, although nothing is better. (Configurations that share questions are correlated, which makes the effect smaller.) Test the winner on new questions.

**Exercise 45.34.** Show that rotating the weights before rounding to nearest cannot reduce the expected output error if the step is the same before and after, under the model of independent errors.

*Solution.* Under the model each weight has the error variance $s^2/12$, so the output error for the input $x$ is $\frac{s^2}{12}\Vert x\Vert^2$. After the rotation the inputs are $xQ$ with the same length and the errors have the same variance. The expectation is equal. A rotation can only help through a smaller step, because it removes outliers of the *weights*, and it can hurt where the model fails: tiny weights at huge inputs have errors much smaller than $s^2/12$ before the rotation, and lose this advantage.

**Exercise 45.35.** Design an experiment that tests whether a teacher helps beyond more data and more training.

*Solution.* Use the same student, the same start and the same number of steps in all arms. Arm 1: labels on the labelled data only. Arm 2: teacher probabilities on the same data. Arm 3: teacher's first choice as a hard label on additional unlabelled data. Arm 4: teacher probabilities on the additional data. 2 against 1 shows the value of soft targets on old data, 3 against 1 the value of more inputs, 4 against 3 the value of soft targets on new data. Repeat with several divisions of the data, tune the learning rate for each arm with equal effort, and count the cost of the teacher.

**Exercise 45.36.** A company sends its W8A8 model with INT8 to new servers and finds it ten times slower than expected. The old servers were fine. Give a hypothesis and a test.

*Solution.* The new GPU may no longer have fast units for INT8, or the server has no kernel for this format on the new generation and uses a slow path. Test: read the log for warnings about the kernel; run a single matrix product in INT8, FP8 and BF16 on both machines; compare with the specification. If confirmed, export the model again in FP8, calibrate and test the quality anew, because it is another format.


```python
# The small hand calculations of this chapter.
from math import exp, log, log2, pi, sqrt
import numpy as np

def near(x, y, tol=0.006):
    x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
    return x.shape == y.shape and bool(np.all(abs(x - y) <= tol * abs(y) + 1e-9))

def softmax(z, T=1):
    p = np.exp(np.array(z, float) / T)
    return p / p.sum()

def kl(p, q):
    return sum(a * log(a / b) for a, b in zip(p, q))

# The layer on paper, its second row, bits per weight.
X = np.array([[3, 2, 3], [0, 1, 2], [3, 0, 0], [1, 2, 3]], float)
G = X.T @ X
assert near(np.linalg.det(G), 22) and near(np.linalg.inv(G)[1] * 22, [-8, 274, -170])
assert near([0.8 / 3, 0.5 / (0.8 / 3)], [0.267, 1.875])
assert near([2 + 18 / 4096, 2 + 18 / 32], [2.004, 2.5625], 0.001)
assert near(2.36 - 4 * 0.7**2, 0.40)
damage = [w * w / v for w, v in zip((1.1, 0.4, 0.2), np.diag(np.linalg.inv(G)))]
assert near(damage, [13.3, 0.0128, 0.0082])
assert near(np.array([1.1, 0.4, 0.2]) * np.sqrt(np.diag(G)), [4.79, 1.20, 0.94])
# Costs.
assert near([70 * 4.5 / 8, 3 * 4.5 / 8 / 50 * 1000], [39.4, 33.75])
assert near([(0.262 * 16 + 0.738 * 4.5)], [7.5], 0.01)
assert near([16e9 / 1e12 / (2 * 8e9 / 200e12)], [200])
assert near([(2 * 16 + 2 * 2) / 64, (16384 + 4096) * 1024 / 16384 / 4096],
            [0.5625, 0.3125])
# Distillation.
assert near(softmax([3, 1, 0]), [0.844, 0.114, 0.042], 0.01)
assert near(softmax([3, 1, 0], 3), [0.532, 0.273, 0.196])
teacher = softmax([2, 0], 2)
assert near(kl(teacher, [0.5, 0.5]), 0.111)
assert near(0.5 * log(2) + 0.5 * 4 * kl(teacher, [0.5, 0.5]), 0.568)
p, even, one = [0.48, 0.48, 0.02, 0.02], [0.25] * 4, [0.94, 0.02, 0.02, 0.02]
assert near([kl(p, even), kl(p, one), kl(even, p), kl(one, p)],
            [0.525, 1.203, 0.937, 0.568])
assert near(sum(1 - 0.999**t for t in range(1, 1001)), 368)
assert near([0.7 * log(1 / 0.6) + 0.3 * log(1 / 0.4),
             0.21 * log(0.6 / 0.4) ** 2], [0.632, 0.0345])
assert near(softmax([log(9) / 2, 0]), [0.75, 0.25])
# Quantization.
assert near([sqrt(0.25 / 12), 1 - 2 / pi, pi * exp(1) / 6], [0.144, 0.363, 1.423])
assert near([10 * np.log10(pi * exp(1) / 6), 0.5 * log2(pi * exp(1) / 6)],
            [1.53, 0.254])
assert near([10 * np.log10(3 / 100), 4096 * 128**2], [-15.2, 67108864])
assert near(sqrt(2 * log(2 * 4096 / 0.01)), 5.22)
assert near((1 + 1 - 0.9**2) / 2, 0.595)
assert near([0.2 * 4 / 107, 0.2 * 170 / 107], [0.0075, 0.318], 0.01)
assert near([1.3 * log(4), 54 * 8 / 256], [1.80, 1.6875])
# Evaluation and hard questions.
assert near([100 * sqrt((0.11 - 0.01**2) / 1000), 100 * sqrt((0.02 - 1e-4) / 1000)],
            [1.05, 0.446])
assert near([42 / 0.75, 40 / 0.8, sqrt(98) / 12], [56, 50, 0.825])
assert near([16 / 4**5 + 1 / 4**3, 17 / 256], [0.031, 0.066], 0.01)
# Exercises.
s = 1.2 / 7
assert near(np.rint(np.array([0.9, -0.3, 0.45, -1.2]) / s), [5, -2, 3, -7])
assert near([13 * 2, 13 * 8.5 / 8, 13 * 4.5 / 8], [26, 13.8, 7.3])
assert near(softmax([log(0.8), log(0.2)], 2), [0.667, 0.333])
assert near([0.01 * sqrt(11000), 10 / 11], [1.05, 0.91])
assert near(softmax([log(0.98 / 0.02) / 2, 0]), [0.875, 0.125])
k = 41
assert 2**29 <= round(0.0003 * 2**k) < 2**30 and round(0.0003 * 2**k) == 659706977
cache = 4000 * 131072 / 1e9
assert near([10 * (7 * 4.5 / 8 + cache), 10 * (7 * 4.5 / 8 + cache * 4.5 / 16)],
            [44.6, 40.8])
outside = [1 - 0.99**t for t in range(1, 201)]
assert near([1 / 11, outside[-1], np.mean(outside)], [0.091, 0.866, 0.571])
draws = np.random.default_rng(1).normal(size=(200_000, 10)).max(1).mean()
assert near(draws, 1.54)
H = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]) / 2
assert near(np.array([8, 0, 0, 0]) @ H, [4, 4, 4, 4])
print("all small calculations of this chapter: passed")
```

## Fundamentals and follow-up

### Quantization error

**Fundamentals.** A quantizer rounds to the nearest multiple of 0.25, with no clipping for the given values. Quantize 0.62 and give its absolute error.

**Follow-up.** For a uniform grid with positive spacing $\Delta$, prove the usual $\Delta/2$ absolute error bound in the interior. Say when it fails.

### Worked solutions

**Fundamentals.** The neighbouring grid values are 0.50 and 0.75. 0.62 is 0.12 away from the first and 0.13 from the second. So it becomes 0.50, with the error 0.12.

**Follow-up.** Between two neighbouring grid points the two distances add up to $\Delta$. The smaller one is therefore at most $\Delta/2$, and rounding to nearest takes the smaller one. The bound fails outside the grid. A number far beyond the last grid point is clipped to it, and the error can be arbitrarily large.

## Further reading

Current course PDFs (verified 1 November 2026): [MIT Deep Learning (Fall 2026)](source:C02); [Stanford CS336 (Spring 2026)](source:C05). The source guide distinguishes posted course PDFs from executable-only lectures and current web notes. The quantization chapter of [D2L](source:B02) and the efficient-ML material in [MIT 6.7960](source:B03) give background.

*Revised in December 2026.* What was read for this edition, and how far: for every arXiv link of this chapter the abstract was read and compared with our sentences. Of some papers we also read the parts that we quote: GPTQ (damping, calibration, inputs), AWQ (search of the scales), SmoothQuant (formula of the factors), SparseGPT (block of the mask), Kumar et al. (form of the law), BitNet b1.58 (the rounding rule), QuIP# (§4.2), Qwen3 (Table 21), QLoRA (NF4). We repeated none of their experiments. Many works of 2026 are preprints without review.

**Documents of libraries and formats, opened on 26 December 2026.** torchao: [inference](https://docs.pytorch.org/ao/main/workflows/inference.html), [quantization-aware training](https://docs.pytorch.org/ao/main/workflows/qat.html), [README](https://github.com/pytorch/ao). PyTorch 2.16: [kl_div](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.kl_div.html), [quantization](https://docs.pytorch.org/docs/2.16/quantization.html), [sparse tensors](https://docs.pytorch.org/docs/2.16/sparse.html). [llama.cpp, quantize](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md). vLLM: [quantization](https://github.com/vllm-project/vllm/blob/main/docs/features/quantization/README.md) and [quantized KV cache](https://github.com/vllm-project/vllm/blob/main/docs/features/quantization/quantized_kvcache.md). [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer). [ExecuTorch, quantization](https://github.com/pytorch/executorch/blob/main/docs/source/quantization-overview.md). Such documents change every month. The version 1.1 of the OCP standard was read for Chapter 40; the rule of version 1.0 is cited from the earlier edition.

**Distillation.** Hinton, Vinyals and Dean, ["Distilling the knowledge in a neural network"](https://arxiv.org/abs/1503.02531) (2015); Kim and Rush, ["Sequence-level knowledge distillation"](https://arxiv.org/abs/1606.07947) (2016); Romero et al., ["FitNets"](https://arxiv.org/abs/1412.6550) (2014); Jiao et al., ["TinyBERT"](https://arxiv.org/abs/1909.10351) (2019); Wang et al., ["MiniLM"](https://arxiv.org/abs/2002.10957) (2020); Agarwal et al., ["On-policy distillation of language models"](https://arxiv.org/abs/2306.13649) (2023); Gu et al., ["MiniLLM"](https://arxiv.org/abs/2306.08543) (2023); Wu et al., ["Rethinking Kullback-Leibler divergence in knowledge distillation for large language models"](https://arxiv.org/abs/2404.02657) (2024); Menon et al., ["Why distillation helps: a statistical perspective"](https://arxiv.org/abs/2005.10419) (2020); Stanton et al., ["Does knowledge distillation really work?"](https://arxiv.org/abs/2106.05945) (2021); Busbridge et al., ["Distillation scaling laws"](https://arxiv.org/abs/2502.08606) (2025); Ross, Gordon and Bagnell, ["A reduction of imitation learning and structured prediction to no-regret online learning"](https://proceedings.mlr.press/v15/ross11a.html) (2011). For further study: Ko et al., ["DistiLLM"](https://arxiv.org/abs/2402.03898) (2024), a smoother divergence and reuse of student texts; Lu and colleagues, ["On-policy distillation"](https://www.thinkingmachines.ai/blog/on-policy-distillation/) (blog, October 2025), with costs and limits of the method; Yao et al., ["Theoretical analysis of on-policy distillation"](https://arxiv.org/abs/2612.33415) (preprint, 2026).

**Quantization.** Jacob et al., ["Quantization and training of neural networks for efficient integer-arithmetic-only inference"](https://arxiv.org/abs/1712.05877) (2017); Nagel et al., ["A white paper on neural network quantization"](https://arxiv.org/abs/2106.08295) (2021), a good second text after this chapter; Wu et al., ["Integer quantization for deep learning inference"](https://arxiv.org/abs/2004.09602) (2020); Nagel et al., ["Up or down? Adaptive rounding"](https://arxiv.org/abs/2004.10568) (2020), which learns the direction of each rounding; Frantar et al., ["GPTQ"](https://arxiv.org/abs/2210.17323) (2022); Lin et al., ["AWQ"](https://arxiv.org/abs/2306.00978) (2023); Xiao et al., ["SmoothQuant"](https://arxiv.org/abs/2211.10438) (2022); Dettmers et al., ["LLM.int8()"](https://arxiv.org/abs/2208.07339) (2022) and ["QLoRA"](https://arxiv.org/abs/2305.14314) (2023); Chen et al., ["The geometry of LLM quantization"](https://arxiv.org/abs/2507.18553) (2025); Chee et al., ["QuIP"](https://arxiv.org/abs/2307.13304) (2023); Tseng et al., ["QuIP#"](https://arxiv.org/abs/2402.04396) and ["QTIP"](https://arxiv.org/abs/2406.11235) (2024); Egiazarian et al., ["AQLM"](https://arxiv.org/abs/2401.06118) (2024); Ashkboos et al., ["QuaRot"](https://arxiv.org/abs/2404.00456) (2024); Liu et al., ["SpinQuant"](https://arxiv.org/abs/2405.16406) (2024); Rouhani et al., ["Microscaling data formats"](https://arxiv.org/abs/2310.10537) (2023); Kurtic et al., ["Give me BF16 or give me death?"](https://arxiv.org/abs/2411.02355) (2024), a large comparison of formats with speed; Esser et al., ["Learned step size quantization"](https://arxiv.org/abs/1902.08153) (2019); Ma et al., ["The era of 1-bit LLMs"](https://arxiv.org/abs/2402.17764) (2024); Kumar et al., ["Scaling laws for precision"](https://arxiv.org/abs/2411.04330) (2024).

**Pruning and low rank.** Frantar and Alistarh, ["SparseGPT"](https://arxiv.org/abs/2301.00774) (2023); Sun et al., ["A simple and effective pruning approach for large language models"](https://arxiv.org/abs/2306.11695) (Wanda, 2023); Muralidharan et al., ["Compact language models via pruning and knowledge distillation"](https://arxiv.org/abs/2407.14679) (Minitron, 2024); Gromov et al., ["The unreasonable ineffectiveness of the deeper layers"](https://arxiv.org/abs/2403.17887) (2024); Frankle and Carbin, ["The lottery ticket hypothesis"](https://arxiv.org/abs/1803.03635) (2018); Han et al., ["Deep compression"](https://arxiv.org/abs/1510.00149) (2015); Wang et al., ["SVD-LLM"](https://arxiv.org/abs/2403.07378) (2024).

**Not opened again for this edition,** and cited from the earlier one: LeCun, Denker and Solla, "Optimal brain damage" (1990); Hassibi and Stork, "Optimal brain surgeon" (1993); Lloyd (1982) and Max (1960) on scalar quantizers; Gersho and Gray, *Vector Quantization and Signal Compression* (1992). Babai's algorithm (1986) is cited after Chen et al.

**Programs.** All programs run on a CPU without downloads; one contains a measurement for a GPU and skips it if there is none. The small language model and the experiments on digits were run with PyTorch 2.8.0 on a processor with 24 threads, used by other jobs at the same time. Their numbers depend slightly on the version and the number of threads. They come from very small models with five and three, twenty and twelve repetitions. They show how the methods work and must not be read as statements about large models. The GPU times were measured on 26 December 2026 on an RTX 3090 that also drives a desktop.

**Reported questions.** The question on quantization-aware training and distillation follows [an entry on PracHub](https://prachub.com/interview-questions/explain-model-compression-techniques) that names Waymo and a technical screen (November 2025). Two others resemble questions in articles on [inference](https://www.techinterview.org/post/3233477292/gptq-awq-fp8-llm-inference-interview/) and [on-device](https://www.techinterview.org/post/3233477226/on-device-ai-inference-interview-questions/) interviews (both August 2026), whose author does not claim that candidates reported them. The wording and the answers are ours. Whether and where these questions were really asked was not verified.
