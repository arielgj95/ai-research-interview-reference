# Vector search and approximate nearest-neighbour index engineering

Somebody uploads a photo of a chair and wants to see similar ones. A model turns each picture into a list of numbers, a **vector**, in such a way that similar pictures get similar lists. Finding similar chairs now means finding the stored vectors that are nearest to the vector of the photo.

With a thousand chairs this is trivial: compare with all. With a billion, one comparison with everything needs more than a terabyte of memory traffic. So we give up a little. We accept that sometimes one of the ten best chairs is missing, and in return we look at only a small part of the collection. This is **approximate nearest-neighbour search** (ANN).

This chapter explains the ideas with small examples: how to divide the space into cells, how to describe a vector with a few bytes, and how to walk through a network of neighbours. Then we build a real service from them. New chairs arrive every second, old ones must disappear, some may be seen only by some people, and everything must fit into the memory that we can pay for.

## Similarity and the cost of exact search

### What does “near” mean?

There are three common measures. The **inner product** multiplies the numbers in pairs and adds them. The **cosine** does the same after both vectors have been scaled to length 1. The **Euclidean distance** is the length of the straight line between the two points.

They can disagree. Take the query $q=(1,1)$ and two stored vectors $a=(3,0)$ and $b=(1,1)$. The inner products are 3 and 2, so $a$ wins. The distances are $\sqrt5$ and 0, so $b$ wins. The cosines are 0.71 and 1, so $b$ wins. Use the measure with which the model was trained. Anything else gives wrong neighbours without any error message.

If all vectors have length 1, the three agree. For $\Vert q\Vert=\Vert x\Vert=1$,

```math
\Vert q-x\Vert^2=\Vert q\Vert^2+\Vert x\Vert^2-2q\cdot x=2-2q\cdot x.
```

A larger inner product always means a smaller distance.

What if we need the inner product of vectors with different lengths, but our index understands only distances? Add one more number to each stored vector that brings all to the same length $M$, the largest one: $\sqrt{M^2-\Vert x\Vert^2}$. The query gets a 0. In our example $M=3$, so $a$ becomes $(3,0,0)$ and $b$ becomes $(1,1,\sqrt7)$. The squared distances to $(1,1,0)$ are 5 and 7. Now $a$ wins, as it should. In general, the squared distance is $\Vert q\Vert^2+M^2-2q\cdot x$, because the additional number has no partner in the query.

### Comparing with everything

One million vectors with 768 numbers of two bytes are 1.5 GB. A search must read them all. A processor that reads 100 GB per second needs 15 milliseconds, and an accelerator with 2,000 GB per second less than one. For this size, nothing else is needed. The result is exact, new vectors are found at once, and any filter can be applied.

One billion vectors are 1.5 TB. The same processor needs 15 seconds. This is where the rest of the chapter begins.

Exact search stays important. It is right for small collections, for the last step over a few hundred candidates, and for *measuring*. Without the true neighbours, nobody knows how many an index misses.

## Why approximate search works at all

### The problem of many dimensions

Choose points at random with $d$ independent numbers each, normally distributed with variance 1. The squared distance between two points is a sum of $d$ terms. Each term has the mean 2 and the variance 8. So the sum has the mean $2d$ and the standard deviation $\sqrt{8d}$. For $d=4$ this is $8\pm5.7$. Some points are much nearer than others. For $d=1024$ it is $2048\pm91$. All points are about equally far away, with a difference of 4 percent.

Then “nearest” means almost nothing, and no index can help. If all points are nearly equally far, we cannot exclude any region without looking (Beyer et al., 1999).

Real vectors are different. A photo of a chair cannot vary in 768 independent ways. It varies in material, form, colour, light, and perhaps twenty more. The number of independent ways is called the **intrinsic dimension**. A sheet of paper in a room is a surface with two dimensions, although each of its points has three coordinates.

The laboratory shows how much depends on this. It puts 20,000 points into 128 dimensions, but lets them vary in only 4, 16 or 128 directions. The same simple index looks at the same share of the points each time. It finds 98.5, 56.1 and 16.6 percent of the ten nearest neighbours.

```python
import numpy as np
# Distance concentration and intrinsic dimension. 20,000 points in 128 ambient dimensions whose
# coordinates lie in a random subspace of dimension k (plus tiny noise). For each query: the ratio of
# the median distance to the nearest-neighbour distance, and the recall@10 of a simple IVF index
# (k-means with 100 cells, 4 probed).
cd_rng = np.random.default_rng(8201)
cd_N, cd_D, cd_Q = 20_000, 128, 200
def cd_kmeans(X, C, iters=15):
    cent = X[cd_rng.choice(len(X), C, replace=False)].copy()
    for _ in range(iters):
        a = np.argmin(((X**2).sum(1)[:, None] - 2 * X @ cent.T + (cent**2).sum(1)[None]), axis=1)
        for c in range(C):
            m = a == c
            if m.any(): cent[c] = X[m].mean(0)
    return cent, a
for k in [4, 16, 128]:
    basis = np.linalg.qr(cd_rng.standard_normal((cd_D, k)))[0]
    X = cd_rng.standard_normal((cd_N + cd_Q, k)) @ basis.T + 0.01 * cd_rng.standard_normal((cd_N + cd_Q, cd_D))
    X, Q = X[:cd_N], X[cd_N:]
    d2 = (Q**2).sum(1)[:, None] - 2 * Q @ X.T + (X**2).sum(1)[None]
    d = np.sqrt(np.maximum(d2, 0)); ds = np.sort(d, axis=1)
    contrast = np.median(ds[:, cd_N // 2] / ds[:, 0])
    cent, assign = cd_kmeans(X, 100)
    true10 = np.argsort(d, axis=1)[:, :10]
    probe = np.argsort(((Q[:, None, :] - cent[None])**2).sum(-1), axis=1)[:, :4]
    rec = np.mean([np.isin(true10[i], np.flatnonzero(np.isin(assign, probe[i]))).mean() for i in range(cd_Q)])
    print(f"intrinsic dimension {k:3d}: median/nearest distance ratio {contrast:6.2f}; IVF recall@10 probing 4 of 100 cells {rec:.3f}")
```

So measure your own data before choosing an index. Take some real queries and divide the distance of a typical point by the distance of the nearest. In the three cases this ratio is 9.5, 2.3 and 1.3. A value close to 1 predicts trouble with *every* index. The cure is then a better model and not a better index.

A related effect is **hubness**. In many dimensions, a few points are among the neighbours of very many others. A recommender that uses such vectors shows the same few items to everybody.

### A first index: hashing with random cuts

An old idea shows clearly what an index does. Draw a random line through the origin and write 1 for vectors on one side and 0 for the others. Two vectors with the angle $\theta$ between them are separated if the line falls between them. This happens with probability $\theta/180°$. So for 30 degrees the bits are equal with probability 0.83, and for 90 degrees with 0.5.

With ten lines, each vector gets ten bits, the name of its box. A neighbour at 30 degrees lies in the same box with probability $0.83^{10}=0.16$, and an unrelated vector with $0.5^{10}=0.001$. So a box contains mostly neighbours, but we would miss 84 percent. We repeat this with 20 tables and different lines. The neighbour is then in at least one of the 20 boxes with probability $1-(1-0.16)^{20}=0.97$, and an unrelated vector with only 0.02. We compare exactly with the content of these boxes.

This is **locality-sensitive hashing** (LSH). It has clean theory: the error can be calculated for each angle, without knowing the data. But it needs many tables and thus much memory. The methods below learn from the data and are better in practice. LSH survives for finding near copies of texts (Chapter 71) and for streams.

## Inverted-file indexes

### Cells

Divide the vectors into groups of similar ones with $k$-means (Chapter 10). Each group has a centre and is called a **cell**. For each cell, store the list of its vectors. This is an **inverted file** (IVF). A search compares the query with all centres, chooses the nearest few cells, and compares with all vectors in them.

Why more than one cell? Take a line with two centres at 0 and 10. The border is at 5. The query lies at 4.9 and its nearest neighbour at 5.1. They are 0.2 apart and lie in different cells. In many dimensions, most points lie near some border. So we open several cells. Their number is called $n_{\text{probe}}$. In the last laboratory of this chapter, one cell finds 66 percent of the neighbours, two find 90, and four find 99.8.

### How many cells?

With $N$ vectors in $C$ equal cells, a search needs $C$ comparisons with centres and $n_{\text{probe}}N/C$ with vectors:

```math
\text{comparisons}=C+n_{\text{probe}}\frac NC.
```

More cells make the first part larger and the second smaller. The sum is smallest when both are equal, at $C=\sqrt{N\thinspace n_{\text{probe}}}$. (The derivative $1-n_{\text{probe}}N/C^2$ is zero there.) For $N=10^8$ and $n_{\text{probe}}=20$, this gives about 45,000 cells and 89,000 comparisons, instead of 100 million. With 10,000 cells it would be 210,000.

The formula is only a start. With smaller cells, a neighbour is more easily in another cell, so we must open more. The centres themselves can be searched with an index, for example a graph. Then many more cells become affordable. In the end, one tries some values and measures.

### Not every query is equally hard

Some queries lie in the middle of a cell, and others at a corner where many cells meet. With a fixed $n_{\text{probe}}$, the easy ones waste work and the hard ones lose neighbours. So one can stop by a rule. Let the distances of the query to the centres be 1.0, 1.1, 1.2, 2.5 and 2.6. The first three cells are all possible homes of a neighbour, and the others are not. Open only cells whose centre is at most, say, 1.5 times as far as the nearest. For a query with the distances 1.0, 3.0 and 3.1, one cell is enough. Another rule stops when the last few cells have not improved the ten best. Such **early stopping** saves much work on average. The limit is tuned on real queries, and a maximum protects against very slow ones.

### Changes

IVF needs little memory besides the vectors. New vectors are added to a list. The training needs only a sample, for example 50 to 250 vectors per cell.

### The cost of unbalanced cells, and why centroids must be retrained

Cells are never equal. Suppose that one of two cells holds 900 vectors and the other 100. If queries are distributed like the vectors, 90 percent of them fall into the large cell. A search looks at $0.9\cdot900+0.1\cdot100=820$ vectors on average, instead of 500. The large cell costs twice: it is long, and it is visited often.

In general, a query meets cell $i$ with probability $n_i/N$ and then reads $n_i$ vectors:

```math
\text{average}=\sum_i\frac{n_i}N\thinspace n_i=\frac NC\cdot\underbrace{C\sum_i\Big(\frac{n_i}N\Big)^2}_{\text{imbalance factor}}.
```

For equal cells the factor is 1. In our example it is $2\cdot(0.81+0.01)=1.64$.

The usual cause is a change of the data. The centres were calculated in spring. In summer, a new kind of product arrives, and all its vectors fall into the two or three nearest old cells. In the laboratory, 30 percent of the vectors are new in this way. The largest cell grows to 2,667 vectors, where 625 would be normal. A search reads 916 vectors instead of 625. After new centres are calculated, it is 641.

```python
import numpy as np
from sklearn.cluster import KMeans
# IVF cost under drift. Data come from 64 Gaussian clusters. Centroids (C = 64) are trained when only
# clusters 0-47 exist; later 30% of the vectors (and queries) come from 16 new clusters. One cell probed.
# Expected vectors scanned = sum_i p_i n_i with p_i ~ n_i / N, i.e. (N/C) * C * sum_i (n_i/N)^2.
ib_rng = np.random.default_rng(8202)
ib_N, ib_d, ib_C = 40_000, 32, 64
centers = 4 * ib_rng.standard_normal((64, ib_d))
def ib_sample(n, new_share):
    lab = np.where(ib_rng.random(n) < new_share, ib_rng.integers(48, 64, n), ib_rng.integers(0, 48, n))
    return centers[lab] + ib_rng.standard_normal((n, ib_d))
old = ib_sample(ib_N, 0.0); X = ib_sample(ib_N, 0.3); Q = ib_sample(2_000, 0.3)
def ib_report(name, cent):
    a = np.argmin((X**2).sum(1)[:, None] - 2 * X @ cent.T + (cent**2).sum(1)[None], axis=1)
    qa = np.argmin((Q**2).sum(1)[:, None] - 2 * Q @ cent.T + (cent**2).sum(1)[None], axis=1)
    n_i = np.bincount(a, minlength=ib_C); scanned = n_i[qa].mean()
    print(f"{name:32s}: largest cell {n_i.max():5d} (balanced {ib_N // ib_C}); scanned per query {scanned:5.0f}; "
          f"imbalance factor measured {scanned / (ib_N / ib_C):.2f}, predicted C*sum(n_i/N)^2 = {ib_C * np.sum((n_i / ib_N)**2):.2f}")
ib_report("centroids trained before drift", KMeans(ib_C, n_init=1, random_state=0).fit(old).cluster_centers_)
ib_report("centroids retrained on current", KMeans(ib_C, n_init=1, random_state=0).fit(X).cluster_centers_)
```

So watch the sizes of the cells. One can divide a cell that has become too large and move only its vectors and those near its new borders. The system SPFresh does this all the time, so a complete rebuild is rarely necessary.

## Product quantization

### A vector in a few bytes

A vector with 768 numbers of 4 bytes needs 3,072 bytes. A billion of them need 3 TB. We need a short description.

One could make a catalogue of 256 typical vectors and store only the number of the nearest one, one byte. This is much too coarse. With 65,536 typical vectors, two bytes would do, but the catalogue becomes large. For 8 bytes it would need $256^8$ entries, which is impossible.

**Product quantization** (PQ) divides the vector into short pieces and makes a small catalogue for each piece. Take a vector with four numbers, $x=(1.1,0.2,3.9,2.2)$, in two pieces. The first catalogue contains $(1,0)$ and $(0,1)$, and the second contains $(4,2)$ and $(0,0)$. For the first piece $(1.1,0.2)$, the entry $(1,0)$ is nearest. For the second, it is $(4,2)$. We store two small numbers. The rebuilt vector is $(1,0,4,2)$.

With 96 pieces and 256 entries in each catalogue, a vector needs 96 bytes, 32 times less. And 96 bytes can name $256^{96}$ different vectors, although only $96\cdot256$ short pieces are stored. The catalogues are found with $k$-means for each piece.

### Distances without unpacking

A query $q=(1,1,3,2)$ comes. For each piece, we calculate its distance to each catalogue entry once. First piece $(1,1)$: the squared distance to $(1,0)$ is 1, and to $(0,1)$ it is 1. Second piece $(3,2)$: to $(4,2)$ it is 1, and to $(0,0)$ it is 13. These are small tables. The distance to our stored vector is one number from each table: $1+1=2$. The true value is $0.01+0.64+0.81+0.04=1.5$.

So for each stored vector we need only as many additions as there are pieces. The query itself is not rounded, only the stored vector. This is called **asymmetric distance computation**. In modern programs, the tables are so small that they fit into the registers of the processor, and 32 vectors are treated at once.

### Making the error smaller

**Residuals.** Together with IVF, we know the cell of each vector. We store only the difference to the centre of the cell. These differences are smaller and look similar in all cells, so the same catalogue fits better. This is **IVF-PQ**.

One can also go on in the same way. The first catalogue describes the vector roughly, the second describes what is still missing, the third the rest of that, and so on. This is **residual quantization**. Each catalogue covers the whole vector, so the code is more precise than PQ with the same number of bytes, but encoding takes longer.

**Rotation.** If one piece of the vector varies much and another hardly, the bytes are badly distributed. **Optimized PQ** rotates all vectors first, so that each piece has about the same variation. A rotation does not change distances.

**The right error.** For the inner product, not every error matters equally. Take $x=(1,0)$ and a query in a similar direction, $q=(1,0.2)$. An error of 0.1 *along* $x$ changes the product by 0.1. An error of 0.1 *across* changes it by only 0.02. And only queries similar to $x$ matter, because for the others $x$ is not among the best anyway. **ScaNN** therefore punishes errors along the vector more strongly. Chapter 34 derives the weights.

**Simple rounding.** With 8 bits per number, the range from −1 to 1 has 256 steps of 0.008. The memory falls to a quarter of 4-byte numbers, and the neighbours are almost always the same. This **scalar quantization** should be the first try. The smaller step from 4 to 2 bytes per number practically never hurts.

### One bit per number

The most extreme rounding keeps only the sign of each number. This sounds hopeless and works surprisingly well with many dimensions. **RaBitQ** (Gao and Long, 2024) also tells how large the error is. We can derive it.

First, all vectors are turned by the same random rotation and scaled to length 1. Then no direction is special. Let $x$ be a stored vector and $c$ its code: each number is $+1/\sqrt d$ or $-1/\sqrt d$, so $c$ has length 1 too. Let $a=c\cdot x$. This is the cosine between vector and code, about 0.8. It is stored as one more number.

We want $q\cdot x$ and know only $q\cdot c$. Split the code into a part along $x$ and a part across: $c=a\thinspace x+\sqrt{1-a^2}\thinspace u$, where $u$ has length 1 and is perpendicular to $x$. Then

```math
q\cdot c=a\thinspace(q\cdot x)+\sqrt{1-a^2}\thinspace(q\cdot u)\quad\Longrightarrow\quad\frac{q\cdot c}{a}=q\cdot x+\frac{\sqrt{1-a^2}}{a}\thinspace(q\cdot u).
```

So we divide by the known $a$ and get the true value plus an error. How large is $q\cdot u$? Because of the random rotation, $u$ points in a random direction among all those perpendicular to $x$. The inner product of a fixed vector with a random direction in $d-1$ dimensions is zero on average, and its standard deviation is the length of the fixed vector divided by $\sqrt{d-1}$. The part of $q$ that is perpendicular to $x$ has the length $\sqrt{1-(q\cdot x)^2}$. So the error has the standard deviation

```math
s=\frac{\sqrt{1-a^2}}{a}\cdot\frac{\sqrt{1-(q\cdot x)^2}}{\sqrt{d-1}}.
```

With $a=0.8$, the first factor is 0.75. For 256 dimensions the error is at most $0.75/16=0.047$, and for 1,024 dimensions 0.023. More dimensions make the estimate *better*.

This knowledge is valuable. For each stored vector we have an estimate and a range of plus and minus three standard deviations. A vector whose best possible value is below the worst possible value of the tenth best cannot belong to the result. Only the others are checked exactly. In our laboratory at the end of the chapter, the measured error has exactly the predicted size, and only 0.26 percent of the errors are larger than three standard deviations. From 20,000 vectors, 973 must be checked, and all ten neighbours are found. The code alone finds 65 percent.

Later versions use some bits more per number. Such codes are now in many products under various names.

### How deep to re-rank: the error that matters is local

Codes give a rough order. So take the best $R$ by code, fetch their full vectors, and sort them exactly. This is **re-ranking**. How large must $R$ be?

Write the stored code as $\hat x=x+r$ with the rounding error $r$. Then

```math
\Vert q-\hat x\Vert^2=\Vert q-x\Vert^2+2(x-q)\cdot r+\Vert r\Vert^2.
```

The second term grows with the distance between $q$ and $x$. So far vectors have large errors. But they do not matter, because they are far away anyway. The question is whether a vector near the tenth place is pushed below place $R$. For this, only the errors of the *near* vectors count, and how many others lie within such an error.

The laboratory shows it for 20,000 vectors and codes of 16 bytes. Over all vectors, the error has a standard deviation of 2.44. Among the 200 nearest of each query it is only 0.88. The tenth neighbour has a squared distance of 8.8. If we simply take the best ten by code, we have 72 percent of the neighbours, with $R=50$ it is 99.7, and with $R=200$ all. A simple model that adds independent noise of 0.88 predicts 71, 99.4 and 100. With the noise of 2.44, we would have expected to need far more. With codes of 8 bytes, the values are 49, 91 and 100 percent.

```python
import numpy as np
from sklearn.cluster import KMeans
# Re-ranking depth forced by product quantization. PQ with m sub-vectors of 256 centroids each on
# 20,000 vectors of dimension 64 (intrinsic dimension 16); asymmetric distances (exact query, coded data).
# Recall@10 when the top R by PQ distance are re-ranked exactly, against a prediction from the error band:
# items whose true squared distance lies within z * sd(error) of the 10th neighbour's compete for the top.
rr_rng = np.random.default_rng(8203)
rr_N, rr_D = 20_000, 64
basis = np.linalg.qr(rr_rng.standard_normal((rr_D, 16)))[0]
X = rr_rng.standard_normal((rr_N + 200, 16)) @ basis.T + 0.05 * rr_rng.standard_normal((rr_N + 200, rr_D))
X, Q = X[:rr_N], X[rr_N:]
d_true = (Q**2).sum(1)[:, None] - 2 * Q @ X.T + (X**2).sum(1)[None]
order = np.argsort(d_true, axis=1); top10 = order[:, :10]
for m in [16, 8]:
    sub = rr_D // m; d_pq = np.zeros_like(d_true)
    for j in range(m):
        Xs = X[:, j * sub:(j + 1) * sub]
        km = KMeans(256, n_init=1, max_iter=20, random_state=j).fit(Xs)
        code = km.cluster_centers_[km.labels_]
        Qs = Q[:, j * sub:(j + 1) * sub]
        d_pq += (Qs**2).sum(1)[:, None] - 2 * Qs @ code.T + (code**2).sum(1)[None]
    err = d_pq - d_true; sd = err.std()
    rows = []
    for R in [10, 50, 200, 1000]:
        cand = np.argsort(d_pq, axis=1)[:, :R]
        rows.append(f"R={R}: {np.mean([np.isin(top10[i], cand[i]).mean() for i in range(len(Q))]):.3f}")
    # Model: estimated distance = true distance + independent noise with the error sd among near items.
    near = order[:, :200]                                          # error spread among the 200 nearest
    sd_q = np.take_along_axis(err, near, axis=1).std(axis=1, keepdims=True)
    d_model = d_true + sd_q * rr_rng.standard_normal(d_true.shape)
    mod = []
    for R in [10, 50, 200, 1000]:
        cand = np.argsort(d_model, axis=1)[:, :R]
        mod.append(f"{np.mean([np.isin(top10[i], cand[i]).mean() for i in range(len(Q))]):.3f}")
    d10 = np.take_along_axis(d_true, order[:, 9:10], axis=1)
    print(f"m={m:2d} ({m} bytes/vector): error sd {sd:.2f}, 10th-neighbour squared distance {d10.mean():.2f}; "
          f"local error sd {sd_q.mean():.2f}; recall@10 " + ", ".join(rows) + f"; independent-noise model " + ", ".join(mod))
```

So the recipe is: take real queries, measure the error of the codes for the true neighbours and their surroundings, and choose $R$ from this. The average error over all vectors, which training programs report, misleads.

## Graph indexes

### Walking from neighbour to neighbour

You are looking for a house in an unknown town and may only ask people for the way. Each person knows their neighbours and points to the one who lives nearest to the house. You go there and ask again. When nobody knows a nearer one, you are probably there.

A **graph index** does the same. Each vector is a point and has links to some others. The search starts at some point, calculates the distances of its linked points to the query, and moves to the nearest. It stops when no link leads nearer.

Links to near points alone are not enough. Put 101 points on a line, from 0 to 100, and link each with the next. From 0 to 57 we need 57 steps. Now add links to the points at a distance of 10. We go 10, 20, 30, 40, 50, 60, and then back 59, 58, 57. These are nine steps. The long links cross the space, and the short ones find the exact place. Kleinberg (2000) showed that such a walk is fast only if the lengths of the links are mixed in the right proportion. If there are too few long ones, we creep. If there are too many, we jump around the goal and do not hit it.

A single walk can end in a dead end. So we do not remember one point but the best $ef$ found so far. We always expand the best one that has not been expanded yet. We stop when the best open point is worse than all $ef$ kept ones. This is a **beam search**. With a larger $ef$, more is found and more is calculated.

### Building HNSW step by step

**HNSW** (Malkov and Yashunin, 2018) is the most used graph. Its long links come from several layers. The bottom layer contains all points. The next contains about one of $M$, the next one of $M^2$, and so on. In a layer with few points, even the nearest neighbours are far away, so the links are long. The search begins at the top, walks to the nearest point there, goes down one layer, and continues. It is like a motorway, a main road and a street.

A new point is inserted in four steps.

First, draw its highest layer at random. With a random number $u$ between 0 and 1, the layer is $-\ln u/\ln M$, rounded down. It is at least 1 if $u<1/M$, at least 2 if $u<1/M^2$, and so on. This gives exactly the shares above.

Second, walk down from the top to this layer, each time to the nearest point.

Third, in each layer from there to the bottom, find the nearest points with a beam of the width $ef_{\text{build}}$, and choose at most $M$ of them as links. Here comes the important detail. We do not simply take the nearest. Go through the candidates from near to far, and keep one only if it is *not nearer to an already kept one than to the new point*. Otherwise we can reach it through the kept one. An example: the new point is $(0,0)$, and the candidates are $(1,0)$, $(2,0.2)$ and $(0,1.5)$. The first is kept. The second is 2.01 away from us but only 1.02 from the first, so it is dropped. The third is 1.5 away from us and 1.8 from the first. It is kept. So the links go in different directions, and this keeps separated groups connected.

Fourth, add the links in the other direction too. If a point now has too many, thin its list by the same rule. The bottom layer allows $2M$ links.

The laboratory contains a complete HNSW in about 60 lines. With 4,000 points and $M=8$, the layers have 4,000, 511, 72, 8 and 2 points.

| $`ef`$ | Neighbours found | Distances calculated |
|---|---|---|
| 10 | 81.8 % | 152 |
| 20 | 93.4 % | 221 |
| 40 | 98.5 % | 350 |
| 80 | 99.8 % | 567 |

Look at the steps. From 82 to 93 percent costs 45 percent more, and from 98.5 to 99.8 costs 62 percent more. The last percents are expensive in every index.

### Parameters and memory

$M$ is the number of links. Common values are 16 to 64. $ef_{\text{build}}$ determines how carefully the graph is made, for example 100 to 500. Both are fixed at building time. $ef$ for the search can be changed for each query. So on a running system, $ef$ is the only quick knob.

The bottom layer needs $2M$ links of 4 bytes per point. For $M=16$ this is 128 bytes. The upper layers together hold only $1/(M-1)$ as many points and need little. The full vectors must also be in memory, because each step calculates real distances at random places. With 768 numbers of 2 bytes, a vector has 1,536 bytes, so the links are a small part. If the vectors are compressed to 96 bytes, the links are the larger part.

### Are the layers necessary?

In our laboratory we also searched only in the bottom layer, from the same starting point. The result was the same: 93.4 percent with 218 distances instead of 221. Munyampirwa et al. (2025) report this for 13 larger collections with many dimensions. Their explanation is hubness. Some points are neighbours of very many others and are linked to distant regions. So the bottom layer has its own motorways. Without the upper layers, an index needs less memory. In few dimensions, where hubs are rare, the layers help.

### Why greedy search on a graph finds neighbours, and when it cannot

The walk succeeds if from each point some link leads nearer to the goal. Then the graph is **navigable**. A graph in which each point is linked only to its nearest neighbours is usually *not*. If the data consist of separate groups, all links stay inside the groups. A search that starts in the wrong group never leaves it.

The laboratory shows this with 4,000 points in 30 separate groups. The graph of the 16 nearest neighbours finds 3.5 percent. If we apply the rule of the kept links to near candidates only, it is still 3.5 percent. If the candidates also contain some distant points, the rule keeps a few of them, and the search finds 100 percent, with fewer links than before.

```python
import numpy as np, heapq
# Graph indexes: a k-NN graph versus graphs pruned by the alpha-rule of DiskANN's RobustPrune.
# Candidates for pruning: each node's 48 nearest plus 48 random nodes (standing in for the far nodes that
# DiskANN's construction meets on its search paths). 4,000 points in 30 well-separated clusters
# (dimension 16); greedy beam search (width 32) from node 0.
gi_rng = np.random.default_rng(8204)
gi_N, gi_R = 4_000, 16
cent = 6 * gi_rng.standard_normal((30, 16))
P = cent[gi_rng.integers(0, 30, gi_N + 200)] + gi_rng.standard_normal((gi_N + 200, 16))
P, Q = P[:gi_N], P[gi_N:]
D = np.sqrt(np.maximum((P**2).sum(1)[:, None] - 2 * P @ P.T + (P**2).sum(1)[None], 0))
def gi_prune(p, cand, alpha):
    cand = sorted(set(cand) - {p}, key=lambda c: D[p, c]); out = []
    while cand and len(out) < gi_R:
        s = cand.pop(0); out.append(s)
        cand = [c for c in cand if alpha * D[s, c] > D[p, c]]      # drop c if s already covers it
    return out
def gi_build(alpha, far=True):
    nbr = np.argsort(D, axis=1)[:, 1:49]
    G = [gi_prune(p, list(nbr[p]) + (list(gi_rng.choice(gi_N, 48, replace=False)) if far else []), alpha)
         for p in range(gi_N)]
    for p in range(gi_N):                                            # add reverse edges, re-prune if too many
        for q in list(G[p]):
            if p not in G[q]:
                G[q] = G[q] + [p] if len(G[q]) < gi_R else gi_prune(q, G[q] + [p], alpha)
    return G
def gi_search(G, q, ef=32, k=10):
    dist = lambda i: float(np.linalg.norm(P[i] - q))
    seen = {0}; d0 = dist(0); cand = [(d0, 0)]; best = [(-d0, 0)]; comps = 1; hops = 0
    while cand:
        d, u = heapq.heappop(cand)
        if d > -best[0][0] and len(best) >= ef: break
        hops += 1
        for v in G[u]:
            if v in seen: continue
            seen.add(v); dv = dist(v); comps += 1
            if len(best) < ef or dv < -best[0][0]:
                heapq.heappush(cand, (dv, v)); heapq.heappush(best, (-dv, v))
                if len(best) > ef: heapq.heappop(best)
    return [v for _, v in sorted((-a, b) for a, b in best)][:k], comps, hops
knn = [list(r) for r in np.argsort(D, axis=1)[:, 1:gi_R + 1]]
true10 = np.argsort(np.sqrt(((Q[:, None] - P[None])**2).sum(-1)), axis=1)[:, :10]
gi_graphs = {"k-NN graph (16 nearest)": knn, "pruned, near candidates only": gi_build(1.2, far=False),
             "pruned, alpha = 1.0": gi_build(1.0), "pruned, alpha = 1.2": gi_build(1.2)}
for name, G in gi_graphs.items():
    res = [gi_search(G, Q[i]) for i in range(len(Q))]
    rec = np.mean([np.isin(true10[i], res[i][0]).mean() for i in range(len(Q))])
    deg = np.mean([len(x) for x in G])
    print(f"{name:24s}: mean degree {deg:5.2f}; recall@10 {rec:.3f}; distance computations {np.mean([r[1] for r in res]):6.0f}; "
          f"nodes expanded {np.mean([r[2] for r in res]):5.1f}")
```

**Vamana**, the graph of DiskANN, uses the rule with a factor $\alpha$. A candidate is dropped only if $\alpha$ times its distance to a kept point is at most its distance to us. Take the kept point $(1,0)$ and the candidate $(1.1,1.0)$. It is 1.005 away from the kept one and 1.487 from us. With $\alpha=1$ it is dropped. With $\alpha=1.5$ we compare $1.51$ with $1.487$, and it is kept. So a larger $\alpha$ gives more and longer links. Each step then gets nearer by at least a certain factor, and the walk is shorter. In memory, this is hardly noticeable. On a disk, where each step costs a read, it matters.

There is no guarantee for all data. Indyk and Xu (2023) constructed collections in which HNSW and similar graphs must visit a share of all points before they find any of the five nearest. They could prove fast search only for a slowly built version of DiskANN and data with a small intrinsic dimension. So a graph is a very good practical method, and its quality must be measured.

### Graphs on disk

A solid-state disk is about 25 times cheaper per byte than memory, and one read takes about 100 microseconds. An HNSW that lies on a disk would need hundreds of reads one after the other.

**DiskANN** (2019) reduces them. Short codes of all vectors stay in memory and tell the way. On the disk, each block contains the full vector of a point *and* its links. So one read brings both. The search reads the blocks of the best four open points at the same time. For 40 expanded points, these are 10 rounds of 100 microseconds, or 1 millisecond. The full vectors that were read on the way are used for the exact order at the end. A billion vectors fit on one machine in this way.

## Choosing an index

| Situation | First choice |
|---|---|
| Up to about 1 million vectors, or a few hundred candidates | Compare with all |
| Up to some 100 million, enough memory, single quick queries | HNSW, with 8-bit numbers |
| Hundreds of millions to billions, little memory | IVF with short codes and re-ranking, or DiskANN |
| Many queries at the same time on accelerators | Compare with all, IVF-PQ, or a graph for GPUs |
| Strong filters | Separate parts, or a scan of the allowed vectors |
| Many small collections that are rarely used | IVF on cheap object storage (below) |
| Constant changes | IVF with divided cells, or a graph with repair |

Three quantities are always exchanged: how much is found, how long it takes, and how much memory is needed. And there is a fourth that is often forgotten, the cost of building and changing. HNSW for a billion vectors can take many hours to build.

How much must be found? This depends on what follows. If a ranking model takes the best 500 and shows 10, then finding 90 percent of the 500 is usually enough, because the missing ones are mostly at the end of the list. If we look for forbidden pictures, a missed one is a failure. Test it: replace the index by exact search for some users. If the final result does not improve, more recall is not worth its price.

### Tuning by experiment

A method for finding the settings, with invented numbers. We have 40 million vectors and need recall 0.95 at the ten best within 10 milliseconds for 99 percent of the queries.

First we take 2,000 real queries and calculate their true neighbours by comparing with everything. This takes some minutes and is done once per version of the data. Then we build an HNSW with $M=16$ and one with $M=32$ from the same data. For each, we try $ef=20,40,80,160,320$ under the traffic that we expect and note recall and the 99th percentile. Suppose that $M=16$ reaches 0.95 at $ef=160$ with 9 milliseconds, and $M=32$ at $ef=80$ with 6 milliseconds. The second needs $16\cdot2\cdot4=128$ more bytes per vector, or 5 GB. If the memory is there, we take it.

Then come the hard cases: the same measurement for each language, for queries with strong filters, and with 20 percent tombstones. The setting is chosen for these and not for the average. In the end we write down the settings together with the version of the data, because both belong together.

### Queries that look different from the data

Somebody types “red wooden chair” and searches among *pictures*. The model gives texts and pictures vectors in the same space. But the text vectors usually lie in a region of their own, away from the pictures. For a graph this is unpleasant. Its links were chosen so that one walks well from picture to picture. The true neighbours of a text can be pictures that are far apart from each other, so no short walk connects them. The same index can then find 99 percent for picture queries and 80 for text queries.

So test with the kind of queries that will really come. Open more cells or use a larger $ef$ for text queries. Newer graphs are built with a sample of real queries: two pictures that are both near the same query get a link, even if they are far apart.

### Building a very large index

An HNSW is built by one insertion after the other, and each is a search with the width $ef_{\text{build}}$. If one insertion takes 1 millisecond on one processor core, a billion take a million core seconds, which is 4.3 hours on 64 cores if they work in parallel without loss. In reality it is longer, because memory becomes the limit.

If the data do not fit into memory, they are divided with $k$-means into overlapping parts. Each vector goes into its *two* nearest parts. A graph is built for each part, and then the links of each vector from its two graphs are joined. The vectors that belong to two parts connect the graphs. DiskANN uses this method.

## Filtering

### Four ways

“Similar chairs, but in stock, below 100 euros, and deliverable to Italy.” Almost every real query has such conditions. Let $s$ be the share of vectors that fulfil them.

**Search first, filter afterwards** (post-filtering). Take the best $k'$ and remove what is not allowed. On average, $sk'$ remain. For ten results at $s=0.01$, we need at least 1,000. With $s=0.001$, the best 100 contain 0.1 allowed ones on average. The user sees an empty page, although good results exist.

**Filter first, then compare** (pre-filtering). An ordinary database index gives the list of allowed vectors, and we compare with all of them. This is exact. With one million vectors and $s=0.01$, these are 10,000 comparisons, which is nothing. With $s=0.5$ of a billion, it is too much.

**Filter during the search.** An IVF skips forbidden vectors inside the cells. This is simple and robust. In a graph it is delicate, as we will see.

**Separate parts.** If each query names a customer, each customer gets an index of their own. The filter then costs nothing, and data of different customers never mix.

A good system chooses for each query. It estimates $s$ from statistics. If the allowed set is small, for example below 50,000, it compares with all of them. If $s$ is large, it searches first and filters afterwards. Studies from 2026 of databases with vector functions found that the automatic choice is often wrong: the system uses the approximate index although a complete comparison would be just as fast and exact.

### When filter and query are related

The calculation with $s$ assumes that the filter has nothing to do with the query. This is often false. Somebody searches for “winter boots” with the filter “colour: red”. Few boots are red, while red dresses are common. Near the query, the share is much smaller than $s$. Then even a generous $k'$ is not enough. The opposite is helpful: with the filter “category: shoes”, almost all near vectors are allowed.

So measure with real pairs of query and filter. Random filters, as in many benchmarks, look too good.

### Filtering inside a graph: percolation and two-hop expansion

First the numbers for post-filtering, exactly. If each candidate is allowed with probability $s$, the number of allowed ones follows a binomial distribution. We want at least 10 allowed ones with 99 percent certainty. For $s=0.1$ this needs 183 candidates and not 100, and for $s=0.01$ it needs 1,874 and not 1,000. So plan almost twice the simple value.

Now the graph. Suppose that we simply do not step on forbidden points. A point with 16 links has on average $16s$ allowed ones. For $s=0.3$ these are 4.8, and the walk goes on. For $s=0.03$ it is 0.5. Most points have no allowed link at all, and the walk ends at once. The allowed points form many small islands.

This change is sudden. Imagine that each point passes a message to its allowed neighbours. If each reaches more than one *new* point on average, the message spreads through everything. If it is less than one, it dies out. The theory of this threshold is called **percolation**. For a search, we need clearly more than one, because it must not only spread but also find a good way.

**ACORN** (Patel et al., 2024) looks two steps ahead: it jumps over forbidden points to the neighbours of the neighbours. Then there are up to $16\cdot16=256$ candidates, and even with $s=0.03$ about 8 are allowed. The price is more points to check.

The laboratory uses the graph from above with random filters.

```python
import numpy as np, heapq
from collections import deque
# Filtered search on the alpha = 1.2 graph. Each node passes the filter with probability s, independently
# of its position. (1) Post-filter: unfiltered beam search, then drop failing nodes. (2) In-graph filter:
# traverse passing nodes only. (3) Two-hop expansion (as in ACORN): from a node, consider passing nodes
# among its neighbours and its neighbours' neighbours. Also: share of passing nodes reachable from the entry
# through passing nodes only.
fs_rng = np.random.default_rng(8205)
G = gi_graphs["pruned, alpha = 1.2"]
def fs_search(q, ok, mode, ef=32, k=10):
    dist = lambda i: float(np.linalg.norm(P[i] - q))
    entry = 0 if mode == "post" else int(np.flatnonzero(ok)[0])
    seen = {entry}; d0 = dist(entry); cand = [(d0, entry)]; best = [(-d0, entry)]; comps = 1
    while cand:
        d, u = heapq.heappop(cand)
        if d > -best[0][0] and len(best) >= ef: break
        nb = G[u] if mode != "two-hop" else list(dict.fromkeys(G[u] + [w for v in G[u] for w in G[v]]))
        for v in nb:
            if v in seen or (mode != "post" and not ok[v]): continue
            seen.add(v); dv = dist(v); comps += 1
            if len(best) < ef or dv < -best[0][0]:
                heapq.heappush(cand, (dv, v)); heapq.heappush(best, (-dv, v))
                if len(best) > ef: heapq.heappop(best)
    res = [v for _, v in sorted((-a, b) for a, b in best)]
    return [v for v in res if ok[v]][:k], comps
for sel in [0.3, 0.1, 0.03]:
    ok = fs_rng.random(gi_N) < sel
    entry = int(np.flatnonzero(ok)[0]); reach = {entry}; dq = deque([entry])
    while dq:
        u = dq.popleft()
        for v in G[u]:
            if ok[v] and v not in reach: reach.add(v); dq.append(v)
    out = []
    for mode in ["post", "in-graph", "two-hop"]:
        rec, comp = [], []
        for i in range(len(Q)):
            dq_ = np.linalg.norm(P - Q[i], axis=1); dq_[~ok] = np.inf
            truth = np.argsort(dq_)[:10]; got, c = fs_search(Q[i], ok, mode)
            rec.append(np.isin(truth, got).mean()); comp.append(c)
        out.append(f"{mode} recall {np.mean(rec):.3f} ({np.mean(comp):.0f} distances)")
    print(f"selectivity {sel:4.2f}: passing nodes reachable through passing nodes {len(reach) / ok.sum():.2f}; " + "; ".join(out))
```

| Share allowed | Filter afterwards (beam of 32) | Only allowed steps | Two steps ahead |
|---|---|---|---|
| 30 % | 84 % found | 73 % | 100 % |
| 10 % | 32 % | 0.4 % | 97 % |
| 3 % | 9 % | 0.9 % | 74 % |

At 30 percent, 97 percent of the allowed points can still be reached from the start. At 10 percent, almost none can. For this small collection, 3 percent are 120 points, and one should simply compare with all 120.

In a real database, the work of looking up the *filter* can be larger than calculating distances. A two-step search checks many thousands of rows for permission, and each may lie on another page of the disk. So keep the filter columns as compact bit lists in memory.

### Permission is not a preference

“Only documents that this user may read” looks like any other filter. But a missing red chair is annoying, and a visible salary list is a disaster. So the check must be exact, made for every result, and based on the current rights (Chapter 88). Separate indexes for separate customers are the safest form. Even the *number* of hidden results or a changed waiting time can reveal something, so do not report “3 results hidden”.

## Sharding and replication

If the index does not fit on one machine, it is divided into **shards**. The usual way puts each vector on a random shard. A query goes to all shards, each returns its best, and the results are merged.

How many must each shard return? We want the best 100 from 8 shards. On average each holds 12.5 of them, with a standard deviation of 3.3. If each returns 25, the probability that some shard should have returned more is about 0.15 percent. So 25 each are almost always enough, and 200 candidates are merged instead of 800. If the result must be exact, each returns 100.

The query waits for the slowest shard. If each is slow in 1 percent of the cases, then at least one of 8 is slow in $1-0.99^8=7.7$ percent. Send a second request to a copy when the first is late (Chapter 69), or answer without the late shard and note it.

The other way puts whole cells on a shard. Then only some shards are asked. This saves work, but popular regions overload their machine. And if the distribution of queries changes, the vectors must be moved.

Each shard has several copies (**replicas**) for more queries and for failures. Note the difference: more shards make each query do less work per machine, and more copies allow more queries.

## Freshness and deletion

### Base and delta

A large index is built once per day. A chair that arrives now must be found now. So new vectors go into a second, small index, the **delta**. It is small enough to compare with everything. A query searches both and merges the results. At night, the delta is worked into a new base.

A changed vector is a deletion and an insertion. The old version is in the base and the new one in the delta. If both match the query, only the new one may appear. So each item has a version number.

**Deletions** are first only marked, with a **tombstone**. The point stays in the index but is removed from each result. This works at once. But if 40 percent of the points are marked, a search for ten finds only six living ones, and it has done the work for ten. So search for more, and clean up regularly.

### What deletion does to a graph

Could we cut the point out of the graph? Its links are then missing as bridges for others. The laboratory deletes 40 percent of the points of its HNSW and searches with $ef=20$. If they are only marked, 90.0 percent of the living neighbours are found, instead of 93.4 before. If they are cut out, it is 80.8. If each point that loses a neighbour may choose new links among the neighbours of that neighbour, it is 91.1, and the memory is free again. This **repair** is the idea of FreshDiskANN (2021).

Without repair the damage grows slowly. A study of HNSW with constant replacement found that after 3,000 rounds 3 to 4 percent of the points could no longer be reached from anywhere (2024). A larger $ef$ does not bring them back. So count the unreachable points from time to time: start at the entry, follow all links, and see what is missing.

If something must be deleted for legal reasons, a mark is not enough. The vector must also leave the base, the copies, the caches and the stored versions, and the next build must not bring it back from an old source.

### Practice with a fresh index update

The base contains A, B and C. Since then, A was deleted, B has got a new vector, and D is new. The user may read B and D. For their query, the scores in the base are A 0.99, B 0.96 and C 0.97. In the delta, the new B has 0.70 and D 0.83.

A naive merge returns A, C and the old B. All three are wrong. A is deleted, the old B is replaced, and C is forbidden. Right is D, then the new B. These are errors of *correctness* and have nothing to do with approximate search.

### Test a compacted index and a rollback against the same answer

After the nightly build, the same query must give the same answer. And if the new base is bad and we go back to the old one, the deletions and rights must *not* go back. The list of deletions and the current rights lie outside the base and are always applied in their newest state.

```python
base = {"A": 0.99, "B": 0.96, "C": 0.97}
delta = {"B": 0.70, "D": 0.83}
deleted, allowed = {"A"}, {"A", "B", "D"}

def eligible_scores(snapshot, updates, hidden, readable):
    merged = snapshot | updates
    return {item: score for item, score in merged.items()
            if item in readable and item not in hidden}

def best_two(scores):
    return sorted(scores, key=lambda item: (-scores[item], item))[:2]

current = eligible_scores(base, delta, deleted, allowed)
assert best_two(current) == ["D", "B"]
compacted = {"B": 0.70, "C": 0.97, "D": 0.83}
assert eligible_scores(compacted, {}, deleted, allowed) == current
older_base = {"A": 1.0, "B": 0.95, "C": 0.98, "retired": 0.92}
assert eligible_scores(older_base, delta, deleted, allowed) == current
assert eligible_scores(base, delta, deleted, {"D"}) == {"D": 0.83}
```

Run such a test with every release. Use cases in which each forbidden entry would win without the check.

### Writing safely

A new vector is first written to a log on several disks. Only then does the service answer “stored”. If the machine fails, the delta is built again from the log. Does the user see their own new document at once? If this is required, the search must wait until the delta has read the log up to this entry, or it searches the newest part of the log directly. Otherwise say honestly that new entries appear within some seconds.

## One query through the whole service

A user of a shop photographs a chair. We follow the request through a service with one billion vectors, IVF with one-bit codes in memory, and full vectors on disk. The times are typical orders of magnitude.

The picture is made small and goes to the model, which returns a vector with 768 numbers, its version and the length 1. This takes 8 milliseconds and is the longest step of all. The service checks that the version fits the index. It reads the filter: in stock, deliverable to Italy, visible for everybody. The statistics say that 30 percent of the items fulfil it. So it will search with the filter inside the cells.

The request goes to four shards at the same time. On each, the vector is rotated and compared with 25,000 centres, and 15 cells are chosen. Their 150,000 codes are read. For each, one bit in a list says whether the item is allowed, and 45,000 remain. Their estimated similarities are calculated, and with the error bound only 90 could still belong to the best 20. The 90 full vectors are read from the disk and compared exactly. The shard returns 20 items with their scores. All this takes 3 milliseconds. The delta with the 200,000 newest items is compared completely at the same time.

The coordinator merges the lists. One chair was deleted a minute ago and is removed by the list of tombstones. One item appears twice, in the old version from the base and in the new one from the delta. The new one stays. Three sellers offer the same chair with the same picture, so their vectors are almost equal. Only one of them is shown, with the note “3 offers”. For the best 100, price and stock are checked again in the main database, because they change every second.

Then a ranking model sorts the 100 by more properties, and the user sees 20 chairs after about 40 milliseconds. A record is written: the version of model and index, the number of opened cells, and the results. One of a thousand such records goes to the audit, which compares it with an exact search at night.

## Encoders, versions, and reindexing

A vector has a meaning only together with the model that made it. The vectors of version 1 and version 2 of a model cannot be compared, even if they have the same length. The search still returns something, and it is nonsense.

So a new model means: calculate all vectors again, build a second index beside the first, keep both up to date, compare the quality, and then switch the model for the queries and the index *at the same moment*. The old pair stays ready for a way back. Each query carries the version of its model, and the index refuses a wrong one.

What does it cost? For 1 billion texts of 200 tokens, and a machine that processes 100,000 tokens per second, this is $2\cdot10^{11}/10^5=2$ million seconds, or 23 days on one machine. With 50 machines it takes 11 hours. Because this is expensive, one often improves only the model for the queries and leaves the stored vectors as they are. Another way trains the new model so that its vectors also fit the old ones (**backward-compatible** training).

Some models are trained so that the first 256 of 1,024 numbers are already a usable vector (**Matryoshka** embeddings, Chapter 34). Then the short part can choose candidates and the full vector can sort them.

### The index as a teacher

A model for vectors learns from pairs: a query, a good item, and some bad ones. If the bad ones are chosen at random, they are too easy. For “light running shoes”, a refrigerator teaches nothing. So one takes the items that the *current* index returns near the top and that are not known as good, **hard negatives**. There is a danger: some of them are good and nobody has marked them. Then the model is punished for being right. So leave out the first few places, or let a stronger model check them. After the training, the index must be built again, and the new index gives new hard examples.

### Vectors are not anonymous

It is tempting to treat vectors as harmless numbers. But a model can be trained to rebuild much of a text from its vector. So a vector of a confidential document needs the same protection as the document: the same rights, encryption, and deletion. This matters when vectors are sent to an outside service.

## Hardware

In vector search, most of the time is spent reading memory and not calculating. Take a query that must read 6.4 MB of codes. With 300 GB per second, this takes 21 microseconds of the whole machine, or at most 47,000 queries per second. So a code of half the size doubles the speed. Only when the codes are very short does the calculation itself become the limit.

**Processors** (CPUs) have much memory and serve single queries quickly. Graphs, with their jumps, suit them. **GPUs** read ten times faster but have less memory. They are best when many queries come together: comparing with everything, IVF-PQ, or building graphs. CAGRA (2023) is a graph made for GPUs. A common mixture builds the graph on a GPU and serves it on CPUs.

### Search on object storage

The cheapest storage is **object storage**, such as S3. Per gigabyte it costs about a hundredth of memory. But one read takes about 100 milliseconds, although many can run at the same time. A graph search with 40 steps one after the other would take 4 seconds. An IVF needs only a few rounds: load the centres, then load all chosen cells at once.

The company turbopuffer has described such a system in detail (2026). It is a good exercise to follow its numbers. Vectors have 1,024 numbers of 2 bytes, which are 2 KB. A cell holds 100 vectors. 100 cells have a common centre, 100 of these again, and so on. So the centres form a tree. A one-bit code of a vector has 128 bytes.

A query opens 500 cells on each level, which are 50,000 vectors. Their codes have $50000\cdot128=6.4$ MB. If the codes lie in memory with 300 GB per second, 47,000 queries per second are possible. The upper levels are so small that they even fit into the cache of the processor. After the codes, less than 1 percent of the vectors are still in question, thanks to the known error of the codes. These 500 full vectors have 1 MB and are read from a local disk with 10 GB per second, so 10,000 queries per second are possible. Without the codes, 100 MB would have to be read from the disk per query, and only 100 queries per second would be possible. In practice they measured about 1,000 to some thousand queries per second, because now the *calculation* is the limit.

If the data are only in object storage, the first query needs three to four rounds, or about 400 milliseconds. After that, the used parts are on the local disk. This fits a product with a million small customers of whom only a few are active.

## Evaluation and operations

### Measuring what is found

**Recall at $k$** is the share of the true $k$ nearest neighbours that the index returns. If six of ten are found, it is 0.6. The truth comes from comparing a sample of real queries with everything.

This says how good the *index* is. It does not say whether the neighbours are useful. If the results look bad, first look at the exact neighbours. If these are bad too, the model is the problem, and no parameter of the index helps.

Do not look only at the average. An index with an average of 0.95 may find everything for 90 percent of the queries and only half for the others. These others may all come from one country or language. Report the share of queries below 0.8, and report groups separately. Sometimes the missing ones are nearly as close as the found ones. For products this may be harmless, so also compare the distances.

A fair comparison shows a curve: for each setting, recall against queries per second at the same number of threads. A single point can be chosen to please.

### In operation

Every hour, take some queries, compare them with everything in the background, and calculate the recall. It falls slowly when the data change, and nobody notices without this test. Watch in addition the age and size of the delta, the share of tombstones, the sizes of the cells, the unreachable points, the time of each shard, and the distribution of the best scores. If the best score falls suddenly from 0.8 to 0.3, the models of query and index probably do not match.

A new index first answers copies of real queries in the background. Then it gets 1 percent of the users, and then all.

| Observation | First suspicion | Test |
|---|---|---|
| Fewer than ten results | Filter after the search | Share of allowed vectors; exact search with the filter |
| Recall falls over weeks | Data have changed, or many tombstones | Cell sizes; unreachable points |
| Recall bad for one group only | Group is poorly connected or lies in few cells | Recall per group |
| Recall good, results useless | Model or measure | Look at the exact neighbours |
| All scores suddenly low | Two versions mixed | Version of query and index |
| Average fast, 99th percentile slow | One slow shard, or some very large cells | Times per shard; sizes of cells |
| A deleted item appears | Old copy or cache | The test with A, B, C and D |

## Research state, 2023–2026

**Codes with known error.** RaBitQ (2024) and its versions with several bits have replaced PQ in several systems, because the error can be calculated instead of guessed.

**Limits of graphs.** The bad cases of Indyk and Xu (2023) and the finding that the layers of HNSW are often unnecessary (2025) have changed the picture. We still do not have a good theory for real data.

**Filters.** ACORN and its successors walk through allowed points only. Studies in real databases (2026) show that the best method depends on the share allowed, on the relation between filter and query, and on the cost of reading rows. A system that chooses reliably does not exist yet.

**Changes.** SPFresh divides cells during operation, and newer versions of DiskANN repair the graph at each deletion.

**Cheap storage.** Object storage with a tree of centres allows collections with 100 billion vectors.

**Several vectors per document** give better results and need more space. Chapter 34 explains how they are reduced to one.

**Is vector search needed at all?** Agents that search with several keyword queries, one after the other, do without vectors in some tasks, above all in program code. For questions in other words or languages, vectors remain better. Often both are combined.

## Capacity planning

One billion vectors with 768 numbers, 2,000 queries per second, 99 percent of the answers within 20 milliseconds, and at least 90 percent of the ten nearest found.

**Everything in memory.** The vectors with 2 bytes per number need 1.54 TB. HNSW with $M=32$ adds 256 bytes per vector, or 0.26 TB. Together 1.8 TB. With 8 bits per number it is 1.02 TB. Machines with 512 GB, of which 400 are used, would be five and three. With two copies, we need ten or six.

**Codes in memory.** One bit per number is 96 bytes. With 8 bytes for the identifier and 8 for two correction values, a vector needs 112 bytes, and all together 112 GB. This fits on one machine. The full vectors lie on its disks, 1.54 TB.

What does a query cost? We take 100,000 cells of 10,000 vectors and open 50. This is an assumption that must be tested. The codes of 500,000 vectors have 56 MB. At 200 GB per second, this takes 0.28 milliseconds of the whole machine, so at most 3,600 queries per second. For the 2,000 that we need, one machine would be at 56 percent. This is too much for steady times, and a failure would stop everything. With three machines, each has a third of the load, about 19 percent, and if one fails, 28.

Then up to 300 full vectors are read from the disk for each query. These are 600,000 reads per second for all, or 200,000 per machine. A good disk can do 500,000 to a million. It works, with two disks per machine for safety.

**Choice.** Three machines with codes and disks instead of six or ten with much more memory. If the time had to be below 2 milliseconds, we would take HNSW in memory.

## Worked design: near-duplicate images and videos

**Task.** “Find copies of images and videos among billions of items, even if they were cut, compressed or marked.” *(Reported: OpenAI, PracHub, 2025. The numbers below are ours.)*

**Clarify.** What happens with a hit? If the upload is blocked, a false alarm is serious. If somebody looks at it, it is less so. We assume 5 billion images, 10 million uploads per day (116 per second, 500 at the peak), and an answer within 200 milliseconds.

**Three levels of similarity.** Identical files are found by a normal hash. Slightly changed ones are found by a **perceptual hash**: make the image very small and grey, and store for each cell whether it is brighter than its neighbour. Two such 64-bit numbers differ in few bits after compression. Cut or turned images need a learned vector, from a model trained to give the same image after changes almost the same vector.

**Index.** A vector has 256 numbers. The one-bit code with corrections and identifier has 48 bytes, so 5 billion need 240 GB. We take four shards of 60 GB, each three times. The full vectors, 512 bytes each, are 2.6 TB on disks. New images go into a delta and are found within seconds, because copies often come in waves.

**The threshold is the heart of the task.** Suppose that the vectors of two *different* images are above the threshold with a probability of only one in a billion. This sounds excellent. But each upload is compared with 5 billion images. So there are 5 false hits per upload on average. A threshold that is good in a test with a million pairs is useless here.

So vectors only choose candidates. The best 50 are checked more precisely: do single points of the two images match, such as corners, in the same geometric arrangement? Suppose that this check passes a false candidate with probability $10^{-5}$. With 50 candidates and 10 million uploads, there are 5,000 false alarms per day. If 2 percent of the uploads are copies and we find 98 percent of them, there are 196,000 true hits. So 97.5 percent of the alarms are right. With $10^{-4}$, it would be only 80 percent.

**Videos.** Take one image per second and look for each. A real copy gives hits in the same video with a constant shift in time: second 10 matches 130, second 11 matches 131. Count hits with the same shift. This is very reliable, because chance does not produce such a line. It also finds a short piece in a long video.

**People who try to escape** mirror the image, add a frame or change the speed. Such changes belong into the training and into the test. Popular templates are the opposite danger: thousands of different jokes on the same picture are not copies. Such centres with very many hits get a stricter check.

**Cost.** For the codes, 12 machines with 128 GB are enough. The vectors must be calculated for 500 images per second at the peak. If one accelerator does 1,000 per second, two are enough, with one as a reserve. The second check with 50 candidates needs $500\cdot50=25{,}000$ comparisons per second at the peak. If one takes 2 milliseconds of a processor core, these are 50 cores. So the whole search is small. The expensive part is the people who look at the appeals.

**Measuring.** Create changed copies of known images and measure how many are found for each kind of change. For false alarms, people check a sample. The two numbers are reported for images, videos and each type of change.

**Appeal.** A blocked person can object, and a person decides. These cases show where the threshold is wrong.

## Implementation laboratory

The first program builds an IVF for 40,000 vectors in 200 cells. Opening 1, 2 and 4 cells finds 65.9, 89.5 and 99.8 percent, while 0.7, 1.2 and 2.0 percent of the vectors are read.

```python
import numpy as np
rng = np.random.default_rng(14)

# Synthetic clustered data: 40,000 vectors in 32 dimensions, 200 queries.
N, d, k = 40_000, 32, 10
centers = rng.normal(size=(80, d)) * 3
X = (centers[rng.integers(0, 80, N)] + rng.normal(size=(N, d))).astype(np.float32)
Q = (centers[rng.integers(0, 80, 200)] + rng.normal(size=(200, d))).astype(np.float32)
def exact_topk(Q, X, k):
    dist = (Q ** 2).sum(1)[:, None] - 2 * Q @ X.T + (X ** 2).sum(1)[None]
    return np.argsort(dist, axis=1)[:, :k]
truth = exact_topk(Q, X, k)
def recall(found):
    return np.mean([len(set(f) & set(t)) / k for f, t in zip(found, truth)])

def kmeans(X, C, iters=15):
    cent = X[rng.choice(len(X), C, replace=False)].copy()
    for _ in range(iters):
        assign = np.argmin((X ** 2).sum(1)[:, None] - 2 * X @ cent.T + (cent ** 2).sum(1)[None], axis=1)
        for c in range(C):
            pts = X[assign == c]
            if len(pts): cent[c] = pts.mean(0)
    return cent, assign

# 1. IVF: recall and vectors scanned as a function of nprobe.
C = 200
cent, assign = kmeans(X, C)
lists = [np.where(assign == c)[0] for c in range(C)]
for nprobe in [1, 2, 4, 8, 16]:
    found, scanned = [], 0
    for q in Q:
        cells = np.argsort(((cent - q) ** 2).sum(1))[:nprobe]
        cand = np.concatenate([lists[c] for c in cells]); scanned += len(cand)
        found.append(cand[np.argsort(((X[cand] - q) ** 2).sum(1))[:k]])
    print(f"IVF nprobe={nprobe:2d}: recall@10 {recall(found):.3f}, vectors scanned per query {scanned / len(Q):7.0f} of {N}")
```

The second compresses vectors of 128 bytes to 16, 8 and 4 bytes. The codes alone find 69, 25 and 8 percent. After an exact comparison of the best 100, it is 100, 81 and 49. If the codes are too short, the neighbours are not among the 100, and no exact comparison brings them back.

```python
# 2. Product quantization: m sub-vectors x 256 centroids = m bytes per vector; asymmetric distances;
# recall with and without exact re-ranking of the top R candidates.
def train_pq(X, m):
    sub = d // m; books, codes = [], np.empty((len(X), m), np.uint8)
    for j in range(m):
        cb, a = kmeans(X[:, j * sub:(j + 1) * sub], 256, iters=8)
        books.append(cb); codes[:, j] = a
    return books, codes
def pq_search(q, books, codes, m, R):
    sub = d // m
    table = np.stack([((books[j] - q[j * sub:(j + 1) * sub]) ** 2).sum(1) for j in range(m)])   # m x 256
    approx = table[np.arange(m)[None, :], codes].sum(1)
    cand = np.argpartition(approx, R)[:R]
    return cand, approx
for m in [4, 8, 16]:
    books, codes = train_pq(X, m)
    no_rerank, rerank = [], []
    for q in Q:
        cand, approx = pq_search(q, books, codes, m, 100)
        no_rerank.append(cand[np.argsort(approx[cand])[:k]])
        rerank.append(cand[np.argsort(((X[cand] - q) ** 2).sum(1))[:k]])
    print(f"PQ m={m:2d} ({m} bytes vs {d * 4} bytes/vector): recall@10 {recall(no_rerank):.3f}, "
          f"with exact re-ranking of top 100 {recall(rerank):.3f}")
```

The third walks through a graph.

```python
# 3. A navigable small-world graph: each node linked to its M nearest neighbours (built exactly here
# for clarity), greedy beam search with width ef from a fixed entry point.
M = 16
sample = 12_000                                   # graph over a subset to keep the build cheap
Xs = X[:sample]
dist2 = lambda a, B: ((B - a) ** 2).sum(1)
neighbours = np.empty((sample, M), int)
for s in range(0, sample, 2000):
    D = (Xs[s:s + 2000] ** 2).sum(1)[:, None] - 2 * Xs[s:s + 2000] @ Xs.T + (Xs ** 2).sum(1)[None]
    neighbours[s:s + 2000] = np.argsort(D, axis=1)[:, 1:M + 1]
long_links = rng.integers(0, sample, (sample, 4))   # a few random long-range links aid navigation
graph = np.hstack([neighbours, long_links])
truth_s = exact_topk(Q, Xs, k)
def beam_search(q, ef, entry=0):
    visited = {entry}; cand = [(float(dist2(q, Xs[[entry]])[0]), entry)]; best = list(cand); evals = 1
    while cand:
        cand.sort(); dcur, cur = cand.pop(0)
        if len(best) >= ef and dcur > sorted(best)[ef - 1][0]: break
        nb = [v for v in graph[cur] if v not in visited]; visited.update(nb); evals += len(nb)
        for dv, v in zip(dist2(q, Xs[nb]), nb):
            cand.append((float(dv), v)); best.append((float(dv), v))
        best = sorted(best)[:max(ef, k)]
    return [v for _, v in sorted(best)[:k]], evals
for ef in [10, 20, 50, 100]:
    res = [beam_search(q, ef) for q in Q]
    rec = np.mean([len(set(f) & set(t)) / k for (f, _), t in zip(res, truth_s)])
    print(f"graph ef={ef:3d}: recall@10 {rec:.3f}, distance evaluations {np.mean([e for _, e in res]):6.0f} of {sample}")
```

The fourth shows the filter after the search. A customer owns 0.1 percent of the vectors. Among the best 1,000 there is on average one of theirs.

```python
# 4. Post-filtering fails for selective filters: each vector belongs to one of T tenants;
# retrieve k' by similarity, then keep the query tenant's items.
T = 1000
tenant = rng.integers(0, T, N)
for over_fetch in [10, 100, 1000]:
    full = np.argsort((X ** 2).sum(1)[None] - 2 * Q[:50] @ X.T, axis=1)[:, :over_fetch]
    q_tenant = rng.integers(0, T, 50)
    returned = [np.sum(tenant[row] == t) for row, t in zip(full, q_tenant)]
    print(f"post-filter with k'={over_fetch:4d}: mean results returned {np.mean(returned):5.2f} of {k} wanted")
# Pre-filtering (search only the tenant's ~40 vectors exactly) always returns min(k, tenant size).
print("pre-filter: mean results returned", np.mean([min(k, np.sum(tenant == t)) for t in rng.integers(0, T, 50)]))
```

### HNSW, deletion and one-bit codes

The last program contains the complete HNSW, the three ways of deleting, and the one-bit codes with their error bound.

```python
# HNSW from nothing: insert, search, delete. Then one-bit codes with an error bound.
import heapq
import numpy as np
rng = np.random.default_rng(8282)

class HNSW:
    def __init__(self, X, M=8, ef_build=48, seed=0):
        self.X, self.M, self.efb = X, M, ef_build; self.links = []; self.entry = None; self.gone = set(); self.count = 0
        r = np.random.default_rng(seed); self.level = (-np.log(r.random(len(X))) / np.log(M)).astype(int)   # few points reach high levels
        for i in range(len(X)): self.insert(i)

    def dist(self, q, ids): self.count += len(ids); D = self.X[ids] - q; return np.einsum("ij,ij->i", D, D)

    def beam(self, q, starts, ef, layer):                      # keep the ef best points seen; always expand the nearest open one
        seen = set(starts); d = self.dist(q, list(starts)); todo = [(a, i) for a, i in zip(d, starts)]; heapq.heapify(todo)
        best = [(-a, i) for a, i in todo]; heapq.heapify(best)
        while todo:
            a, i = heapq.heappop(todo)
            if len(best) >= ef and a > -best[0][0]: break      # the nearest open point is worse than the worst kept one
            new = [j for j in self.links[layer].get(i, ()) if j not in seen]
            if not new: continue
            seen.update(new)
            for b, j in zip(self.dist(q, new), new):
                if len(best) < ef or b < -best[0][0]:
                    heapq.heappush(todo, (b, j)); heapq.heappush(best, (-b, j))
                    if len(best) > ef: heapq.heappop(best)
        return sorted((-a, i) for a, i in best)

    def choose(self, cand, m):                                 # keep a point only if no kept point is nearer to it than we are
        kept = []
        for d, j in cand:
            if len(kept) == m: break
            if not kept or self.dist(self.X[j], kept).min() > d: kept.append(j)
        return kept

    def insert(self, i):
        top = self.level[i]; start = [self.entry] if self.entry is not None else []
        while len(self.links) <= top: self.links.append({})
        if start:
            for l in range(self.level[self.entry], -1, -1):
                if l > top: start = [self.beam(self.X[i], start, 1, l)[0][1]]; continue
                found = self.beam(self.X[i], start, self.efb, l); m = self.M if l else 2 * self.M
                self.links[l][i] = self.choose(found, self.M); start = [j for _, j in found]
                for j in self.links[l][i]:                     # links go both ways; a full list is thinned out again
                    L = self.links[l][j]; L.append(i)
                    if len(L) > m: ds = self.dist(self.X[j], L); self.links[l][j] = self.choose(sorted(zip(ds, L)), m)
        for l in range(top + 1): self.links[l].setdefault(i, [])
        if self.entry is None or top > self.level[self.entry]: self.entry = i

    def search(self, q, k, ef, layers=True):
        s = [self.entry]
        if layers:
            for l in range(self.level[self.entry], 0, -1): s = [self.beam(q, s, 1, l)[0][1]]
        return [i for _, i in self.beam(q, s, ef, 0) if i not in self.gone][:k]

def exact(X, Q, k, skip=()):
    D = (Q ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None] - 2 * Q @ X.T
    if len(skip): D[:, list(skip)] = np.inf
    return np.argsort(D, 1)[:, :k]
A = rng.normal(size=(12, 48)); X = (rng.normal(size=(4000, 12)) @ A).astype(np.float32); Q = (rng.normal(size=(100, 12)) @ A).astype(np.float32)
index = HNSW(X); T = exact(X, Q, 10); recall = lambda idx, T, **kw: np.mean([len(set(idx.search(q, 10, **kw)) & set(t)) / 10 for q, t in zip(Q, T)])
print("points per layer:", [len(l) for l in index.links])
for ef in (10, 20, 40, 80):
    index.count = 0; r = recall(index, T, ef=ef); c = index.count / 100; index.count = 0; f = recall(index, T, ef=ef, layers=False)
    print(f"ef {ef:3d}: recall {r:.3f} with {c:4.0f} distances; bottom layer only: recall {f:.3f} with {index.count / 100:4.0f}")

# Delete 40% of the points. (a) only mark them, (b) cut them out, (c) cut them out and connect their neighbours.
dead = set(rng.choice(4000, 1600, replace=False).tolist()); live = exact(X, Q, 10, dead); base = [dict((i, list(v)) for i, v in l.items()) for l in index.links]
index.gone = dead; print(f"delete 40%, ef 20: marked only, recall {recall(index, live, ef=20):.3f}", end="; ")
bottom = base[0]; alive = [i for i in range(4000) if i not in dead]
def flat(links):                                               # search in the bottom layer from a living point
    index.links = [links]; out = []
    for q, t in zip(Q, live): out.append(len({i for _, i in index.beam(q, [alive[0]], 20, 0)[:10]} & set(t)) / 10)
    return np.mean(out)
cut = {i: [j for j in bottom[i] if j not in dead] for i in alive}; print(f"cut out {flat(cut):.3f}", end="; ")
mend = {}
for i in alive:
    near = set(cut[i])
    for j in bottom[i]:
        if j in dead: near.update(v for v in bottom[j] if v not in dead and v != i)
    near = sorted(near); mend[i] = index.choose(sorted(zip(index.dist(X[i], near), near)), 16) if near else []
print(f"cut out and mended {flat(mend):.3f}")

# One bit per dimension. After a random rotation, keep only the signs. The estimate of the angle has a known error.
d = 256; P = np.linalg.qr(rng.normal(size=(d, d)))[0]; B = rng.normal(size=(24, d))
Y = rng.normal(size=(20_000, 24)) @ B; Y += 0.3 * rng.normal(size=Y.shape); Y /= np.linalg.norm(Y, axis=1, keepdims=True); Y = Y @ P
q = rng.normal(size=(100, 24)) @ B; q += 0.3 * rng.normal(size=q.shape); q /= np.linalg.norm(q, axis=1, keepdims=True); q = q @ P
code = np.sign(Y) / np.sqrt(d); own = (code * Y).sum(1)        # own = cosine between a vector and its code, stored as one number
true = q @ Y.T; est = (q @ code.T) / own; bound = np.sqrt((1 - own ** 2) / own ** 2 / (d - 1)); z = (est - true) / (bound * np.sqrt(1 - true ** 2))
print(f"one-bit codes: {d * 4} bytes become {d // 8} + 4; cosine with the code {own.mean():.3f}; error / predicted spread has sd {z.std():.2f}, beyond 3: {np.mean(np.abs(z) > 3):.4f}")
hit, read = [], []
for a, b in zip(true, est):
    low, high = b - 3 * bound, b + 3 * bound; limit = np.sort(low)[-10]; check = np.where(high >= limit)[0]
    top = check[np.argsort(-a[check])[:10]]; hit.append(len(set(top) & set(np.argsort(-a)[:10])) / 10); read.append(len(check))
plain = np.mean([len(set(np.argsort(-b)[:10]) & set(np.argsort(-a)[:10])) / 10 for a, b in zip(true, est)])
print(f"best 10 by code alone: recall {plain:.3f}; exact check of all that could belong: recall {np.mean(hit):.3f}, {np.mean(read):.0f} of 20,000 checked")
```

## Interview questions with model answers

**“When is exact search the right choice?”** Up to about a million vectors, for the last few hundred candidates, for sets that a filter has already made small, and always for measuring an index.

**“How do you choose between HNSW and IVF-PQ?”** HNSW if everything fits into memory and single queries must be very fast. IVF with short codes if memory is the limit, or if vectors change often. I measure both at the same recall on real queries.

**“How do you add new items to an ANN index every minute?”** They go into a small second index that is searched too. Deleted items are marked at once. In the background, both are worked into the large index.

**“Why do filters break ANN search?”** If we search first, most candidates may be forbidden, and too few remain. If a graph search steps only on allowed points, the allowed points form islands and the search gets stuck. For strong filters, I compare with all allowed vectors.

**“What happens when you upgrade the embedding model?”** Old and new vectors cannot be compared. I calculate all again, build a second index, and switch the query model and the index together.

**“How do you know the index is still working?”** I regularly compare a sample of real queries with exact search, for each important group. In addition I watch tombstones, cell sizes, unreachable points and the best scores.

**“What is the difference between** $ef_{\text{build}}$ **and** $ef_{\text{search}}$**?”** The first is the care with which links are chosen when the graph is built. Changing it means building again. The second is the width of each search and can be changed for each query.

**“Offline recall is good, but users complain about bad results. What do you check?”** Recall compares with the exact neighbours of the *same vectors*. If these are bad, the model is wrong for this task, or the measure, or the versions do not match. I look at some exact results by eye. Then I check whether the test queries resemble the real ones, and whether filters remove the good results.

**“Is a library such as Faiss a vector database?”** No. It is an index in memory. A database adds storage, changes, deletion, filters, rights, copies and recovery after a failure.

## Hard interview questions with worked answers

**Q1 (capacity). “Design ANN serving for 5 billion 256-dimensional item embeddings, 20,000 QPS, p99 10 ms, recall@100 above 0.9.”** Full vectors with 2 bytes per number need 2.56 TB. With codes of 32 bytes plus 8 for the identifier, it is 200 GB. I divide this into 8 random shards of 25 GB. Each query goes to all 8, so each shard sees 20,000 queries per second. If a query reads 0.1 percent of a shard, these are 25 MB, and 20,000 of them are 500 GB per second. This is more than one machine reads, so each shard needs about 4 copies, together 32 machines. This number depends on the share that must be read, so I would measure it first. For the best 100, each shard returns about 30. I sort 500 candidates by vectors with 8 bits per number. For the time of 10 milliseconds, a second request goes to a copy after 5.

**Q2 (recall drift). “Recall of the IVF index, measured by audits, fell from 0.95 to 0.85 over two months without any code change. Why?”** The data have changed and the centres have not. New items lie far from all centres and are spread over a few cells, whose borders cut through dense regions. I compare the sizes of the cells and the recall of old and new items. I also check the share of tombstones and whether the *queries* have changed. As a quick help, I open more cells. The repair is new centres from recent data, or dividing the large cells. Later, the measured recall and not the calendar triggers this.

**Q3 (filters). “An enterprise search product stores all tenants' documents in one HNSW index and post-filters by tenant. Small tenants complain of missing results. Fix it.”** A tenant with 0.01 percent of the documents has 0.01 allowed ones among the best 100. No useful larger number of candidates helps. Since each query names one tenant, I separate the data by tenant. For a small tenant with some ten thousand documents, I compare with all. Large ones get their own graph. This also prevents documents from crossing between tenants. The rights of single users inside the tenant are checked for each result.

**Q4 (encoder migration). “You must move a billion-item index to a new encoder without downtime.”** First I test on a sample whether the new model is better for the users. Then new items are written with both models. In the background, all old items are calculated again, which takes about 2 million machine seconds in our example. I build the new index, compare it with exact search, and send it copies of real queries. Then a small part of the users gets the new pair of query model and index, region after region. The old pair stays for two weeks. Caches of query vectors must contain the version in their key.

**Q5 (graph recall). “Our HNSW index has 0.99 recall on a benchmark but 0.6 on queries from a new market whose embeddings form their own cluster. Why, and what do you do?”** The new vectors are linked mainly with each other. From the entry point, few ways lead there. The benchmark contains only old queries and cannot see this. I count the links into the new group and search once with a starting point inside it. If the recall is then good, the cause is confirmed. As a quick help, each market gets its own entry point or its own small index. Then I build again with more care and with distant candidates, so that some long links survive.

**Q6 (re-ranking budget). “We compress vectors from 1,024 bytes to 32 with PQ, and recall at 10 falls from 0.98 to 0.71. How many candidates must we re-rank to recover it?”** I measure it: for real queries, at which place in the order of the codes do the true ten neighbours stand? If 98 percent of them are among the first 80, then 80 is the answer. Theory says why this works: far vectors have large errors but do not compete. What counts is the error near the tenth place. In our laboratory, 50 candidates were enough. If thousands were necessary, I would use longer codes, because each full vector costs a read.

**Q7 (images). “Find near-duplicate images and videos among billions.”** *(Reported: OpenAI, PracHub, 2025.)* The worked design of this chapter answers it. The main points: a hash for identical files, a perceptual hash and a vector for changed ones, codes in memory and full vectors on disk, and a second, geometric check. The reason for this check is a calculation: with 5 billion images, even one error in a billion comparisons gives five false hits per upload. For videos, hits must lie on a line in time.

**Q8 (map). “Show the best places in the visible part of a map while the user moves it. 95 percent of the answers within 150 ms.”** *(Reported: Snapchat, PracHub, 2025.)* First I ask whether a vector index is needed at all. The visible part is a strong filter. In a city, it contains perhaps some thousand places. So a spatial index comes first: the earth is divided into cells, each cell again into four, and each place is stored under its cells. I load the places of the visible cells and score them all exactly, by quality, distance, opening hours and the similarity with the user’s vector. For a view of a whole country, there would be millions. Then each large cell has a list of its best 100 places, calculated in advance, and I mix these lists. Results of cells are cached. A closed place must vanish within 30 seconds, so this information is not in the cache but is applied at the end. Vector search helps only for free text such as “quiet café for working”, together with the spatial filter.

**Q9 (budget). “800 million vectors, 200 GB of memory. Which index, and how do you win recall back?”** *(Listed as an interview topic.)* There are 250 bytes per vector. With 768 numbers, even one byte per number does not fit, and HNSW links alone take 128 to 256 bytes. So I use codes. One bit per number is 96 bytes. With identifier and corrections it is 112, or 90 GB together. The rest is for centres, the delta and a reserve. The full vectors lie on a disk, 1.2 TB. I win recall back by opening more cells and by checking all candidates exactly that could still belong to the result. The price is reads from the disk.

**Q10 (better recall). “You have recall 0.90 and need 0.97. The embedding model stays. What do you change, and what does it cost?”** *(Listed as an interview topic.)* First I find out *where* neighbours are lost. I search once with exact distances and once with a very wide search. If the wide search finds them, I increase $ef$ or the number of cells. In our HNSW, going from 93 to 98.5 percent costs 58 percent more distances. If even a wide search does not find them, the codes lose them, so I check more candidates exactly or use longer codes. If both do not help, the graph is badly connected, and I build it again with more links, which costs memory. And I look at groups: perhaps one group has 0.5 and all others 0.98.

## Exercises

**Exercise 82.1.** An IVF index has $N=10^8$ vectors and $C=10^4$ balanced cells. How many vectors are scanned with $n_{\text{probe}}=20$, and what fraction of exact-search work is that, including centroid comparisons?

*Solution.* A cell has 10,000 vectors, so 20 cells have 200,000. With the 10,000 centres, these are 210,000 comparisons, or 0.21 percent of 100 million.

**Exercise 82.2.** A 1,024-dimensional float32 vector is compressed with PQ using $m=128$ sub-vectors and 256 centroids each. What is the compression ratio, and how large is the distance table per query?

*Solution.* The vector has 4,096 bytes and the code 128, so the ratio is 32. The table has $128\cdot256=32{,}768$ entries, or 131 KB with 4 bytes each. The catalogues need $256\cdot4096$ bytes, about 1 MB, once for the whole index. Identifiers and, if needed, the full vectors come on top.

**Exercise 82.3.** A filter passes 0.5% of items. How many candidates must a post-filtering search retrieve to return 20 results on average?

*Solution.* $20/0.005=4{,}000$ on average. Then it is too few in about half of the cases. For 99 percent certainty, about 6,300 are needed. It is better to compare with all allowed vectors.

**Exercise 82.4.** Show that for unit vectors, ranking by Euclidean distance and by inner product are equivalent.

*Solution.* $\Vert q-x\Vert^2=1+1-2q\cdot x$. If $q\cdot x$ grows, the distance becomes smaller. So both orders are the same.

**Exercise 82.5.** An HNSW index uses $M=32$ with 4-byte neighbour identifiers. Estimate the link memory per vector at the bottom layer and for $10^8$ vectors.

*Solution.* The bottom layer allows 64 links of 4 bytes, so 256 bytes per vector and 25.6 GB together. The upper layers have only $1/31$ as many points with half as many links, about 0.4 GB.

**Exercise 82.6.** An IVF index has 4 cells holding 70%, 10%, 10% and 10% of the vectors, and queries follow the data. By what factor does the cost of probing one cell exceed that of a balanced index?

*Solution.* $4\cdot(0.49+0.01+0.01+0.01)=2.08$.

**Exercise 82.7.** A graph index has degree 32 and a filter passes 2% of items at random. What is the expected number of passing neighbours per node, with and without two-hop expansion, and what does that suggest?

*Solution.* $32\cdot0.02=0.64$. This is less than one, so a search on allowed points only gets stuck. In two steps there are up to $32\cdot32=1024$ points, of which about 20 are allowed. This is enough, but 1,024 rights must be checked for each point. If the allowed 2 percent are only some ten thousand vectors, compare with all of them.

### More practice, from easy to hard

All questions, numbers and solutions below are ours. The label “interview topic” marks subjects that public interview reports or guides name.

**Exercise 82.8 (easy).** Let $q=(2,1)$, $a=(1,3)$ and $b=(3,0)$. Which vector is nearer by inner product, by distance and by cosine?

*Solution.* The inner products are 5 and 6, so $b$. The squared distances are $1+4=5$ and $1+1=2$, so $b$. The cosines are $5/(2.236\cdot3.162)=0.707$ and $6/(2.236\cdot3)=0.894$, so $b$ again. Here all agree.

**Exercise 82.9 (easy).** How much memory do 50 million vectors with 384 numbers need with 4 bytes, 1 byte and 1 bit per number?

*Solution.* 76.8 GB, 19.2 GB and 2.4 GB.

**Exercise 82.10 (easy).** The true ten neighbours are A to J. An index returns A, B, C, D, E, F, G, K, L and M. What is the recall? Must the user notice the loss?

*Solution.* 7 of 10, so 0.7. If K, L and M are almost as near as H, I and J, nobody notices. Compare the distances too.

**Exercise 82.11 (easy).** You have 300,000 vectors with 512 numbers of 4 bytes. Is an index needed?

*Solution.* These are 0.61 GB. At 50 GB per second, one comparison with everything takes 12 milliseconds. For some queries per second this is fine, and it is exact. An index is only needed for much more traffic.

**Exercise 82.12 (easy).** After a change of the model, all best scores are around 0.05 instead of 0.8. What happened?

*Solution.* Probably the queries are calculated with the new model and the index contains vectors of the old one. The versions must be compared before each search.

**Exercise 82.13 (medium).** Two catalogues: $(0,0),(2,2)$ for the first piece and $(1,0),(0,3)$ for the second. Encode $x=(1.8,2.1,0.2,2.5)$. Calculate the approximate and the exact squared distance to $q=(2,1,0,2)$.

*Solution.* The nearest entries are $(2,2)$ and $(0,3)$. The approximate distance is $(0+1)+(0+1)=2$. The exact one is $0.04+1.21+0.04+0.25=1.54$.

**Exercise 82.14 (medium).** Calculate the best number of cells for 10 million vectors and $n_{\text{probe}}=10$ by the simple formula, and the number of comparisons. Compare with 1,000 and 100,000 cells.

*Solution.* $C=\sqrt{10^8}=10{,}000$, and there are $10000+10000=20{,}000$ comparisons. With 1,000 cells: $1000+100000=101{,}000$. With 100,000 cells: $100000+1000=101{,}000$. The curve is symmetric in this sense. In practice, many small cells also need a larger $n_{\text{probe}}$.

**Exercise 82.15 (medium).** Use the rule for links. The new point is $(0,0)$ and the candidates are $(1,0)$, $(0,-1.2)$, $(1.5,0.5)$ and $(-2,0)$. Which are kept?

*Solution.* $(1,0)$ is kept. $(0,-1.2)$ is 1.2 away from us and 1.56 from the first, so it is kept. $(1.5,0.5)$ is 1.58 from us and 0.71 from the first, so it is dropped. $(-2,0)$ is 2 from us, 3 from the first and 2.33 from the second, so it is kept. The three links go right, down and left.

**Exercise 82.16 (medium).** In an HNSW with $M=16$, how many of 10 million points are expected in layers 1, 2 and 3 or higher? With which probability has a point the highest layer 0?

*Solution.* $10^7/16=625{,}000$ in layer 1 or higher, 39,063 in layer 2 or higher, and 2,441 in layer 3 or higher. A point stays only in the bottom layer with probability $15/16=94$ percent.

**Exercise 82.17 (medium).** The one-bit code of a vector with 1,024 numbers has the cosine 0.80 with the vector. The estimated cosine to a query is 0.62. In which range does the true one lie, with three standard deviations? The tenth best vector is known to have at least 0.70. Must this one be checked?

*Solution.* The standard deviation is at most $0.75\cdot\sqrt{1-0.62^2}/\sqrt{1023}=0.75\cdot0.785/31.98=0.0184$. The range is 0.565 to 0.675. This is below 0.70, so no check is needed.

**Exercise 82.18 (medium).** A filter allows 5 percent. How many candidates must be taken so that at least one of them is allowed with 99 percent probability? Which assumption is made?

*Solution.* $0.95^{k}\le0.01$ gives $k\ge\ln0.01/\ln0.95=89.8$, so 90. We assume that the filter is independent of the query. If allowed vectors are rare near the query, many more are needed.

**Exercise 82.19 (medium).** A query opens 40 cells of 5,000 vectors with codes of 64 bytes. How many queries per second can a machine with 200 GB per second answer at most? What changes with 32-byte codes?

*Solution.* $40\cdot5000\cdot64=12.8$ MB, so 15,600 per second. With 32 bytes it is twice as many, if the calculation keeps up. But the codes are less precise, so more full vectors must be read.

**Exercise 82.20 (medium).** An index has 30 percent tombstones. A search with $ef=50$ should return ten. How many living ones are among the 50 on average? What happens with 90 percent tombstones?

*Solution.* 35, which is enough. With 90 percent only 5 remain, so fewer than ten results come back, and the search has wasted most of its work. Long before this, the index should be repaired or built again.

**Exercise 82.21 (medium).** Two vectors have an angle of 45 degrees. With 8 random cuts per table and 10 tables, what is the probability that they share a box at least once?

*Solution.* One bit agrees with probability $1-45/180=0.75$. A whole box: $0.75^8=0.100$. At least once in ten: $1-0.9^{10}=0.65$.

**Exercise 82.22 (medium).** Audits on 1,000 queries with ten neighbours each show 9,300 found. Estimate the recall and its uncertainty. Why is the simple formula for 10,000 yes-or-no values too optimistic?

*Solution.* 0.93. The simple standard error is $\sqrt{0.93\cdot0.07/10000}=0.0026$. But the ten neighbours of one query are found or missed together, for example when a cell is not opened. So calculate the recall for each query and use the spread of these 1,000 values. If it is 0.15, the standard error is 0.0047.

**Exercise 82.23 (hard).** Show that a graph in which each point is linked with its $k$ nearest neighbours can consist of separate parts. Give an example with $k=2$ on a line. What is the smallest repair?

*Solution.* Points at 0, 1, 2 and at 100, 101, 102. The two nearest of each lie in its own group, so no link connects the groups. A search that starts at 0 for the query 101 ends at 2. One link between the groups, in both directions, is enough for this example. The rule with kept links creates it if a far candidate is offered: 100 is nearer to 2 than to any kept neighbour of 2.

**Exercise 82.24 (hard).** You compare each of $n$ new images with $N$ old ones. The probability of a false match per pair is $f$, a share $p$ of the new ones are copies, and each copy is found with probability $h$. Give the share of right alarms. For $N=10^9$, $p=0.01$ and $h=0.95$, how small must $f$ be so that 90 percent of the alarms are right?

*Solution.* Right alarms are $nph$ and false ones about $nNf$. The share is $ph/(ph+Nf)$. We need $Nf\le ph/9=0.00106$, so $f\le1.06\cdot10^{-12}$. No single threshold on a vector reaches this reliably. So a second, independent check is necessary.

**Exercise 82.25 (hard).** Shards: the best 50 are wanted from 10 random shards. Each returns its best 10. Calculate the probability that one certain shard holds more than 10 of the best 50, and estimate it for at least one of the ten.

*Solution.* The number in one shard is binomial with $n=50$ and probability 0.1, with mean 5 and standard deviation 2.1. More than 10 has the probability 0.0094. For ten shards, it is at most ten times as much, about 9 percent. In these cases only one or two results of 50 are lost. With 15 per shard, the probability is below 0.0003 for all together.

**Exercise 82.26 (hard).** Why is an inner product with vectors of different lengths dangerous for a graph index? Use an example, and name two remedies.

*Solution.* A very long vector has a large product with almost every query that has a positive angle to it. Take $(10,0)$ among vectors of length 1. For the query $(0.6,0.8)$, its product is 6, while the perfect direction gives only 1. So long vectors appear in all results, and the graph leads all walks to them. If the length has no meaning, scale all to length 1. If it has a meaning, such as popularity, add the additional number that turns the product into a distance, and build the graph with this distance.

**Exercise 82.27 (hard, interview topic).** One million customers have 1,000 vectors each on average, and one has 50 million. On a day, 2 percent of the customers are active. Design the storage.

*Solution.* Together there are about 1.05 billion vectors. Keeping all in memory wastes money, because 98 percent are not used. Store each customer separately in object storage. For a customer with 1,000 vectors of 2 KB, load the 2 MB at the first query, keep them on a local disk or in memory, and compare with everything. The first query takes about 200 milliseconds and the next ones less than one. The large customer has 100 GB and needs a real index with cells and codes, on fixed machines. Distribute customers over the machines by hash and move the busiest by hand. New vectors are first written to a log in the object storage, so that nothing is lost, and searched exactly until they are sorted in.

**Exercise 82.28 (hard, programming, interview topic).** Write a search for the $k$ nearest of a stream of vectors with little memory. What are time and memory? Which special cases do you test?

*Solution.* Keep a heap with the $k$ best so far, with the *worst* on top. For each new vector, calculate the distance. If the heap has fewer than $k$, insert it. Otherwise, if the distance is smaller than the top, replace the top. The time is $O(Nd+N\log k)$ and the memory $O(kd)$. For speed, calculate the distances for blocks of vectors with one matrix product. Tests: fewer vectors than $k$, $k=0$, equal distances (order by the identifier so that the result is always the same), a vector of zeros with the cosine, and a comparison with full sorting on random data.

**Exercise 82.29 (hard).** An agent asks for “papers that contradict this claim” with a vector search. The results all support the claim. Explain this and repair it.

*Solution.* A statement and its opposite use the same words and topics, so their vectors are near each other. The nearest ones are about the same subject, and nearness does not say on which side they stand. Take the nearest 200 and let a second model read claim and paper together and decide “supports, contradicts, neither”. Also let the agent write what a contradicting result would look like, and search with this text. A better index does not help, because the exact neighbours are the wrong ones.

**Exercise 82.30 (hard, design).** The team wants to replace exact search on a GPU (30 million vectors with 768 numbers of 2 bytes) by HNSW on CPUs “because approximate search is faster”. Which numbers do you ask for?

*Solution.* The vectors have 46 GB and fit on one GPU. At 2,000 GB per second, one pass takes 23 milliseconds, and a pass can serve many queries together, for example 100. This is about 4,000 queries per second, exact, with changes visible at once. So I ask: how many queries per second are there really, how long may one take, how often do vectors change, and how many filters are used? With 50 queries per second and a limit of 5 milliseconds, HNSW is better, because the pass is too slow. With 3,000 per second and a limit of 100, the GPU is good. I would also compare the prices per month and what a failure of the single GPU means.

### Check the small calculations of this chapter

The next program repeats the calculations that we did by hand. If a number in the text were wrong, one of the tests would fail.

```python
# The small hand calculations of this chapter.
import math
import numpy as np
from scipy.stats import binom
near = lambda x, y, tol=6e-3: np.allclose(x, y, atol=tol, rtol=0)
v = lambda *a: np.array(a, float); d2 = lambda a, b: float(((a - b) ** 2).sum()); L = lambda a, b: math.sqrt(d2(a, b)); cos = lambda a, b: a @ b / math.sqrt((a @ a) * (b @ b)); s = math.sqrt
q, a, b = v(1, 1), v(3, 0), v(1, 1); assert [q @ a, q @ b, d2(q, a), d2(q, b)] == [3, 2, 5, 0] and near([cos(q, a), cos(q, b)], [.707, 1])
assert near([d2(v(1, 1, 0), v(3, 0, 0)), d2(v(1, 1, 0), v(1, 1, s(7)))], [5, 7])
q, a, b = v(2, 1), v(1, 3), v(3, 0); assert [q @ a, q @ b, d2(q, a), d2(q, b)] == [5, 6, 5, 2] and near([cos(q, a), cos(q, b)], [.707, .894])
assert near([1e6 * 768 * 2 / 1e9, 1.536 / 100 * 1000, 1e9 * 768 * 2 / 1e11, s(32), s(8 * 1024), s(8 * 1024) / 2048], [1.536, 15.4, 15.4, 5.66, 90.5, .044], .05)
lsh = lambda t, k, n: 1 - (1 - (1 - t / 180) ** k) ** n; assert near([lsh(30, 10, 1), lsh(30, 10, 20), lsh(90, 10, 20), lsh(45, 8, 1), lsh(45, 8, 10)], [.16, .97, .02, .10, .65])
cost = lambda N, C, p: C + p * N / C; assert near([s(2e9), cost(1e8, s(2e9), 20), cost(1e8, 1e4, 20)], [44721, 89443, 210000], 1) and [cost(1e7, c, 10) for c in (1e4, 1e3, 1e5)] == [20000, 101000, 101000]
imb = lambda p: len(p) * sum(x * x for x in p); assert near([imb([.9, .1]), 1000 / 2 * imb([.9, .1]), imb([.7, .1, .1, .1])], [1.64, 820, 2.08])
# Product codes.
def pq(x, q, books):
    out = 0
    for k, B in enumerate(books):
        x_, q_ = x[2 * k:2 * k + 2], q[2 * k:2 * k + 2]; out += d2(q_, min((v(*c) for c in B), key=lambda c: d2(c, x_)))
    return out, d2(x, q)
assert near(pq(v(1.1, .2, 3.9, 2.2), v(1, 1, 3, 2), [[(1, 0), (0, 1)], [(4, 2), (0, 0)]]), [2, 1.5]) and near(pq(v(1.8, 2.1, .2, 2.5), v(2, 1, 0, 2), [[(0, 0), (2, 2)], [(1, 0), (0, 3)]]), [2, 1.54])
assert near([v(.1, 0) @ v(1, .2), v(0, .1) @ v(1, .2), 2 / 255], [.1, .02, .0078]) and near([.75 / s(255), .75 / s(1023)], [.047, .0234], 6e-4)
sd = .75 * s(1 - .62 ** 2) / s(1023); assert near([sd, .62 - 3 * sd, .62 + 3 * sd], [.0184, .565, .675], 6e-4) and near(s(1 - .64) / .8, .75)
# Graphs.
def steps(goal, hops, x=0):
    n = 0
    while x != goal: x = min((x + h for h in hops), key=lambda y: abs(y - goal)); n += 1
    return n
assert [steps(57, (1, -1)), steps(57, (1, -1, 10, -10))] == [57, 9]
def links(cand, alpha=1.0):
    kept = []
    for c in sorted(cand, key=lambda c: L(v(0, 0), v(*c))):
        if all(alpha * L(v(*c), v(*k)) > L(v(0, 0), v(*c)) for k in kept): kept.append(c)
    return kept
assert links([(1, 0), (2, .2), (0, 1.5)]) == [(1, 0), (0, 1.5)] and links([(1, 0), (0, -1.2), (1.5, .5), (-2, 0)]) == [(1, 0), (0, -1.2), (-2, 0)]
assert links([(1, 0), (1.1, 1)]) == [(1, 0)] and links([(1, 0), (1.1, 1)], 1.5) == [(1, 0), (1.1, 1)] and near([L(v(1, 0), v(1.1, 1)), L(v(0, 0), v(1.1, 1))], [1.005, 1.487])
assert near([1e7 / 16, 1e7 / 256, 1e7 / 4096], [625000, 39062.5, 2441.4], .1) and 2 * 16 * 4 == 128 and near([1e8 * 256 / 1e9, 1e8 / 31 * 128 / 1e9], [25.6, .41])
# Filters, shards, storage.
need = lambda p, k: next(n for n in range(k, 20000) if binom.sf(k - 1, n, p) >= .99); assert [need(.1, 10), need(.01, 10), need(.05, 1)] == [183, 1874, 90] and 6200 < need(.005, 20) < 6400
assert near([16 * .3, 16 * .03, 256 * .03, 32 * .02, 1024 * .02], [4.8, .48, 7.68, .64, 20.48]) and near([s(100 * 7 / 64), 8 * binom.sf(25, 100, 1 / 8), 1 - .99 ** 8], [3.31, .0015, .077], 6e-4 * 10) and near(8 * binom.sf(25, 100, 1 / 8), .0015, 1e-4)
assert near([binom.sf(10, 50, .1), 10 * binom.sf(10, 50, .1)], [.0094, .094], 6e-4) and 10 * binom.sf(15, 50, .1) < 3e-4
assert near([5e4 * 128 / 1e6, 300e9 / 6.4e6, 500 * 2048 / 1e6, 10e9 / (5e4 * 2048), 2e11 / 1e5 / 86400, 2e6 / 50 / 3600], [6.4, 46875, 1.02, 97.7, 23.1, 11.1], .06)
assert near([112, 5e5 * 112 / 1e6, 5.6e7 / 200e9 * 1e3, 200e9 / 5.6e7, 2000 * 300], [112, 56, .28, 3571, 6e5], 1) and near([1.536 + .256, 5e9 * 48 / 1e9, 5e9 * 512 / 1e12], [1.79, 240, 2.56])
good = 1e7 * .02 * .98; assert near([good, 1e7 * 50 * 1e-5, good / (good + 5000), good / (good + 50000)], [196000, 5000, .975, .797]) and near(1e7 / 86400, 116, .5) and near(.01 * .95 / 9, .00106, 1e-5)
assert near([5e9 * 40 / 1e9, 25e9 * .001 / 1e6, 2e4 * 25e6 / 1e9, 200e9 / 8e8, 8e8 * 112 / 1e9, 8e8 * 1536 / 1e12], [200, 25, 500, 250, 89.6, 1.23]) and near(350 / 221, 1.58)
assert near([5e7 * 384 * 4 / 1e9, 5e7 * 384 / 8 / 1e9, 3e5 * 2048 / 1e9, .6144 / 50 * 1e3, 200e9 / 12.8e6, 3e7 * 1536 / 1e9, 46.08 / 2000 * 1e3], [76.8, 2.4, .614, 12.3, 15625, 46.08, 23.04], .02)
assert near([s(.93 * .07 / 1e4), .15 / s(1000)], [.0026, .0047], 1e-4) and near(v(10, 0) @ v(.6, .8), 6)
assert near([4e7 * 128 / 1e9, 1e6 / 64 / 3600, 150000 * .3, 500 * 50 * .002], [5.12, 4.34, 45000, 50])
print("all small examples of this chapter: passed")
```

## Fundamentals and follow-up

### Approximate nearest-neighbor recall

**Fundamentals.** The exact nearest-neighbor set has ten identifiers. An approximate search returns six of them in its top ten. What is recall at ten?

**Follow-up.** A new index configuration raises average recall but doubles p99 latency. Give a comparison that lets a designer choose an operating point.

### Worked solutions

**Fundamentals.** It is $6/10=0.6$. The ten exact neighbours are the reference, and it does not matter in which order the six appear.

**Follow-up.** For the same queries on the same machine, measure several settings of each configuration: recall, queries per second, median and 99th percentile under the expected load, memory, and time to build. Draw recall against the 99th percentile. If one curve lies above the other everywhere, the choice is clear. If they cross, the required time decides. Look separately at hard groups such as queries with strong filters.

## Further reading

Hervé Jégou, Matthijs Douze and Cordelia Schmid, "Product quantization for nearest neighbor search" (IEEE TPAMI 2011). Yury Malkov and Dmitry Yashunin, "Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs" (IEEE TPAMI 2018). Suhas Jayaram Subramanya et al., "DiskANN: fast accurate billion-point nearest neighbor search on a single node" (NeurIPS 2019). Ruiqi Guo et al., "Accelerating large-scale inference with anisotropic vector quantization" (ScaNN, ICML 2020). Jeff Johnson, Matthijs Douze and Hervé Jégou, "Billion-scale similarity search with GPUs" (FAISS, 2017), and Matthijs Douze et al., "The Faiss library" (2024). Anshumali Shrivastava and Ping Li, "Asymmetric LSH for sublinear time maximum inner product search" (NeurIPS 2014), introduces the MIPS-to-L2 transformation. Liana Patel et al., "ACORN: performant and predicate-agnostic search over vector embeddings and structured data" (SIGMOD 2024), addresses filtered search. The ANN-Benchmarks project compares implementations. Chapter 34 introduces the retrieval models whose embeddings these indexes serve. Kevin Beyer et al., "When is 'nearest neighbor' meaningful?" (ICDT 1999); Alexandr Andoni and Piotr Indyk, "Near-optimal hashing algorithms for approximate nearest neighbor in high dimensions" (CACM 2008); Jon Kleinberg, "The small-world phenomenon: an algorithmic perspective" (STOC 2000); Piotr Indyk and Haike Xu, "Worst-case performance of popular approximate nearest neighbor search implementations" (NeurIPS 2023); Jianyang Gao and Cheng Long, "RaBitQ" (SIGMOD 2024); Liana Patel et al., "ACORN" (SIGMOD 2024); Hiroyuki Ootomo et al., "CAGRA" (2023).

**Primary course material (Appendix E).** [D09: Vector search: HNSW and the Faiss library](source:D09).

*Added in December 2026.* Read as full pages or detailed summaries: turbopuffer, [ANN v3](https://turbopuffer.com/blog/ann-v3) (2026) and its [architecture](https://turbopuffer.com/docs/architecture); two studies of filtered search in databases, [Filtered approximate nearest neighbor search in vector databases](https://arxiv.org/abs/2602.11443) and [An in-depth study of filter-agnostic vector search on a PostgreSQL database system](https://arxiv.org/abs/2603.23710) (both 2026). Read as abstracts and search extracts: Munyampirwa, Lakshman and Coleman, [Down with the hierarchy: the “H” in HNSW stands for “hubs”](https://arxiv.org/abs/2412.01940) (2025 version); [Enhancing HNSW index for real-time updates](https://arxiv.org/abs/2407.07871) (2024); Singh et al., [FreshDiskANN](https://arxiv.org/abs/2105.09613) (2021); Xu et al., [In-place updates of a graph index](https://arxiv.org/abs/2502.13826) (2025); Elastic, [RaBitQ binary quantization 101](https://www.elastic.co/search-labs/blog/rabitq-explainer-101). SPFresh is described here as in the turbopuffer pages. The questions marked as reported come from PracHub: [near-duplicate detection](https://prachub.com/interview-questions/design-an-image-video-near-duplicate-detection-system) (OpenAI) and [places on a map](https://prachub.com/interview-questions/design-real-time-top-k-poi-retrieval-on-maps) (Snapchat). Their origin was not verified, and the wording here is ours. The questions listed as interview topics follow a [guide by techinterview.org](https://www.techinterview.org/post/3233476175/vector-database-interview-hnsw-ivf-recall/) that names no companies.

